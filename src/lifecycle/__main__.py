"""Lifecycle experiment.

Stage 1: credit-line tiers per scenario and simulated monthly behavior.
Stage 2: B-score, line management at month 12, and profit and loss with and without it.

Run in the dev container (needs the shipped model):  python -m src.lifecycle
Writes data/processed/lifecycle_behavior.csv (monthly records, gitignored),
reports/lifecycle/stage1_summary.json and reports/lifecycle/stage2_summary.json.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import PROJECT_ROOT
from src.fairness.data import load_split, score, target_column
from src.lifecycle.accounts import TIERS, assign_tiers, credit_limits, load_config
from src.lifecycle.behavior import BEHAVIOR_FEATURES, simulate_behavior, structure_stats, summarize_behavior
from src.lifecycle.bscore import (action_table, b_grades, bscore_inputs, check_signs, coefficients,
                                  manage_lines, out_of_fold_pd, profit_and_loss, static_lines)
from src.lifecycle.economics import break_even_table
from src.models.scoring import load_config as load_scoring

BEHAVIOR_OUT = PROJECT_ROOT / "data" / "processed" / "lifecycle_behavior.csv"
SUMMARY_OUT = PROJECT_ROOT / "reports" / "lifecycle" / "stage1_summary.json"
STAGE2_OUT = PROJECT_ROOT / "reports" / "lifecycle" / "stage2_summary.json"


def tier_table(y: np.ndarray, thin: np.ndarray, tier: np.ndarray, limit: np.ndarray) -> dict:
    out = {}
    for t in TIERS:
        m = tier == t
        out[t] = {
            "rows": int(m.sum()),
            "share": round(float(m.mean()), 4),
            "thin_rows": int((m & thin).sum()),
            "default_rate": round(float(y[m].mean()), 4) if m.any() else None,
            "total_limit": float(limit[m].sum()),
        }
    approved = tier != "declined"
    out["approval_rate"] = round(float(approved.mean()), 4)
    out["approval_rate_thin"] = round(float(approved[thin].mean()), 4)
    out["approval_rate_not_thin"] = round(float(approved[~thin].mean()), 4)
    return out


def behavior_check(y: np.ndarray, features: pd.DataFrame) -> dict:
    """Feature means by label and single-feature AUC, on the accounts given."""
    means = features.groupby(y).mean().round(4)
    return {
        "rows": int(len(y)),
        "defaults": int(y.sum()),
        "any_late_share": {str(k): round(float(v), 4) for k, v in (features["late_months"] > 0).groupby(y).mean().items()},
        "mean_by_label": {c: {str(k): float(v) for k, v in means[c].items()} for c in BEHAVIOR_FEATURES},
        "single_feature_auc": {c: round(float(roc_auc_score(y, features[c])), 4) for c in BEHAVIOR_FEATURES}
        if 0 < y.sum() < len(y) else None,
    }


def main() -> None:
    cfg = load_config()
    df = load_split(cfg["population"])
    y = df[target_column()].to_numpy(int)
    decisions = score(df)
    thin = decisions["thin_filer"].to_numpy(bool)

    # Behavior for every row, so an account behaves the same under every scenario.
    monthly = simulate_behavior(y, cfg, df.index)
    features = summarize_behavior(monthly).loc[df.index]
    BEHAVIOR_OUT.parent.mkdir(parents=True, exist_ok=True)
    monthly.to_csv(BEHAVIOR_OUT, index=False)

    summary = {"population": cfg["population"], "rows": int(len(df)), "default_rate": round(float(y.mean()), 4),
               "limits": cfg["limits"], "scenarios": {}}
    for name, scenario in cfg["scenarios"].items():
        tier = assign_tiers(decisions["score"], scenario)
        limit = credit_limits(tier, cfg["limits"])
        approved = tier != "declined"
        summary["scenarios"][name] = {
            "rule": scenario,
            "tiers": tier_table(y, thin, tier, limit),
            "behavior_approved": behavior_check(y[approved], features[approved]),
        }
    summary["break_even"] = break_even_table(decisions["score"].to_numpy(), y, cfg)
    summary["behavior_all_rows"] = behavior_check(y, features)
    summary["dpd_share"] = {str(k): round(float(v), 4)
                            for k, v in monthly["dpd"].value_counts(normalize=True).sort_index().items()}
    # Same window length as the Taiwan reference (last 6 months), for the calibration comparison
    last6 = monthly[monthly["month"] > cfg["observation_months"] - 6]
    summary["structure_last6_months"] = structure_stats(
        last6.pivot(index="account_id", columns="month", values="dpd").to_numpy(),
        last6.pivot(index="account_id", columns="month", values="utilization").to_numpy())

    SUMMARY_OUT.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    for name, s in summary["scenarios"].items():
        t = s["tiers"]
        print(f"{name}: approval {t['approval_rate']:.2%} (thin {t['approval_rate_thin']:.2%}), "
              + ", ".join(f"{k} {t[k]['rows']} rows / default {t[k]['default_rate']}" for k in TIERS))
    print(f"wrote {SUMMARY_OUT.relative_to(PROJECT_ROOT)} and {BEHAVIOR_OUT.relative_to(PROJECT_ROOT)}")

    stage2(cfg, y, thin, decisions, features)


def _auc(y: np.ndarray, p: np.ndarray) -> float | None:
    return round(float(roc_auc_score(y, p)), 4) if 0 < y.sum() < len(y) else None


def stage2(cfg: dict, y: np.ndarray, thin: np.ndarray, decisions: pd.DataFrame, features: pd.DataFrame) -> None:
    scoring_cfg = load_scoring()
    a_pd = decisions["pd"].to_numpy()
    pop_tier = assign_tiers(decisions["score"], cfg["scenarios"][cfg["bscore"]["population"]])
    pop = pop_tier != "declined"
    y_p, f_p, a_p = y[pop], features[pop], a_pd[pop]

    X = bscore_inputs(f_p, a_p, cfg)
    coefs = coefficients(X, y_p, cfg)
    check_signs(coefs)
    b_pd = out_of_fold_pd(X, y_p, cfg)
    behavior_only = out_of_fold_pd(X[cfg["bscore"]["features"]], y_p, cfg)
    no_util = out_of_fold_pd(X[[c for c in X.columns if not c.startswith("util_")]], y_p, cfg)
    _, grade = b_grades(b_pd, scoring_cfg)
    small_p = pop_tier[pop] == "small"

    summary = {
        "population": {"scenario": cfg["bscore"]["population"], "accounts": int(pop.sum()),
                       "defaults": int(y_p.sum())},
        "auc": {
            "approved": {"ascore": _auc(y_p, a_p), "behavior_only": _auc(y_p, behavior_only),
                         "bscore": _auc(y_p, b_pd), "bscore_without_util": _auc(y_p, no_util)},
            "small_tier": {"ascore": _auc(y_p[small_p], a_p[small_p]),
                           "behavior_only": _auc(y_p[small_p], behavior_only[small_p]),
                           "bscore": _auc(y_p[small_p], b_pd[small_p])},
        },
        "coefficients": coefs,
        "grade_counts": {g: int((grade == g).sum()) for g in sorted(set(grade))},
        "scenarios": {},
    }

    # Per scenario: the approved accounts are a subset of the B-score population.
    pos = pd.Series(np.arange(pop.sum()), index=np.flatnonzero(pop))
    for name, scenario in cfg["scenarios"].items():
        tier = assign_tiers(decisions["score"], scenario)
        rows = np.flatnonzero(tier != "declined")
        idx = pos.loc[rows].to_numpy()
        t, yy = tier[rows], y[rows]
        limit = credit_limits(t, cfg["limits"])
        util = features["util_last3"].to_numpy()[rows]
        managed = manage_lines(limit, util, grade[idx], t, cfg)
        small, thin_s = t == "small", thin[rows]
        summary["scenarios"][name] = {
            "static": profit_and_loss(static_lines(limit, util, t), yy, cfg),
            "bscore_managed": profit_and_loss(managed, yy, cfg),
            "actions_all": action_table(managed["action"], yy),
            "actions_small_tier": action_table(managed["action"], yy, small),
            "actions_small_tier_thin": action_table(managed["action"], yy, small & thin_s),
        }

    STAGE2_OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("AUC (approved):", summary["auc"]["approved"], "| small tier:", summary["auc"]["small_tier"])
    for name, s in summary["scenarios"].items():
        print(f"{name}: static net {s['static']['net']}, managed net {s['bscore_managed']['net']}, "
              f"loss {s['static']['loss']} -> {s['bscore_managed']['loss']}")
    print(f"wrote {STAGE2_OUT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
