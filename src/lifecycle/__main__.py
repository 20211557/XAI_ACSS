"""Lifecycle experiment.

Stage 1: credit-line tiers per scenario and simulated monthly behavior.
Stage 2: B-score, line management at month 12, and profit and loss with and without it.
Stage 3: reasons and guidance for the next review, fairness of the actions, ANOVA on fold AUCs.

Run in the dev container (needs the shipped model):  python -m src.lifecycle
Writes data/processed/lifecycle_behavior.csv and lifecycle_guidance.csv (per account, gitignored),
reports/lifecycle/stage1_summary.json, stage2_summary.json, stage3_summary.json and fold_auc.csv,
and models/bscore_<model id>.joblib (the B-score and its refits, read by POST /lifecycle/review).
"""
from __future__ import annotations

import copy
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import PROJECT_ROOT, get_settings
from src.config import load_config as load_project_config
from src.fairness.data import load_split, protected_groups, score, target_column
from src.lifecycle.accounts import TIERS, assign_tiers, credit_limits, load_config
from src.lifecycle.behavior import (ALT_HABIT, BEHAVIOR_FEATURES, simulate_behavior, structure_stats,
                                    summarize_behavior, to_arrays)
from src.lifecycle.bscore import (action_table, b_grades, bscore_inputs, check_signs, coefficients, make_model,
                                  manage_lines, out_of_fold_pd, profit_and_loss, static_lines)
from src.lifecycle.checks import (action_fairness, anova_tests, fairness_over_seeds, fold_aucs,
                                  guidance_fairness, noise_baseline)
from src.lifecycle.economics import break_even_table
from src.lifecycle.guidance import build_guidance, goals, refit_models, summarize_guidance, target_scores
from src.models.scoring import load_config as load_scoring

BEHAVIOR_OUT = PROJECT_ROOT / "data" / "processed" / "lifecycle_behavior.csv"
GUIDANCE_OUT = PROJECT_ROOT / "data" / "processed" / "lifecycle_guidance.csv"   # per account, gitignored
SUMMARY_OUT = PROJECT_ROOT / "reports" / "lifecycle" / "stage1_summary.json"
STAGE2_OUT = PROJECT_ROOT / "reports" / "lifecycle" / "stage2_summary.json"
STAGE3_OUT = PROJECT_ROOT / "reports" / "lifecycle" / "stage3_summary.json"
FOLD_AUC_OUT = PROJECT_ROOT / "reports" / "lifecycle" / "fold_auc.csv"


def bscore_path():
    """B-score file of the shipped A-score model (its log-odds is a B-score input), e.g.
    models/bscore_xgboost_v2.0.joblib."""
    settings = get_settings()
    return settings.model_dir / f"bscore_{settings.model_id}.joblib"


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
    monthly = simulate_behavior(y, cfg, df.index, habits=df[list(ALT_HABIT.values())])
    features = summarize_behavior(monthly).loc[df.index]
    BEHAVIOR_OUT.parent.mkdir(parents=True, exist_ok=True)
    monthly.to_csv(BEHAVIOR_OUT, index=False)

    summary = {"model": get_settings().model_id, "population": cfg["population"], "rows": int(len(df)),
               "default_rate": round(float(y.mean()), 4), "limits": cfg["limits"], "scenarios": {}}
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

    ctx = stage2(cfg, y, thin, decisions, features)
    stage3(cfg, df, y, thin, decisions, monthly, ctx)


def _auc(y: np.ndarray, p: np.ndarray) -> float | None:
    return round(float(roc_auc_score(y, p)), 4) if 0 < y.sum() < len(y) else None


def stage2(cfg: dict, y: np.ndarray, thin: np.ndarray, decisions: pd.DataFrame, features: pd.DataFrame) -> dict:
    """B-score, actions and profit and loss. Returns what stage 3 needs (inputs, scores, actions)."""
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
    b_score, grade = b_grades(b_pd, scoring_cfg)
    small_p = pop_tier[pop] == "small"

    summary = {
        "model": get_settings().model_id,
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
    # Small-line band of each scenario, scored by the same out-of-fold B-score (no refit)
    s_p = decisions["score"].to_numpy()[pop]
    band_auc = {}
    for name, sc in cfg["scenarios"].items():
        m = (s_p >= sc["small_min_score"]) & (s_p < sc["standard_min_score"])
        band_auc[name] = {"score_range": [sc["small_min_score"], sc["standard_min_score"] - 1],
                          "accounts": int(m.sum()), "defaults": int(y_p[m].sum()),
                          "ascore": _auc(y_p[m], a_p[m]), "bscore": _auc(y_p[m], b_pd[m])}
    summary["auc"]["small_tier_by_scenario"] = band_auc

    # Per scenario: the approved accounts are a subset of the B-score population.
    pos = pd.Series(np.arange(pop.sum()), index=np.flatnonzero(pop))
    ctx = {"X": X, "y": y_p, "b_score": b_score, "pos": pos, "managed": {}}
    for name, scenario in cfg["scenarios"].items():
        tier = assign_tiers(decisions["score"], scenario)
        rows = np.flatnonzero(tier != "declined")
        idx = pos.loc[rows].to_numpy()
        t, yy = tier[rows], y[rows]
        limit = credit_limits(t, cfg["limits"])
        util = features["util_last3"].to_numpy()[rows]
        managed = manage_lines(limit, util, grade[idx], t, cfg)
        ctx["managed"][name] = (rows, t, managed["action"].to_numpy())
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
    return ctx


def stage3(cfg: dict, df: pd.DataFrame, y: np.ndarray, thin: np.ndarray, decisions: pd.DataFrame,
           monthly: pd.DataFrame, ctx: dict) -> None:
    """Reasons and guidance for the next review, fairness of the actions, ANOVA on fold AUCs.

    Projections use the B-score fit on the whole B-score population (the model a lender would run);
    the month-12 actions came from out-of-fold scores (stage 2).
    """
    scoring_cfg, project_cfg = load_scoring(), load_project_config()
    rows, tier, action = ctx["managed"][cfg["guidance"]["scenario"]]
    idx = ctx["pos"].loc[rows].to_numpy()
    X = ctx["X"].iloc[idx]
    a_pd = decisions["pd"].to_numpy()[rows]
    thin_r, y_r = thin[rows], y[rows]

    ids, months = to_arrays(monthly)
    if not ids.equals(pd.Index(df.index)):
        raise ValueError("monthly records are not in the order of the population rows")
    model = make_model(cfg).fit(ctx["X"], ctx["y"])
    refits = refit_models(ctx["X"], ctx["y"], cfg)
    # Saved for scoring one account in the API (POST /lifecycle/review): same model, same refits
    joblib.dump({"model": model, "refits": refits, "features": list(ctx["X"].columns),
                 "ascore_model": get_settings().model_id}, bscore_path())
    # Refits only measure stability, so a sign flip there is recorded, not fatal
    flipped = sorted({c for m in refits for c, v in zip(ctx["X"].columns, m[-1].coef_[0], strict=True) if v < 0})
    guided = goals(tier, action, cfg) != "none"
    sel = rows[guided]
    line = credit_limits(tier[guided], cfg["limits"])        # line granted at approval
    gd = build_guidance(model, X[guided], {k: v[sel] for k, v in months.items()}, a_pd[guided], tier[guided],
                        action[guided], ctx["b_score"][idx][guided], line, cfg, scoring_cfg, refits,
                        index=df.index[sel])
    gd.index.name = "row_id"
    gd.to_csv(GUIDANCE_OUT, encoding="utf-8")

    pop_rows = ctx["pos"].index.to_numpy()

    def actions_for_seed(seed: int) -> np.ndarray:
        """Month-12 actions of the guidance scenario when the behavior is simulated with another seed."""
        c = copy.deepcopy(cfg)
        c["seed"] = seed
        f = summarize_behavior(simulate_behavior(y, c, df.index, habits=df[list(ALT_HABIT.values())])).loc[df.index]
        Xs = bscore_inputs(f.iloc[pop_rows], decisions["pd"].to_numpy()[pop_rows], c)
        _, grade_s = b_grades(out_of_fold_pd(Xs, y[pop_rows], c), scoring_cfg)
        return manage_lines(credit_limits(tier, c["limits"]), f["util_last3"].to_numpy()[rows], grade_s[idx],
                            tier, c)["action"].to_numpy()

    fs = cfg["checks"]["fairness_seeds"]
    seeds = list(range(fs["start"], fs["start"] + fs["count"]))
    groups = protected_groups(df.iloc[rows])
    fair_seeds = fairness_over_seeds(actions_for_seed, seeds, y_r, tier == "small", groups, project_cfg["fairness"])

    aucs = fold_aucs(X, y_r, a_pd, thin_r, tier == "small", cfg["bscore"]["features"], cfg)
    aucs.to_csv(FOLD_AUC_OUT, index=False)
    summary = {
        "model": get_settings().model_id,
        "scenario": cfg["guidance"]["scenario"],
        "horizons_months": cfg["guidance"]["horizons"],
        "bscore_features": cfg["bscore"]["features"],
        "target_scores": target_scores(cfg, scoring_cfg),
        "margin": cfg["guidance"]["margin"],
        "robustness": cfg["guidance"]["robustness"] | {"negative_coefficients_in_refits": flipped},
        "guidance": summarize_guidance(gd, thin_r[guided], cfg["guidance"]["horizons"],
                                       cfg["guidance"]["examples"], cfg["seed"],
                                       cfg["guidance"]["robustness"]["min_keep_rate"]),
        "fairness": action_fairness(action, y_r, tier == "small", groups, project_cfg["fairness"]),
        "fairness_over_seeds": fair_seeds,
        "guidance_fairness": guidance_fairness(
            gd, y_r[guided],
            {k: pd.Series(np.asarray(v)[guided]) for k, v in groups.items()}
            | {"thin_filer": pd.Series(np.where(thin_r[guided], "thin", "general"))},
            cfg["guidance"]["horizons"][0], project_cfg["fairness"]),
        "fairness_noise_baseline": noise_baseline(action, y_r, tier == "small", groups, project_cfg["fairness"],
                                                  cfg["checks"]["noise_baseline_runs"], cfg["seed"]),
        "anova": anova_tests(aucs, project_cfg["statistics"]),
    }
    STAGE3_OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=_json_default),
                          encoding="utf-8")
    g = summary["guidance"]
    print("guidance:", {k: g[k]["all"] for k in ("small_tier", "standard_cut")})
    print(f"wrote {STAGE3_OUT.relative_to(PROJECT_ROOT)}, {FOLD_AUC_OUT.relative_to(PROJECT_ROOT)} "
          f"and {GUIDANCE_OUT.relative_to(PROJECT_ROOT)}")
    print(f"saved {bscore_path().relative_to(PROJECT_ROOT)}")


def _json_default(o):
    if isinstance(o, (np.integer, np.floating, np.bool_)):
        return o.item()
    raise TypeError(type(o).__name__)


if __name__ == "__main__":
    main()
