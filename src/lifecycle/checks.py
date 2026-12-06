"""Stage 3 checks: fairness of the month-12 actions and ANOVA on B-score fold AUCs.

Fairness reuses src.fairness.metrics.fairness_report with the thresholds in configs/config.yaml
(fairness). The favorable outcome is (1) not having the line cut (decrease or suspend), over all
approved accounts, and (2) a step-up, over the small-line accounts.

ANOVA reuses src.statistics.anova on repeated stratified K-fold AUCs over the approved accounts:
- two-way: model {A-score, B-score} x segment {thin-filer, general}; does the B-score help one segment
  more? (paired interaction contrast over the same repeat and fold)
- one-way: {A-score, behavior only, B-score} on the small-line band, with Tukey HSD.
Fold AUCs share training data, so p-values are approximate (as in src.statistics.anova).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from src.fairness.metrics import fairness_report
from src.lifecycle.bscore import make_model
from src.lifecycle.guidance import CUT
from src.statistics.anova import one_way_anova, two_way_anova


def action_fairness(action: np.ndarray, y: np.ndarray, small: np.ndarray, groups: dict[str, pd.Series],
                    fairness_cfg: dict) -> dict:
    """DI ratio and Equalized Odds of the month-12 actions for each protected attribute."""
    action, y, small = np.asarray(action), np.asarray(y), np.asarray(small, bool)
    outcomes = {
        "not_cut": {"favorable": ~np.isin(action, CUT), "rows": np.ones(len(y), bool),
                    "description": "line not decreased or suspended, all approved accounts"},
        "step_up": {"favorable": action == "increase", "rows": small,
                    "description": "line stepped up, small-line accounts"},
    }
    out = {}
    for name, o in outcomes.items():
        m = o["rows"]
        out[name] = {"description": o["description"]}
        for attr, g in groups.items():
            gm = pd.Series(np.asarray(g)[m]).reset_index(drop=True)
            out[name][attr] = fairness_report(o["favorable"][m].astype(int), y[m], gm, fairness_cfg, attr)
    return out


def guidance_fairness(gd: pd.DataFrame, y: np.ndarray, groups: dict[str, pd.Series], first_horizon: int,
                      fairness_cfg: dict) -> dict:
    """Whether the guidance treats groups alike: the favorable outcome is a path reachable within the first
    horizon, over the small-line accounts (the cut standard lines all reach it). Group sizes here are large
    for non-defaulters, so DI and TPR are the informative parts; FPR rests on few defaulters."""
    small = gd["tier"].eq("small").to_numpy()
    fav = (gd["horizon_months"] == first_horizon).to_numpy()[small].astype(int)
    out = {"description": f"path reachable within {first_horizon} months, small-line accounts"}
    for attr, g in groups.items():
        gm = pd.Series(np.asarray(g)[small]).reset_index(drop=True)
        out[attr] = fairness_report(fav, np.asarray(y)[small], gm, fairness_cfg, attr)
    return out


def fairness_over_seeds(actions_for_seed, seeds: list[int], y: np.ndarray, small: np.ndarray,
                        groups: dict[str, pd.Series], fairness_cfg: dict) -> dict:
    """action_fairness repeated over simulation seeds (behavior and B-score folds change; customers,
    labels and groups stay). One seed can be far from typical, so the distribution is reported.

    actions_for_seed(seed) -> month-12 action per approved account, in the order of y.
    """
    runs = []
    for seed in seeds:
        res = action_fairness(actions_for_seed(seed), y, small, groups, fairness_cfg)
        for outcome in ("not_cut", "step_up"):
            for attr in groups:
                r = res[outcome][attr]
                rates = {g: v["fpr_approval_if_defaulted"] for g, v in r["groups"].items()}
                runs.append({"seed": seed, "outcome": outcome, "attribute": attr,
                             "di": r["di_ratio_min_over_max"], "eo_gap": r["eo_gap"],
                             "tpr_diff": r["eo_tpr_diff"], "fpr_diff": r["eo_fpr_diff"],
                             "worst_fpr_group": max(rates, key=lambda g: rates[g] if rates[g] is not None else -1),
                             "di_pass": r["di_pass"], "eo_pass": r["eo_pass"]})
    df = pd.DataFrame(runs)
    out = {"seeds": seeds, "runs": df.round(4).to_dict("records"), "summary": {}}
    for (outcome, attr), part in df.groupby(["outcome", "attribute"]):
        out["summary"].setdefault(outcome, {})[attr] = {
            "eo_gap": {"mean": round(float(part["eo_gap"].mean()), 4), "min": round(float(part["eo_gap"].min()), 4),
                       "max": round(float(part["eo_gap"].max()), 4)},
            "di": {"mean": round(float(part["di"].mean()), 4), "min": round(float(part["di"].min()), 4)},
            "eo_fail_share": round(float((~part["eo_pass"]).mean()), 4),
            "di_fail_share": round(float((~part["di_pass"]).mean()), 4),
            # Same group with the highest FPR in most seeds = a direction, not just noise
            "worst_fpr_group_counts": part["worst_fpr_group"].value_counts().to_dict(),
        }
    return out


def noise_baseline(action: np.ndarray, y: np.ndarray, small: np.ndarray, groups: dict[str, pd.Series],
                   fairness_cfg: dict, n: int, seed: int) -> dict:
    """EO gap when the group labels are shuffled within each label value (group sizes and defaulter
    counts per group kept). This is the gap that sample size alone produces, with no group effect."""
    action, y, small = np.asarray(action), np.asarray(y), np.asarray(small, bool)
    outcomes = {"not_cut": (~np.isin(action, CUT), np.ones(len(y), bool)),
                "step_up": (action == "increase", small)}
    rng = np.random.default_rng(seed)
    limit = fairness_cfg["equalized_odds_max_diff"]
    out = {}
    for name, (fav, rows) in outcomes.items():
        f, yy = fav[rows], y[rows]
        for attr, g in groups.items():
            g0 = np.asarray(g)[rows]
            levels = sorted(set(g0))

            def gap(lab):
                tpr = [f[(lab == k) & (yy == 0)].mean() for k in levels]
                fpr = [f[(lab == k) & (yy == 1)].mean() for k in levels]
                return max(max(tpr) - min(tpr), max(fpr) - min(fpr))

            sims = []
            for _ in range(n):
                lab = g0.copy()
                for v in (0, 1):
                    m = yy == v
                    lab[m] = rng.permutation(lab[m])
                sims.append(gap(lab))
            sims = np.array(sims)
            out.setdefault(name, {})[attr] = {
                "defaulters_per_group": {str(k): int(((g0 == k) & (yy == 1)).sum()) for k in levels},
                "eo_gap_mean": round(float(sims.mean()), 4), "eo_gap_p95": round(float(np.quantile(sims, 0.95)), 4),
                "share_above_limit": round(float((sims > limit).mean()), 4)}
    return out


def fold_aucs(X: pd.DataFrame, y: np.ndarray, a_pd: np.ndarray, thin: np.ndarray, small: np.ndarray,
              behavior: list[str], cfg: dict) -> pd.DataFrame:
    """AUC per repeat, fold, model and segment (thin, general, small) on the held-out fold."""
    c = cfg["checks"]
    rskf = RepeatedStratifiedKFold(n_splits=c["folds"], n_repeats=c["repeats"], random_state=cfg["seed"])
    strata = y * 2 + thin.astype(int)
    rows = []
    for k, (tr, te) in enumerate(rskf.split(X, strata)):
        preds = {"ascore": a_pd[te],
                 "bscore": make_model(cfg).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1],
                 "behavior_only": make_model(cfg).fit(X.iloc[tr][behavior], y[tr])
                 .predict_proba(X.iloc[te][behavior])[:, 1]}
        segs = {"thin": thin[te], "general": ~thin[te], "small": small[te]}
        for model, p in preds.items():
            for seg, m in segs.items():
                if 0 < y[te][m].sum() < m.sum():
                    rows.append({"repeat": k // c["folds"], "fold": k % c["folds"], "model": model,
                                 "segment": seg, "n": int(m.sum()), "defaults": int(y[te][m].sum()),
                                 "auc": float(roc_auc_score(y[te][m], p[m]))})
    return pd.DataFrame(rows)


def anova_tests(aucs: pd.DataFrame, stats_cfg: dict) -> dict:
    alpha, eta = stats_cfg["alpha"], stats_cfg["eta_squared_bounds"]
    two = aucs[aucs["model"].isin(["ascore", "bscore"]) & aucs["segment"].isin(["thin", "general"])]
    one = aucs[aucs["segment"] == "small"]
    return {
        "two_way_model_x_segment": two_way_anova(
            two, ["segment", "model"], {"segment": ["thin", "general"], "model": ["ascore", "bscore"]},
            pair_on=["repeat", "fold"], alpha=alpha, eta_bounds=eta,
            labels={"thin": "씬파일러", "general": "일반", "ascore": "A-score", "bscore": "B-score"},
            factor_labels={"segment": "세그먼트", "model": "모델"},
            name="모델 × 세그먼트별 AUC 비교 (Two-way ANOVA, 승인 고객)"),
        "one_way_small_tier": one_way_anova(
            one, "model", alpha=alpha, eta_bounds=eta,
            labels={"ascore": "A-score", "behavior_only": "이용 기록만", "bscore": "B-score"},
            name="소액 구간 모델별 AUC 비교 (One-way ANOVA)"),
        "fold_auc_means": aucs.groupby(["segment", "model"])["auc"].agg(["mean", "std", "count"])
        .round(4).reset_index().to_dict("records"),
        "note": "Fold AUCs share training data, so p-values are approximate.",
    }
