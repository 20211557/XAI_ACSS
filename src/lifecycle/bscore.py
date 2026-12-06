"""Stage 2: behavior score (B-score), line management actions, and the profit and loss they lead to.

The B-score is a logistic regression on the observation-window behavior features plus the A-score
log-odds, the usual form of a behavior scorecard. Its PD goes through the same score scale and grades
as the A-score (configs/scoring.yaml). Settings: configs/lifecycle.yaml.

Behavior is simulated from the label, so B-score accuracy here reflects the simulator's assumptions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.models.scoring import pd_to_score, score_to_grade


def bscore_inputs(features: pd.DataFrame, a_pd: np.ndarray, cfg: dict) -> pd.DataFrame:
    X = features[cfg["bscore"]["features"]].astype(float).copy()
    if cfg["bscore"]["include_ascore"]:
        p = np.clip(np.asarray(a_pd, float), 1e-6, 1 - 1e-6)
        X["ascore_logodds"] = np.log(p / (1 - p))
    return X


def make_model(cfg: dict):
    return make_pipeline(StandardScaler(), LogisticRegression(C=cfg["bscore"]["C"], max_iter=1000))


def out_of_fold_pd(X: pd.DataFrame, y: np.ndarray, cfg: dict) -> np.ndarray:
    """B-score PD for every row from a model that did not see that row."""
    folds = StratifiedKFold(cfg["bscore"]["cv_folds"], shuffle=True, random_state=cfg["seed"])
    out = np.empty(len(y))
    for tr, te in folds.split(X, y):
        out[te] = make_model(cfg).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    return out


def coefficients(X: pd.DataFrame, y: np.ndarray, cfg: dict) -> dict[str, float]:
    """Standardized coefficients of the model fit on all rows (positive = raises PD)."""
    lr = make_model(cfg).fit(X, y)[-1]
    return {c: round(float(v), 4) for c, v in zip(X.columns, lr.coef_[0], strict=True)}


def check_signs(coefs: dict[str, float]) -> None:
    """Every input is oriented so that higher = riskier; a negative coefficient would flip an explanation."""
    negative = {c: v for c, v in coefs.items() if v < 0}
    if negative:
        raise ValueError(f"B-score coefficients must be >= 0, got {negative}: drop or merge overlapping inputs")


def b_grades(b_pd: np.ndarray, scoring_cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    score = pd_to_score(b_pd, scoring_cfg)
    return score, score_to_grade(score, scoring_cfg)


def manage_lines(limit: np.ndarray, utilization: np.ndarray, grade: np.ndarray, tier: np.ndarray,
                 cfg: dict) -> pd.DataFrame:
    """Action, tier, new line and drawn balance per account after the month-12 review."""
    limit = np.asarray(limit, float)
    utilization = np.asarray(utilization, float)
    tier = np.asarray(tier, dtype=object)
    drawn_old = utilization * limit
    inc = cfg["increase"]
    action = np.array([cfg["actions"][g]["action"] for g in grade], dtype=object)
    action[(action == "increase") & ~np.isin(tier, inc["eligible_tiers"])] = "keep"
    mult = np.array([cfg["actions"][g].get("multiplier", 1.0) for g in grade], float)
    mult[action == "keep"] = 1.0
    new_limit = np.maximum(limit * mult, drawn_old)          # a cut never goes below the balance
    up = action == "increase"
    new_tier = tier.copy()
    new_tier[up] = inc["to_tier"]
    new_limit[up] = np.maximum(cfg["limits"][inc["to_tier"]], limit[up])
    drawn = np.where(up, utilization * new_limit, drawn_old)
    return pd.DataFrame({"action": action, "tier": new_tier, "limit": new_limit, "drawn": drawn})


def static_lines(limit: np.ndarray, utilization: np.ndarray, tier: np.ndarray) -> pd.DataFrame:
    """No review: every line stays as granted."""
    limit = np.asarray(limit, float)
    return pd.DataFrame({"action": "keep", "tier": np.asarray(tier, dtype=object), "limit": limit,
                         "drawn": np.asarray(utilization, float) * limit})


def profit_and_loss(lines: pd.DataFrame, y: np.ndarray, cfg: dict) -> dict:
    """Totals over the performance window; the interest rate follows each line's tier after the review."""
    e = cfg["economics"]
    y = np.asarray(y, int)
    ead = lines["drawn"] + e["ccf"] * (lines["limit"] - lines["drawn"])
    loss = y * e["lgd"] * ead
    rate = np.array([e["annual_rate"][t] for t in lines["tier"]], float)
    revenue = (1 - y) * rate * lines["drawn"]
    return {
        "accounts": int(len(y)),
        "total_limit": round(float(lines["limit"].sum()), 1),
        "revenue": round(float(revenue.sum()), 1),
        "loss": round(float(loss.sum()), 1),
        "net": round(float(revenue.sum() - loss.sum()), 1),
        "loss_rate_of_limit": round(float(loss.sum() / lines["limit"].sum()), 5),
    }


def action_table(action: np.ndarray, y: np.ndarray, mask: np.ndarray | None = None) -> dict:
    """Accounts and later default rate per action (optionally within mask)."""
    action, y = np.asarray(action), np.asarray(y)
    if mask is not None:
        action, y = action[mask], y[mask]
    out = {}
    for a in ("increase", "keep", "decrease", "suspend"):
        m = action == a
        out[a] = {"accounts": int(m.sum()), "default_rate": round(float(y[m].mean()), 4) if m.any() else None}
    return out
