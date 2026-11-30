"""Label-driven simulation of monthly account behavior in the observation window.

Each account gets a hidden monthly stress z[i, m] built from a liability T that is consistent with the
real GMSC label (src.data.simulator.latent_default), an account-level noise term and a persistent
monthly shock. Later defaulters also drift upward toward the end of the window. z sets the month's
days-past-due bucket and the line utilization. See configs/lifecycle.yaml for the formulas.

The GMSC label is assumed to happen after the observation window, so no month reaches 90+ days.
Because behavior is generated from the label, any B-score accuracy measured on it reflects these
assumptions, not real-world performance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.data.simulator import latent_default

BEHAVIOR_FEATURES = ("late_months", "late30_months", "max_dpd", "late_last3",
                     "util_mean", "util_last3", "util_trend")


def stress(y: np.ndarray, cfg: dict, rng: np.random.Generator) -> np.ndarray:
    """Hidden monthly stress, shape (n_accounts, observation_months)."""
    b, n_months = cfg["behavior"], cfg["observation_months"]
    y = np.asarray(y, int)
    n = len(y)
    w = b["risk_weight"]
    risk = w * latent_default(y, rng) + np.sqrt(1 - w**2) * rng.standard_normal(n)
    shock = np.empty((n, n_months))
    shock[:, 0] = rng.standard_normal(n)
    for m in range(1, n_months):
        shock[:, m] = b["ar"] * shock[:, m - 1] + np.sqrt(1 - b["ar"] ** 2) * rng.standard_normal(n)
    s = b["monthly_noise"]
    z = (risk[:, None] + s * shock) / np.sqrt(1 + s**2)
    months = np.arange(1, n_months + 1) / n_months
    return z + b["drift"] * y[:, None] * months[None, :]


def simulate_behavior(y: np.ndarray, cfg: dict, account_id=None) -> pd.DataFrame:
    """Monthly records: account_id, month (1-based), dpd (bucket 0-3), utilization (0-1).

    Seeded by cfg["seed"]; the same y and config always give the same records.
    """
    b = cfg["behavior"]
    rng = np.random.default_rng(cfg["seed"])
    z = stress(y, cfg, rng)
    dpd = np.searchsorted(np.asarray(b["dpd_thresholds"], float), z, side="right")
    n, n_months = z.shape
    # Drawn after z, so the utilization settings never change the dpd records.
    habit = rng.standard_normal(n)
    v = np.empty((n, n_months))
    v[:, 0] = rng.standard_normal(n)
    for m in range(1, n_months):
        v[:, m] = b["util_ar"] * v[:, m - 1] + np.sqrt(1 - b["util_ar"] ** 2) * rng.standard_normal(n)
    util = stats.norm.cdf(b["util_mean"] + b["util_habit"] * habit[:, None] + b["util_slope"] * z
                          + b["util_noise"] * v)
    ids = np.arange(n) if account_id is None else np.asarray(account_id)
    return pd.DataFrame({
        "account_id": np.repeat(ids, n_months),
        "month": np.tile(np.arange(1, n_months + 1), n),
        "dpd": dpd.ravel().astype(int),
        "utilization": np.round(util.ravel(), b["util_decimals"]),
    })


def structure_stats(late_level: np.ndarray, utilization: np.ndarray) -> dict:
    """Behavior structure compared with real data, from (accounts x months) arrays in time order.

    late_level: delinquency level per month (0 = on time, 1+ = late); utilization: share of the line in use.
    """
    late = np.asarray(late_level) >= 1
    util = np.asarray(utilization, float)
    prev, cur = late[:, :-1].ravel(), late[:, 1:].ravel()
    return {
        "monthly_late_share": round(float(late.mean()), 4),
        "late_persistence": round(float(cur[prev].mean()), 4),          # P(late | late last month)
        "late_after_on_time": round(float(cur[~prev].mean()), 4),       # P(late | on time last month)
        "util_mean_abs_change": round(float(np.abs(np.diff(util, axis=1)).mean()), 4),
        "util_corr_first_last": round(float(np.corrcoef(util[:, 0], util[:, -1])[0, 1]), 4),
    }


def summarize_behavior(monthly: pd.DataFrame) -> pd.DataFrame:
    """One row per account (index account_id) with the B-score input features in BEHAVIOR_FEATURES."""
    last = monthly["month"].max()
    m = monthly.assign(late=monthly["dpd"] > 0, late30=monthly["dpd"] >= 2)
    g = m.groupby("account_id", sort=False)
    recent = m[m["month"] > last - 3].groupby("account_id", sort=False)
    early = m[m["month"] <= 3].groupby("account_id", sort=False)
    out = pd.DataFrame({
        "late_months": g["late"].sum().astype(int),
        "late30_months": g["late30"].sum().astype(int),
        "max_dpd": g["dpd"].max(),
        "late_last3": recent["late"].sum().astype(int),
        "util_mean": g["utilization"].mean(),
        "util_last3": recent["utilization"].mean(),
    })
    out["util_trend"] = out["util_last3"] - early["utilization"].mean()
    return out[list(BEHAVIOR_FEATURES)]
