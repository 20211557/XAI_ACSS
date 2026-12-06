"""Label-driven simulation of monthly account behavior in the observation window.

Each account gets a hidden monthly stress z[i, m] built from a liability T that is consistent with the
real GMSC label (src.data.simulator.latent_default), an account-level noise term and a persistent
monthly shock. Later defaulters also drift upward toward the end of the window. z sets the month's
days-past-due bucket and the line utilization. See configs/lifecycle.yaml for the formulas.

Optional alternative-data months (alt_behavior in the config): telecom and utility bills paid on time
(1/0) and a spending-consistency score (0-100). Each starts from the account's own value at approval
(its habit) and moves with the same monthly stress z, so it adds no new default information beyond the
application data and z (the team decision: reuse existing signals).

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
# Alternative-data features, oriented so that higher = riskier (B-score coefficients must be >= 0)
ALT_FEATURES = ("telecom_missed_months", "utility_missed_months", "spending_inconsistency")
# Monthly alternative-data column -> application-time column it starts from (data/processed/gmsc_sim.csv)
ALT_HABIT = {"telecom_paid": "telecom_payment_rate", "utility_paid": "utility_payment_rate",
             "spending_consistency": "spending_consistency"}
VALUE_COLUMNS = ("dpd", "utilization", *ALT_HABIT)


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


def simulate_behavior(y: np.ndarray, cfg: dict, account_id=None, habits: pd.DataFrame | None = None
                      ) -> pd.DataFrame:
    """Monthly records: account_id, month (1-based), dpd (bucket 0-3), utilization (0-1), and with
    habits (the application-time ALT_HABIT columns, one row per account) telecom_paid, utility_paid (1/0)
    and spending_consistency (0-100).

    Seeded by cfg["seed"]; the same y, habits and config always give the same records. The alternative
    months are drawn last, so adding them never changes dpd or utilization.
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
    out = pd.DataFrame({
        "account_id": np.repeat(ids, n_months),
        "month": np.tile(np.arange(1, n_months + 1), n),
        "dpd": dpd.ravel().astype(int),
        "utilization": np.round(util.ravel(), b["util_decimals"]),
    })
    if habits is not None:
        for col, values in alternative_months(z, habits, cfg, rng).items():
            out[col] = values.ravel()
    return out


def alternative_months(z: np.ndarray, habits: pd.DataFrame, cfg: dict, rng: np.random.Generator
                       ) -> dict[str, np.ndarray]:
    """Alternative-data months from each account's application-time habit and the monthly stress z.

    Bills: P(missed) = Phi(Phi^-1(1 - rate at approval) + stress_weight * z), rate clipped to rate_clip.
    Spending consistency: value at approval - spending_stress * z + spending_noise * N(0, 1), in [0, 100].
    """
    a = cfg["alt_behavior"]
    if len(habits) != len(z):
        raise ValueError("habits needs one row per account")
    out = {}
    for col in ("telecom_paid", "utility_paid"):
        rate = np.clip(habits[ALT_HABIT[col]].to_numpy(float), *a["rate_clip"])
        p_miss = stats.norm.cdf(stats.norm.ppf(1 - rate)[:, None] + a["stress_weight"] * z)
        out[col] = (rng.random(z.shape) >= p_miss).astype(int)
    base = habits[ALT_HABIT["spending_consistency"]].to_numpy(float)[:, None]
    spend = base - a["spending_stress"] * z + a["spending_noise"] * rng.standard_normal(z.shape)
    out["spending_consistency"] = np.round(np.clip(spend, 0, 100), 1)
    return out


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


def window_features(months: dict[str, np.ndarray], index=None) -> pd.DataFrame:
    """B-score input features from one review window: BEHAVIOR_FEATURES, plus ALT_FEATURES when the
    alternative months are given.

    months: VALUE_COLUMNS name -> (accounts x months) array in time order, covering exactly the window.
    Also used for what-if windows (src.lifecycle.guidance), so both always share one definition.
    """
    dpd = np.asarray(months["dpd"])
    util = np.asarray(months["utilization"], float)
    late = dpd > 0
    out = pd.DataFrame({
        "late_months": late.sum(1).astype(int),
        "late30_months": (dpd >= 2).sum(1).astype(int),
        "max_dpd": dpd.max(1).astype(int),
        "late_last3": late[:, -3:].sum(1).astype(int),
        "util_mean": util.mean(1),
        "util_last3": util[:, -3:].mean(1),
        "util_trend": util[:, -3:].mean(1) - util[:, :3].mean(1),
    }, index=index)
    cols = list(BEHAVIOR_FEATURES)
    if all(c in months for c in ALT_HABIT):
        out["telecom_missed_months"] = (np.asarray(months["telecom_paid"]) == 0).sum(1)
        out["utility_missed_months"] = (np.asarray(months["utility_paid"]) == 0).sum(1)
        out["spending_inconsistency"] = 100 - np.asarray(months["spending_consistency"], float).mean(1)
        cols += list(ALT_FEATURES)
    return out[cols]


def to_arrays(monthly: pd.DataFrame) -> tuple[pd.Index, dict[str, np.ndarray]]:
    """Account ids (first-appearance order) and VALUE_COLUMNS name -> (accounts x months) array."""
    ids = pd.Index(monthly["account_id"].unique())
    out = {}
    for col in VALUE_COLUMNS:
        if col in monthly:
            wide = monthly.pivot(index="account_id", columns="month", values=col).loc[ids]
            out[col] = wide.sort_index(axis=1).to_numpy()
    return ids, out


def summarize_behavior(monthly: pd.DataFrame) -> pd.DataFrame:
    """One row per account (index account_id) with the B-score input features."""
    ids, months = to_arrays(monthly)
    return window_features(months, index=ids)
