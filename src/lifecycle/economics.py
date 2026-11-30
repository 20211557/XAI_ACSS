"""Break-even interest rate of a credit line from its default rate (formula in configs/lifecycle.yaml).

Uses only the real default rate of an A-score band plus assumed LGD, utilization and CCF, so it does not
depend on the behavior simulation. No funding or operating cost: the result is a lower bound.
"""
from __future__ import annotations

import numpy as np


def break_even_rate(p: float, lgd: float, utilization: float, ccf: float) -> float:
    """Annual rate at which interest from non-defaulters equals the loss from defaulters."""
    if not 0 < utilization <= 1:
        raise ValueError("utilization must be in (0, 1]")
    if p >= 1:
        return float("inf")
    return p * lgd * (utilization + ccf * (1 - utilization)) / ((1 - p) * utilization)


def break_even_table(score: np.ndarray, y: np.ndarray, cfg: dict) -> dict:
    """Per A-score band: accounts, real default rate, and the break-even rate for every (lgd, utilization)."""
    be, ccf = cfg["break_even"], cfg["economics"]["ccf"]
    score, y = np.asarray(score), np.asarray(y, int)
    out = {}
    for name, (lo, hi) in be["bands"].items():
        m = (score >= lo) & (score <= hi)
        p = float(y[m].mean()) if m.any() else None
        rates = {} if p is None else {
            f"lgd={lgd}|util={u}": round(break_even_rate(p, lgd, u, ccf), 4)
            for lgd in be["lgd"] for u in be["utilization"]
        }
        out[name] = {
            "score_range": [lo, hi],
            "accounts": int(m.sum()),
            "default_rate": None if p is None else round(p, 4),
            "break_even_rate": rates,
            "share_of_cases_within_cap": None if not rates
            else round(float(np.mean([r <= be["rate_cap"] for r in rates.values()])), 4),
        }
    return out
