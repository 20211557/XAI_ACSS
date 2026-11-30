"""Credit-line tier per applicant from the A-score: standard line, small line, or declined.

All thresholds and amounts come from configs/lifecycle.yaml.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "lifecycle.yaml"

TIERS = ("standard", "small", "declined")


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def assign_tiers(score: np.ndarray | pd.Series, scenario: dict) -> np.ndarray:
    """Tier name per row: standard at or above standard_min_score, small at or above small_min_score,
    declined below."""
    if scenario["small_min_score"] > scenario["standard_min_score"]:
        raise ValueError("small_min_score must not exceed standard_min_score")
    s = np.asarray(score)
    return np.select([s >= scenario["standard_min_score"], s >= scenario["small_min_score"]],
                     ["standard", "small"], default="declined")


def credit_limits(tier: np.ndarray, limits: dict) -> np.ndarray:
    """Credit line per row (0 for declined), in the units of configs/lifecycle.yaml."""
    return np.array([limits.get(t, 0) for t in tier], dtype=float)
