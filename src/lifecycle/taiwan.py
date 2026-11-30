"""Reference behavior statistics from real card data (UCI Taiwan "default of credit card clients").

Used only to calibrate the behavior simulator (configs/lifecycle.yaml). Measures the same structure
statistics as the simulator, the AUC added by utilization on top of late history, and the AUC gain from
adding 6 months of behavior to application-time information, overall and in the middle band.

Cleaning (the usual reading of the PAY codes): -2 no use, -1 paid in full, 0 revolving after the minimum
payment are on time; 1 to 9 are months of delay. Utilization = bill amount / credit limit, clipped to [0, 1].

Run (no model needed):  python -m src.lifecycle.taiwan   -> reports/lifecycle/taiwan_reference.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import PROJECT_ROOT
from src.lifecycle.accounts import load_config
from src.lifecycle.behavior import structure_stats

OUT = PROJECT_ROOT / "reports" / "lifecycle" / "taiwan_reference.json"
PAY = ["PAY_6", "PAY_5", "PAY_4", "PAY_3", "PAY_2", "PAY_0"]          # April to September 2005
BILL = [f"BILL_AMT{i}" for i in (6, 5, 4, 3, 2, 1)]
TARGET = "default.payment.next.month"


def load(path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Raw frame, PAY levels, utilization (both clients x months, oldest first) and the label."""
    df = pd.read_csv(path)
    pay = df[PAY].to_numpy()
    util = np.clip(df[BILL].to_numpy(float) / df["LIMIT_BAL"].to_numpy(float)[:, None], 0, 1)
    return df, pay, util, df[TARGET].to_numpy(int)


def _oof(X: pd.DataFrame, y: np.ndarray, seed: int) -> np.ndarray:
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    return cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]


def reference(path, seed: int = 42) -> dict:
    df, pay, util, y = load(path)
    late = pay >= 1
    static = pd.DataFrame({"log_limit": np.log(df["LIMIT_BAL"]), "age": df["AGE"],
                           "edu_grad": df["EDUCATION"] == 1, "edu_univ": df["EDUCATION"] == 2,
                           "married": df["MARRIAGE"] == 1}).astype(float)
    late_f = pd.DataFrame({"late_months": late.sum(1), "late30_months": (pay >= 2).sum(1),
                           "max_dpd": pay.max(1).clip(0), "late_last3": late[:, -3:].sum(1)}).astype(float)
    util_f = pd.DataFrame({"util_mean": util.mean(1), "util_last3": util[:, -3:].mean(1),
                           "util_trend": util[:, -3:].mean(1) - util[:, :3].mean(1)})
    p_static = _oof(static, y, seed)
    p_late = _oof(pd.concat([static, late_f], axis=1), y, seed)
    p_all = _oof(pd.concat([static, late_f, util_f], axis=1), y, seed)
    decile = pd.qcut(p_static, 10, labels=False)
    middle = (decile >= 3) & (decile <= 6)
    auc = lambda p, m=slice(None): round(float(roc_auc_score(y[m], p[m])), 4)
    single = pd.concat([late_f, util_f], axis=1)
    return {
        "source": "UCI default of credit card clients (Taiwan, Apr-Sep 2005), CSV copy",
        "rows": int(len(y)),
        "default_rate": round(float(y.mean()), 4),
        "structure": structure_stats(pay, util),
        "single_feature_auc": {c: round(float(roc_auc_score(y, single[c])), 4) for c in single},
        "auc": {"application_only": auc(p_static), "plus_late": auc(p_late), "plus_late_and_util": auc(p_all)},
        "util_auc_gain_over_late": round(auc(p_all) - auc(p_late), 4),
        "middle_band": {"definition": "deciles 4-7 of the application-only score", "rows": int(middle.sum()),
                        "application_only": auc(p_static, middle), "plus_behavior": auc(p_all, middle),
                        "gain": round(auc(p_all, middle) - auc(p_static, middle), 4)},
    }


def main() -> None:
    cfg = load_config()
    path = PROJECT_ROOT / cfg["taiwan_data"]
    if not path.exists():
        raise FileNotFoundError(f"{cfg['taiwan_data']} not found: see taiwan_data in configs/lifecycle.yaml")
    out = reference(path, cfg["seed"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
