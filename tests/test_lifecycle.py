"""Lifecycle experiment, stage 1: credit-line tiers and simulated monthly behavior (synthetic labels)."""
import numpy as np
import pandas as pd
import pytest

from src.lifecycle.accounts import assign_tiers, credit_limits, load_config
from src.lifecycle.behavior import BEHAVIOR_FEATURES, simulate_behavior, summarize_behavior

CFG = load_config()


def _labels(n=4000, rate=0.07, seed=0):
    return (np.random.default_rng(seed).random(n) < rate).astype(int)


def test_config_scenarios_and_limits():
    for s in CFG["scenarios"].values():
        assert s["small_min_score"] <= s["standard_min_score"]
    assert 0 < CFG["limits"]["small"] < CFG["limits"]["standard"]
    t = CFG["behavior"]["dpd_thresholds"]
    assert t == sorted(t) and len(t) == 3


def test_spec_scenario_keeps_the_approval_cutoff():
    from src.models.scoring import load_config as load_scoring
    scoring = load_scoring()
    cutoff = min(g["min_score"] for g in scoring["grades"] if g["grade"] in scoring["approval"]["approve_grades"])
    assert CFG["scenarios"]["spec"]["small_min_score"] == cutoff
    assert CFG["scenarios"]["extended"]["small_min_score"] < cutoff


def test_tier_boundaries():
    s = CFG["scenarios"]["spec"]
    score = np.array([s["standard_min_score"], s["standard_min_score"] - 1, s["small_min_score"],
                      s["small_min_score"] - 1])
    tier = assign_tiers(score, s)
    assert list(tier) == ["standard", "small", "small", "declined"]
    assert list(credit_limits(tier, CFG["limits"])) == [CFG["limits"]["standard"], CFG["limits"]["small"],
                                                         CFG["limits"]["small"], 0]
    with pytest.raises(ValueError):
        assign_tiers(score, {"standard_min_score": 400, "small_min_score": 500})


def test_behavior_is_reproducible_and_well_formed():
    y = _labels()
    a, b = simulate_behavior(y, CFG), simulate_behavior(y, CFG)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == len(y) * CFG["observation_months"]
    assert a["dpd"].between(0, 3).all(), "no 90+ month inside the observation window"
    assert a["utilization"].between(0, 1).all()
    util = a.pivot(index="account_id", columns="month", values="utilization")
    assert util[1].corr(util[CFG["observation_months"]]) > 0.4, "utilization should be stable per person"


def test_line_management_rules():
    from src.lifecycle.bscore import manage_lines
    std, small = CFG["limits"]["standard"], CFG["limits"]["small"]
    limit = np.array([small, small, std, std, std, std], float)
    tier = np.array(["small", "small", "standard", "standard", "standard", "standard"])
    util = np.array([0.5, 0.5, 0.2, 0.9, 0.4, 0.5])
    grade = np.array(["A", "C", "D", "D", "E", "A"])
    out = manage_lines(limit, util, grade, tier, CFG)
    assert list(out["action"]) == ["increase", "keep", "decrease", "decrease", "suspend", "keep"]
    to = CFG["increase"]["to_tier"]
    assert out["tier"][0] == to and out["limit"][0] == CFG["limits"][to], "small line steps up"
    assert out["drawn"][0] == 0.5 * CFG["limits"][to]
    assert out["limit"][1] == small and out["drawn"][1] == 0.5 * small
    assert out["limit"][2] == std * CFG["actions"]["D"]["multiplier"]
    assert out["limit"][3] == 0.9 * std, "a cut never goes below the drawn balance"
    assert out["limit"][4] == out["drawn"][4] == 0.4 * std, "suspended line shrinks to the balance"
    assert out["limit"][5] == std and out["tier"][5] == "standard", "only small lines are increased"


def test_profit_and_loss_arithmetic():
    from src.lifecycle.bscore import profit_and_loss
    e = CFG["economics"]
    lines = pd.DataFrame({"tier": ["standard", "small"], "limit": [1000.0, 200.0], "drawn": [400.0, 100.0]})
    r = profit_and_loss(lines, np.array([0, 1]), CFG)
    assert r["revenue"] == round(e["annual_rate"]["standard"] * 400, 1)
    assert r["loss"] == round(e["lgd"] * (100 + e["ccf"] * 100), 1)
    assert r["net"] == round(r["revenue"] - r["loss"], 1)


def test_break_even_rate():
    from src.lifecycle.economics import break_even_rate, break_even_table
    # Fully drawn line: interest (1 - p) r must cover p x lgd, so r = p x lgd / (1 - p)
    assert break_even_rate(0.1, 0.8, 1.0, 0.5) == pytest.approx(0.1 * 0.8 / 0.9)
    # Lower utilization needs a higher rate (less interest-bearing balance, same exposure share)
    assert break_even_rate(0.1, 0.8, 0.3, 0.5) > break_even_rate(0.1, 0.8, 1.0, 0.5)
    assert break_even_rate(0.0, 0.8, 0.5, 0.5) == 0
    t = break_even_table(np.array([600, 500, 500, 460]), np.array([0, 0, 1, 1]), CFG)
    assert t["small"]["accounts"] == 2 and t["small"]["default_rate"] == 0.5
    assert t["standard"]["default_rate"] == 0 and t["below_455"]["accounts"] == 0


def test_bscore_is_out_of_fold_and_beats_chance():
    from sklearn.metrics import roc_auc_score
    from src.lifecycle.bscore import bscore_inputs, out_of_fold_pd
    y = _labels()
    f = summarize_behavior(simulate_behavior(y, CFG))
    a_pd = np.random.default_rng(1).uniform(0.01, 0.2, len(y))
    X = bscore_inputs(f, a_pd, CFG)
    p = out_of_fold_pd(X, y, CFG)
    assert p.shape == y.shape and ((p > 0) & (p < 1)).all()
    assert roc_auc_score(y, p) > 0.7


def test_structure_stats():
    from src.lifecycle.behavior import structure_stats
    late = np.array([[0, 1, 1, 0], [2, 0, 0, 0]])
    util = np.array([[0.1, 0.3, 0.2, 0.2], [0.5, 0.5, 0.7, 0.9]])
    s = structure_stats(late, util)
    assert s["monthly_late_share"] == 3 / 8
    assert s["late_persistence"] == pytest.approx(1 / 3, abs=1e-4)    # late months followed by: late, on time, on time
    assert s["late_after_on_time"] == pytest.approx(1 / 3, abs=1e-4)  # on-time months followed by: late, on time, on time
    assert s["util_mean_abs_change"] == pytest.approx(np.abs(np.diff(util, axis=1)).mean(), abs=1e-4)


def test_bscore_sign_check():
    # The real model's signs are checked at run time (python -m src.lifecycle stops on a negative one);
    # synthetic samples are too small and too different to guarantee them here.
    from src.lifecycle.bscore import check_signs
    assert "late30_months" not in CFG["bscore"]["features"]
    check_signs({"late_months": 0.1, "max_dpd": 0.0})
    with pytest.raises(ValueError):
        check_signs({"late_months": 0.1, "max_dpd": -0.01})


def test_defaulters_behave_worse():
    y = _labels()
    f = summarize_behavior(simulate_behavior(y, CFG))
    assert list(f.columns) == list(BEHAVIOR_FEATURES)
    by = f.groupby(y).mean()
    for c in ("late_months", "late30_months", "max_dpd", "late_last3", "util_mean", "util_trend"):
        assert by.loc[1, c] > by.loc[0, c], c
