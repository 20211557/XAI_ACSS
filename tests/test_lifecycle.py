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


def _habits(n, seed=4):
    """Application-time alternative data (the ALT_HABIT columns), like data/processed/gmsc_sim.csv."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"telecom_payment_rate": rng.beta(8, 1.5, n), "utility_payment_rate": rng.beta(8, 1.5, n),
                         "spending_consistency": 100 * rng.beta(5, 2, n)})


def _features(y):
    return summarize_behavior(simulate_behavior(y, CFG, habits=_habits(len(y))))


def test_alternative_months():
    y = _labels()
    plain, alt = simulate_behavior(y, CFG), simulate_behavior(y, CFG, habits=_habits(len(y)))
    pd.testing.assert_frame_equal(plain, alt[plain.columns])   # alternative months never change dpd or use
    assert set(alt["telecom_paid"].unique()) <= {0, 1} and alt["spending_consistency"].between(0, 100).all()
    f = summarize_behavior(alt)
    by = f.groupby(y).mean()
    for c in ("telecom_missed_months", "utility_missed_months", "spending_inconsistency"):
        assert by.loc[1, c] > by.loc[0, c], c
    # A better payment habit at approval means fewer missed bills afterwards
    h = _habits(len(y))
    good = h["telecom_payment_rate"].to_numpy() > h["telecom_payment_rate"].median()
    assert f["telecom_missed_months"][good].mean() < f["telecom_missed_months"][~good].mean()


def test_bscore_is_out_of_fold_and_beats_chance():
    from sklearn.metrics import roc_auc_score
    from src.lifecycle.bscore import bscore_inputs, out_of_fold_pd
    y = _labels()
    f = _features(y)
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


def test_guidance_targets_and_goals():
    from src.lifecycle.guidance import goals, target_scores
    from src.models.scoring import load_config as load_scoring
    bars = target_scores(CFG, load_scoring())
    assert bars == {"increase": 530, "restore": 475}
    tier = np.array(["small", "small", "small", "standard", "standard"])
    action = np.array(["keep", "increase", "suspend", "decrease", "keep"])
    assert list(goals(tier, action, CFG)) == ["increase", "keep_increase", "restore", "restore", "none"]


def _months(n, util=0.5):
    w = CFG["observation_months"]
    return {"dpd": np.zeros((n, w), int), "utilization": np.full((n, w), util),
            "telecom_paid": np.ones((n, w), int), "utility_paid": np.ones((n, w), int),
            "spending_consistency": np.full((n, w), 70.0)}


def _model():
    """B-score fit on synthetic B-score inputs, then every coefficient forced > 0 (what check_signs
    enforces on the real model), so the scaler sees realistic input ranges."""
    from src.lifecycle.bscore import bscore_inputs, make_model
    y = _labels(n=2000)
    a_pd = np.random.default_rng(5).uniform(0.02, 0.1, len(y))
    model = make_model(CFG).fit(bscore_inputs(_features(y), a_pd, CFG), y)
    model[-1].coef_ = np.abs(model[-1].coef_) + 0.1
    return model


def test_what_if_window_and_monotone_utilization():
    from src.lifecycle.guidance import what_if_scores
    from src.models.scoring import load_config as load_scoring
    w, (h, h2) = CFG["observation_months"], CFG["guidance"]["horizons"]
    m = _months(3)
    m["dpd"][0, : w - h] = 2           # late only in months that leave the 6-month window
    m["dpd"][1, w - 1] = 1             # late in the last month, which stays in the 6-month window
    m["telecom_paid"][2, w - 1] = 0    # one missed bill in the last month
    model, scoring, grid = _model(), load_scoring(), [0.1, 0.5, 0.9]
    s = what_if_scores(model, m, np.full(3, 0.05), grid, CFG, scoring, h)
    assert (np.diff(s, axis=1) <= 0).all(), "more line use never raises the projected score"
    assert (s[0] > s[1]).all(), "late months that left the window no longer count"
    s2 = what_if_scores(model, m, np.full(3, 0.05), grid, CFG, scoring, h2)
    assert (s2[1] >= s[1]).all() and (s2[0] == s2[1]).all(), "after 12 months every old month is gone"
    unpaid = what_if_scores(model, m, np.full(3, 0.05), grid, CFG, scoring, h, bills_on_time=False)
    assert (unpaid[2] <= s[2]).all(), "paying the bills never lowers the score"
    assert (unpaid[:2] == s[:2]).all(), "no missed bill to repeat, no difference"


def test_path_choice_and_keep_rate():
    from src.lifecycle.guidance import keep_rates, required_util, what_if_scores
    from src.models.scoring import load_config as load_scoring
    grid = [0.1, 0.5, 0.9]
    proj = np.array([[560, 540, 500], [520, 510, 490], [600, 560, 530]])
    req = required_util(proj, np.array([530, 530, 530]), grid)
    assert req[0] == 0.5 and np.isnan(req[1]) and req[2] == 0.9, "easiest utilization that reaches the bar"
    assert CFG["guidance"]["margin"] > 0
    # Rescoring with the model that chose the path always keeps it, at either horizon
    model, scoring, m = _model(), load_scoring(), _months(3, util=0.4)
    for h in CFG["guidance"]["horizons"]:
        s = what_if_scores(model, m, np.full(3, 0.05), grid, CFG, scoring, h)
        bar = s[:, 1]                                   # the path at u = 0.5 reaches exactly this score
        req = required_util(s, bar, grid)
        k = keep_rates([model, model], m, np.full(3, 0.05), req, np.full(3, h), bar, grid, CFG, scoring)
        assert (k == 1.0).all()


def test_guidance_messages():
    from src.lifecycle.guidance import message
    hs = CFG["guidance"]["horizons"]
    line = CFG["limits"]["small"]
    on_track = message("increase", hs[0], hs, 0.4, 0.3, line, True)[0]
    lower = message("increase", hs[0], hs, 0.4, 0.6, line, True)[0]
    later = message("restore", hs[1], hs, 0.4, 0.6, line, True)[0]
    no = message("restore", None, hs, np.nan, 0.6, line, True)[0]
    assert f"약 {round(0.3 * line)}만 원" in on_track and f"{round(0.4 * line)}만 원 이하" in lower
    assert "한도의" not in on_track + lower, "no share of a line that may have changed at month 12"
    assert later.startswith(f"{hs[0]}개월 안에는 어렵지만") and f"{hs[1]}개월 뒤 재평가" in later
    assert "어렵습니다" in no and "통신비·공과금" in on_track
    assert "지금처럼" not in on_track, "the customer may have been late recently"
    for text in (on_track, lower, later, no):
        assert "점" not in text, "customer messages never mention the score"
    en = message("increase", hs[0], hs, 0.7, 0.3, 1000, True)[1]
    assert "3,000,000 KRW" in en


def test_action_fairness_shape():
    from src.config import load_config as load_project_config
    from src.lifecycle.checks import action_fairness
    action = np.array(["keep", "decrease", "increase", "keep", "suspend", "keep"])
    y = np.array([0, 1, 0, 0, 1, 0])
    small = np.array([True, True, True, False, False, False])
    groups = {"gender": pd.Series(["male", "female", "male", "female", "male", "female"])}
    out = action_fairness(action, y, small, groups, load_project_config()["fairness"])
    assert set(out) == {"not_cut", "step_up"}
    rates = {g: v["approval_rate"] for g, v in out["not_cut"]["gender"]["groups"].items()}
    assert rates == {"female": pytest.approx(2 / 3, abs=1e-4), "male": pytest.approx(2 / 3, abs=1e-4)}


def test_fairness_over_seeds_summary():
    from src.config import load_config as load_project_config
    from src.lifecycle.checks import fairness_over_seeds
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    small = np.ones(8, bool)
    groups = {"gender": pd.Series(["male", "male", "male", "male", "female", "female", "female", "female"])}
    fair = np.array(["increase", "keep"] * 4)
    skew = np.array(["increase", "increase", "increase", "increase", "keep", "keep", "keep", "keep"])
    out = fairness_over_seeds(lambda s: fair if s == 0 else skew, [0, 1], y, small, groups,
                              load_project_config()["fairness"])
    s = out["summary"]["step_up"]["gender"]
    assert s["eo_gap"]["min"] == 0 and s["eo_gap"]["max"] == 1 and s["eo_fail_share"] == 0.5
    assert len(out["runs"]) == 2 * 2 * 1     # seeds x outcomes x attributes


def test_noise_baseline_keeps_group_sizes():
    from src.config import load_config as load_project_config
    from src.lifecycle.checks import noise_baseline
    rng = np.random.default_rng(6)
    y = (rng.random(400) < 0.1).astype(int)
    action = np.where(rng.random(400) < 0.4, "increase", "keep")
    groups = {"gender": pd.Series(rng.choice(["female", "male"], 400))}
    out = noise_baseline(action, y, np.ones(400, bool), groups, load_project_config()["fairness"], 200, 0)
    s = out["step_up"]["gender"]
    g = groups["gender"].to_numpy()
    assert s["defaulters_per_group"] == {k: int(((g == k) & (y == 1)).sum()) for k in ("female", "male")}
    assert 0 <= s["eo_gap_mean"] <= s["eo_gap_p95"] <= 1 and 0 <= s["share_above_limit"] <= 1


def test_guidance_fairness_uses_small_lines_and_first_horizon():
    from src.config import load_config as load_project_config
    from src.lifecycle.checks import guidance_fairness
    gd = pd.DataFrame({"tier": ["small"] * 4 + ["standard"],
                       "horizon_months": [6, 12, 6, None, 6]})
    y = np.array([0, 0, 1, 1, 0])
    groups = {"gender": pd.Series(["female", "female", "male", "male", "male"])}
    out = guidance_fairness(gd, y, groups, 6, load_project_config()["fairness"])
    rates = {g: v["approval_rate"] for g, v in out["gender"]["groups"].items()}
    assert rates == {"female": 0.5, "male": 0.5}, "standard lines left out, 12-month paths not favorable"


def test_defaulters_behave_worse():
    y = _labels()
    f = summarize_behavior(simulate_behavior(y, CFG))
    assert list(f.columns) == list(BEHAVIOR_FEATURES)
    by = f.groupby(y).mean()
    for c in ("late_months", "late30_months", "max_dpd", "late_last3", "util_mean", "util_trend"):
        assert by.loc[1, c] > by.loc[0, c], c
