"""POST /lifecycle/review, GET /lifecycle/presets: one customer from screening to the month-12
review.

The B-score file (models/bscore_<model>.joblib) is written by python -m src.lifecycle; these tests
check that it matches the committed stage-2 summary and that the review follows the lifecycle rules.
"""

import json
import re
import sys

import pytest
from fastapi.testclient import TestClient

from src.api import lifecycle as service
from src.api.main import app
from src.api.schemas import _APPROVE_EXAMPLE, _REJECT_EXAMPLE, _SMALL_LINE_EXAMPLE
from src.config import PROJECT_ROOT, get_settings

client = TestClient(app)
LCFG = service.lifecycle_config()


@pytest.fixture(scope="module")
def model_ready():
    """Shipped model. Windows XGBoost cannot read it (README): use the dev container."""
    from src.models.predictor import get_model

    try:
        return get_model()
    except Exception as exc:
        if sys.platform == "win32":
            pytest.skip(f"cannot load the shipped model on Windows, use the dev container: {exc}")
        raise


@pytest.fixture(scope="module")
def presets():
    return {p["key"]: p["months"] for p in client.get("/lifecycle/presets").json()["presets"]}


def _review(application: dict, months: list[dict]) -> dict:
    response = client.post("/lifecycle/review", json={"application": application, "months": months})
    assert response.status_code == 200, response.text
    return response.json()


def test_presets_cover_the_observation_window(presets):
    body = client.get("/lifecycle/presets").json()

    assert body["observation_months"] == LCFG["observation_months"]
    assert set(presets) == {"steady", "average", "worsening"}
    assert all(len(m) == LCFG["observation_months"] for m in presets.values())
    late = {k: sum(m["dpd"] > 0 for m in v) for k, v in presets.items()}
    assert late["steady"] == 0 < late["average"] < late["worsening"]


def test_bscore_file_matches_the_lifecycle_summary():
    from src.lifecycle.__main__ import bscore_path

    bundle = service.bscore_bundle()
    stage2 = json.loads((PROJECT_ROOT / "reports" / "lifecycle" / "stage2_summary.json")
                        .read_text(encoding="utf-8"))
    coefs = {c: round(float(v), 4) for c, v in zip(bundle["features"], bundle["model"][-1].coef_[0],
                                                   strict=True)}

    assert service.bscore_path() == bscore_path()
    assert bundle["ascore_model"] == get_settings().model_id == stage2["model"]
    assert bundle["features"] == [*LCFG["bscore"]["features"], "ascore_logodds"]
    assert coefs == stage2["coefficients"]       # same fit as the committed summary
    assert len(bundle["refits"]) == LCFG["guidance"]["robustness"]["models"]


def test_small_line_example_starts_in_the_small_band(model_ready):
    score = client.post("/predict", json=_SMALL_LINE_EXAMPLE).json()["credit_score"]
    spec = LCFG["scenarios"][LCFG["guidance"]["scenario"]]

    assert spec["small_min_score"] <= score < spec["standard_min_score"]


def test_small_line_review_follows_the_records(model_ready, presets):
    limits = LCFG["limits"]
    steady = _review(_SMALL_LINE_EXAMPLE, presets["steady"])
    average = _review(_SMALL_LINE_EXAMPLE, presets["average"])
    worse = _review(_SMALL_LINE_EXAMPLE, presets["worsening"])

    assert {r["tier"] for r in (steady, average, worse)} == {"small"}
    assert steady["line"] == limits["small"] and steady["reviewed"]
    assert steady["b_score"] > average["b_score"] > worse["b_score"]
    # good record: step-up to the higher small line, guided to keep it
    assert steady["action"] == "increase" and steady["new_line"] == limits["step_up"]
    assert steady["guidance"]["goal"] == "keep_increase"
    # average record: line kept, guided toward the increase bar
    assert average["action"] == "keep" and average["new_line"] == limits["small"]
    assert average["guidance"]["goal"] == "increase"
    assert average["guidance"]["target_score"] > average["b_score"]
    # worsening record: cut, never below the balance, guided to restore the line
    assert worse["action"] in ("decrease", "suspend")
    assert worse["balance"] <= worse["new_line"] < worse["line"]
    assert worse["guidance"]["goal"] == "restore"
    assert any("연체" in r["text_ko"] for r in worse["reasons"])
    # customer messages give behaviors and amounts, never the score
    for r in (steady, average, worse):
        assert re.search(r"\d+\s*점", r["guidance"]["message_ko"]) is None


def test_single_path_guidance_matches_build_guidance(model_ready, presets):
    """The API's fast guidance gives the same path, keep rate and messages as the batch function."""
    import numpy as np

    from src.api.schemas import CreditApplication
    from src.lifecycle.behavior import window_features
    from src.lifecycle.bscore import b_grades, bscore_inputs, manage_lines
    from src.lifecycle.guidance import build_guidance, goals
    from src.models.scoring import load_config as load_scoring

    bundle, scoring_cfg = service.bscore_bundle(), load_scoring()
    inputs = CreditApplication.model_validate(_SMALL_LINE_EXAMPLE).model_inputs()
    a_pd = model_ready.predict(model_ready.prepare([inputs]))["pd"].to_numpy()
    tier, line = np.array(["small"], dtype=object), float(LCFG["limits"]["small"])
    seen = set()
    for months in presets.values():
        arr = service.month_arrays(months)
        behavior = window_features(arr)
        X = bscore_inputs(behavior, a_pd, LCFG)
        score, grade = b_grades(bundle["model"].predict_proba(X)[:, 1], scoring_cfg)
        action = manage_lines(np.array([line]), behavior["util_last3"].to_numpy(), grade, tier,
                              LCFG)["action"].to_numpy()
        goal = goals(tier, action, LCFG)[0]
        full = build_guidance(bundle["model"], X, arr, a_pd, tier, action, score, np.array([line]),
                              LCFG, scoring_cfg, bundle["refits"]).iloc[0]
        fast = service.path_guidance(bundle["model"], bundle["refits"], arr, a_pd, goal, line,
                                     LCFG, scoring_cfg)
        seen.add(goal)
        assert fast["horizon_months"] == full["horizon_months"]
        assert fast["required_amount"] == full["required_amount"]
        assert fast["current_amount"] == full["current_amount"]
        assert fast["keep_rate"] == full["keep_rate"]
        assert (fast["target_score"], fast["path_score"]) == (full["target_score"],
                                                                full["path_score"])
        assert (fast["message_ko"], fast["message_en"]) == (full["message_ko"], full["message_en"])
    assert seen == {"increase", "keep_increase", "restore"}


def test_standard_and_declined_customers(model_ready, presets):
    standard = _review(_APPROVE_EXAMPLE, presets["worsening"])
    declined = _review(_REJECT_EXAMPLE, presets["steady"])

    assert standard["tier"] == "standard" and standard["line"] == LCFG["limits"]["standard"]
    assert standard["new_line"] <= standard["line"]     # a standard line is never increased
    if standard["action"] == "keep":
        assert standard["guidance"] is None
    assert declined["tier"] == "declined" and declined["line"] == 0
    assert not declined["reviewed"] and declined["b_score"] is None
    assert "/recourse" in declined["note"]


def test_review_rejects_bad_records(model_ready, presets):
    short = presets["steady"][:-1]
    bad_dpd = [dict(presets["steady"][0], dpd=4), *presets["steady"][1:]]

    for months in (short, bad_dpd):
        response = client.post("/lifecycle/review",
                               json={"application": _SMALL_LINE_EXAMPLE, "months": months})
        assert response.status_code == 422


def test_review_is_503_without_the_bscore_file(model_ready, presets, monkeypatch, tmp_path):
    monkeypatch.setattr(service, "bscore_path", lambda: tmp_path / "missing.joblib")
    service.bscore_bundle.cache_clear()
    try:
        payload = {"application": _SMALL_LINE_EXAMPLE, "months": presets["steady"]}
        response = client.post("/lifecycle/review", json=payload)
    finally:
        monkeypatch.undo()
        service.bscore_bundle.cache_clear()

    assert response.status_code == 503
    assert "python -m src.lifecycle" in response.json()["detail"]
