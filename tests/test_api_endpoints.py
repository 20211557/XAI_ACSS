"""과제 명세 API 엔드포인트 7개 (+ 대시보드용 2개): 응답 형식, 실제/더미 표시, 입력 검증."""

import ast
import json
import math
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.api.schemas import _APPROVE_EXAMPLE, _REJECT_EXAMPLE
from src.config import PROJECT_ROOT, load_config

client = TestClient(app)
SUMMARY = json.loads((PROJECT_ROOT / "reports" / "final_summary.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def model_ready():
    """배포 모델. Windows XGBoost 는 macOS 에서 저장한 모델을 읽지 못한다 (README, Windows 주의)."""
    from src.models.predictor import get_model

    try:
        return get_model()
    except Exception as exc:
        if sys.platform == "win32":
            pytest.skip(f"Windows 에서는 배포 모델을 불러올 수 없음, dev 컨테이너에서 실행: {exc}")
        raise


def test_predict_returns_spec_fields_within_2_seconds(model_ready):
    start = time.perf_counter()
    response = client.post("/predict", json=_APPROVE_EXAMPLE)
    elapsed = time.perf_counter() - start

    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["credit_score"] <= 1000
    assert body["approval_status"] in ("APPROVED", "REJECTED")
    assert 0 <= body["default_probability"] <= 1
    assert body["risk_grade"] in list("ABCDE")
    assert elapsed < load_config()["performance_targets"]["predict_latency_sec_max"]


def test_predict_examples_are_approved_and_rejected(model_ready):
    approved = client.post("/predict", json=_APPROVE_EXAMPLE).json()
    rejected = client.post("/predict", json=_REJECT_EXAMPLE).json()

    assert approved["approval_status"] == "APPROVED"
    assert rejected["approval_status"] == "REJECTED"
    assert approved["credit_score"] > rejected["credit_score"]


def test_predict_validates_input():
    too_young = {**_APPROVE_EXAMPLE, "age": 12}
    bad_rate = {**_APPROVE_EXAMPLE, "telecom_payment_rate": 1.5}

    assert client.post("/predict", json=too_young).status_code == 422
    assert client.post("/predict", json=bad_rate).status_code == 422


def test_predict_accepts_missing_values(model_ready):
    """null 은 학습 데이터 중앙값으로 대체되고, 소득 결측은 학습 때처럼 플래그가 된다."""
    payload = {**_APPROVE_EXAMPLE, "MonthlyIncome": None, "telecom_payment_rate": None}
    explained = client.post("/explain", json=payload).json()

    assert explained["feature_values"]["income_missing"] == 1
    assert explained["feature_values"]["DebtRatio"] is None


def test_explain_returns_top5_reasons_with_required_fields(model_ready):
    body = client.post("/explain", json=_REJECT_EXAMPLE).json()
    reasons = body["rejection_reasons"]

    assert body["approval_status"] == "REJECTED"
    assert load_config()["explainer"]["rejection_reasons_min"] <= len(reasons) <= 5
    for r in reasons:
        assert {"feature", "current_value", "shap_contribution", "explanation"} <= set(r)
        assert r["shap_contribution"] < 0 and "기여도" in r["explanation"]
    contributions = [r["shap_contribution"] for r in reasons]
    assert contributions == sorted(contributions)


def test_explain_shap_values_add_up_to_predicted_log_odds(model_ready):
    body = client.post("/explain", json=_REJECT_EXAMPLE).json()
    p = body["default_probability"]

    total = body["base_value"] + sum(body["shap_values"].values())
    assert total == pytest.approx(math.log(p / (1 - p)), abs=1e-3)
    assert len(body["shap_values"]) == 21


def test_fairness_returns_di_and_equalized_odds_from_fairness_module():
    body = client.get("/fairness", params={"attribute": "age_band"}).json()
    metrics = json.loads(
        (PROJECT_ROOT / "reports" / "fairness" / "fairness_metrics.json").read_text(
            encoding="utf-8"
        )
    )

    assert {"di_ratio", "equalized_odds_tpr_diff", "equalized_odds_fpr_diff"} <= set(body)
    assert body["di_ratio"] == metrics["age_band"]["di_ratio_min_over_max"]
    assert set(body["attributes"]) == {"gender", "age_band"}
    assert body["is_dummy"] is False


def test_fairness_age_band_passes_after_reweighting():
    """v2.0 is trained with age-band reweighting, so the age-band EO gap (0.121 in v1.0) passes."""
    age = client.get("/fairness", params={"attribute": "age_band"}).json()

    assert age["eo_pass"] is True and age["di_pass"] is True
    assert client.get("/fairness", params={"attribute": "unknown"}).status_code == 422


def test_mitigation_compares_real_before_and_after():
    body = client.get("/fairness/mitigation").json()

    assert body["before_is_dummy"] is False and body["after_is_dummy"] is False
    assert body["method"] == load_config()["fairness"]["mitigation"]["api_method"]
    assert set(body["before"]) == set(body["after"]) == {"gender", "age_band"}
    # the age-band Equalized Odds gap fails before mitigation and passes after
    assert body["before"]["age_band"]["eo_pass"] is False
    assert body["after"]["age_band"]["eo_pass"] is True


def test_model_version_is_consistent_across_endpoints():
    """/health 와 /metrics 가 같은 이름으로 최근 학습 결과(final_summary.json)의 모델을 가리킨다."""
    health = client.get("/health").json()
    metrics = client.get("/metrics").json()
    shipped = Path(SUMMARY["model_file"]).stem

    assert health["model_version"] == metrics["model_version"] == shipped
    assert health["trained_model_version"] == shipped and health["model_version_match"] is True


def test_health_flags_model_version_mismatch(monkeypatch):
    from src.api import main

    monkeypatch.setattr(main.settings, "model_version", "v9.9")
    body = client.get("/health").json()

    assert body["status"] == "healthy" and body["model_version"] == "xgboost_v9.9"
    assert body["model_version_match"] is False


def test_metrics_match_final_summary():
    body = client.get("/metrics").json()
    test = SUMMARY["test"]

    for key in ("auc", "ks", "precision", "recall", "f1"):
        assert body[key] == test[key]
    cm = body["confusion_matrix"]
    assert cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"] == test["rows"]
    assert cm["tp"] / (cm["tp"] + cm["fn"]) == pytest.approx(test["recall"], abs=1e-3)
    assert body["is_dummy"] is False


def test_metrics_curves_are_real_test_set_curves():
    """ROC / PR points come from the shipped model's test scores (reports/test_curves.json):
    the approval cutoff sits on both curves at the reported precision and recall."""
    body = client.get("/metrics").json()
    test = SUMMARY["test"]
    roc, pr = body["roc_curve"], body["pr_curve"]

    assert roc["is_dummy"] is False and pr["is_dummy"] is False
    assert roc["source"] == pr["source"] == "reports/test_curves.json"
    assert roc["auc"] == pytest.approx(test["auc"], abs=1e-4)
    assert (roc["fpr"][0], roc["tpr"][0]) == (0.0, 0.0)
    assert (roc["fpr"][-1], roc["tpr"][-1]) == (1.0, 1.0)
    assert roc["fpr"] == sorted(roc["fpr"]) and roc["tpr"] == sorted(roc["tpr"])
    assert len(pr["recall"]) == len(pr["precision"]) == len(pr["score"])
    op = roc["operating_point"]
    assert op["recall"] == pytest.approx(test["recall"], abs=1e-4)
    assert op["precision"] == pytest.approx(test["precision"], abs=1e-4)
    assert pr["baseline"] == pytest.approx(SUMMARY["default_rate_test"], abs=1e-4)


def test_metrics_falls_back_to_marked_dummy_curves_without_the_file(monkeypatch):
    from src.api import main

    def missing(key):
        if key == "test_curves":
            raise FileNotFoundError(key)
        return original(key)

    original = main.reports.read_json
    monkeypatch.setattr(main.reports, "read_json", missing)
    body = client.get("/metrics").json()

    assert body["roc_curve"]["is_dummy"] is True and body["pr_curve"]["is_dummy"] is True
    assert "src.models.curves" in body["roc_curve"]["note"]


def test_summary_plot_image_is_served():
    """Dashboard XAI tab: the SHAP Summary Plot image (top 15 features) comes over HTTP."""
    for lang in ("ko", "en"):
        response = client.get("/explain/global/summary-plot", params={"lang": lang})
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/png"
        assert response.content.startswith(b"\x89PNG")
    assert client.get("/explain/global/summary-plot", params={"lang": "fr"}).status_code == 422


def test_anova_returns_both_tests_with_tukey_when_significant():
    body = client.get("/anova").json()

    for key in ("test_1", "test_2"):
        t = body[key]
        assert {"f_statistic", "p_value", "effect_size_eta_squared"} <= set(t)
        assert 0 <= t["effect_size_eta_squared"] <= 1
        assert (t["post_hoc_tukey"] is not None) == t["is_significant"]
    assert body["test_1"]["is_significant"]  # 과제 기준: 최소 1개 검증이 p < 0.05

    # 보너스: 세그먼트 × 피처 구성 이원 ANOVA, 칸당 5 × 5 폴드
    t3 = body["test_3"]
    assert [e["term"] for e in t3["effects"]] == ["segment", "features", "segment:features"]
    assert all(0 <= e["partial_eta_squared"] <= 1 for e in t3["effects"])
    assert [c["n"] for c in t3["cell_means"]] == [25] * 4
    assert t3["paired_check"]["n_pairs"] == 25


def _lifecycle_stage(n: int) -> dict:
    path = PROJECT_ROOT / "reports" / "lifecycle" / f"stage{n}_summary.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_lifecycle_summary_serves_committed_reports_of_the_shipped_model():
    """Dashboard post-approval tab: the summaries of python -m src.lifecycle, computed with the
    shipped A-score model (xgboost_v2.0) and passed through unchanged."""
    from src.api.schemas import LifecycleSummaryResponse

    response = client.get("/lifecycle/summary")
    assert response.status_code == 200
    body = response.json()
    LifecycleSummaryResponse.model_validate(body)
    stage1, stage2, stage3 = (_lifecycle_stage(n) for n in (1, 2, 3))
    shipped = Path(SUMMARY["model_file"]).stem

    assert body["model_version"] == "xgboost_v2.0" == shipped
    assert stage1["model"] == stage2["model"] == stage3["model"] == shipped
    assert set(body["stage_model_versions"].values()) == {shipped}
    assert body["model_match"] is True and body["is_dummy"] is False
    assert body["source"].count("reports/lifecycle/stage") == 3
    assert body["rows"] == stage1["rows"] and body["main_scenario"] == stage3["scenario"]

    # limit tiers and approval rates per scenario (spec keeps the 475 approval rule)
    spec = next(s for s in body["scenarios"] if s["scenario"] == "spec")
    assert spec["small_min_score"] == 475
    assert spec["approval_rate"] == stage1["scenarios"]["spec"]["tiers"]["approval_rate"]
    assert sum(t["rows"] for t in spec["tiers"]) == stage1["rows"]
    # break-even rates: every band, 9 assumptions each, the band below 455 never within the cap
    assert [b["band"] for b in body["break_even"]] == list(stage1["break_even"])
    below = next(b for b in body["break_even"] if b["band"] == "below_455")
    assert below["assumptions"] == 9 and below["assumptions_within_cap"] == 0
    assert below["rate_min"] > body["rate_cap"]
    # small-line band: B-score separates it far better than the A-score
    small = next(x for x in body["bscore"]["small_tier"] if x["scenario"] == "spec")
    assert small["ascore_auc"] == stage2["auc"]["small_tier_by_scenario"]["spec"]["ascore"]
    assert small["bscore_auc"] > small["ascore_auc"]
    assert all(i["coefficient"] >= 0 for i in body["bscore"]["inputs"])
    # month-12 actions with later default rates, and the rules behind them
    actions = {a["action"]: a for a in body["actions"]["spec"]}
    assert actions["suspend"]["default_rate"] > actions["keep"]["default_rate"]
    reference = stage2["scenarios"]["spec"]["actions_all"]
    assert actions["increase"]["accounts"] == reference["increase"]["accounts"]
    assert {r["action"] for r in body["action_rules"]} == set(actions)


def test_lifecycle_summary_guidance_and_seed_fairness():
    body = client.get("/lifecycle/summary").json()
    stage3 = _lifecycle_stage(3)
    g = body["guidance"]

    small = next(r for r in g["rows"] if r["group"] == "small_tier" and r["subgroup"] == "all")
    reference = stage3["guidance"]["small_tier"]["all"]
    assert small["within_6m"] == reference["achievable_at_6m_share"]
    assert small["within_6m_without_bill_payments"] < small["within_6m"]
    assert small["within_6m"] + small["within_12m"] + small["not_achievable"] == pytest.approx(
        1, abs=0.002
    )
    assert g["examples"] and all(e["message_ko"] for e in g["examples"])
    # fairness over 20 seeds, each next to its random (shuffled-group) baseline
    fair = body["fairness"]
    assert fair["seeds"] == 20
    rows = {(r["outcome"], r["attribute"]): r for r in fair["rows"]}
    assert set(rows) == {(o, a) for o in ("not_cut", "step_up") for a in ("gender", "age_band")}
    step_age = rows["step_up", "age_band"]
    seeds = stage3["fairness_over_seeds"]["summary"]["step_up"]["age_band"]
    assert step_age["eo_gap_mean"] == seeds["eo_gap"]["mean"]
    assert 0 < step_age["baseline_eo_gap_mean"] <= step_age["baseline_eo_gap_p95"]


def test_lifecycle_summary_is_404_without_the_reports(monkeypatch):
    from src.api import main

    def missing(key):
        if key.startswith("lifecycle_"):
            raise FileNotFoundError(key)
        return original(key)

    original = main.reports.read_json
    monkeypatch.setattr(main.reports, "read_json", missing)
    response = client.get("/lifecycle/summary")

    assert response.status_code == 404
    assert "python -m src.lifecycle" in response.json()["detail"]


def test_dashboard_helper_endpoints():
    shap_global = client.get("/explain/global").json()
    features = client.get("/features").json()["features"]

    assert shap_global["features"][0]["rank"] == 1 and not shap_global["is_dummy"]
    assert len(features) == 17
    assert {f["group"] for f in features} == {"credit", "alternative"}


def test_dashboard_never_imports_ml_libraries():
    """MSA: 대시보드는 모델을 직접 로드하지 않는다."""
    banned = {
        "joblib",
        "pickle",
        "sklearn",
        "xgboost",
        "lightgbm",
        "shap",
        "mlflow",
        "src.models",
        "src.explainer",
        "src.api",
    }
    for path in (PROJECT_ROOT / "src" / "dashboard").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported = {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        }
        imported |= {
            node.module
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module
        }
        assert not {m for m in imported if any(m == b or m.startswith(b + ".") for b in banned)}, (
            path.name
        )
