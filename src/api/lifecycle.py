"""승인 후 관리 (B-score) 서빙.

GET /lifecycle/summary: src.lifecycle (python -m src.lifecycle) 이 미리 계산한 요약 파일 3개를 읽어
응답 형태로 바꾸기만 한다. lifecycle 코드를 실행하지 않는다.
  reports/lifecycle/stage1_summary.json  한도 구간, 시나리오별 승인율, 손익분기 금리
  reports/lifecycle/stage2_summary.json  B-score AUC, 12개월 차 조치와 이후 부도율
  reports/lifecycle/stage3_summary.json  개선 안내 도달률, 공정성 (시드 20개, 무작위 기준선)

POST /lifecycle/review: 고객 한 명. 심사 점수로 첫 한도를 정하고, 입력한 12개월 기록으로 B-score 를
매겨 한도를 조정하고, 이유와 개선 안내를 만든다. 같은 python -m src.lifecycle 이 저장한 B-score 파일
(models/bscore_<모델>.joblib) 과 src.lifecycle 의 함수 (한도 구간, 기록 → 입력, 조치, 이유, 안내) 를
그대로 쓰므로 전체 분석과 같은 규칙으로 계산된다.
GET /lifecycle/presets: 12개월 기록 예시 (configs/config.yaml api.lifecycle_presets).

MLflow 는 쓰지 않는다. 금액 가정 (한도, 금리, 법정 최고금리) 은 configs/lifecycle.yaml 에서 읽는다.
교육용이며 실제 금융 의사결정에 쓰지 않는다.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from src.api import reports
from src.config import PROJECT_ROOT, get_settings, load_config

STAGE_KEYS = ("lifecycle_stage1", "lifecycle_stage2", "lifecycle_stage3")

SCENARIO_LABELS = {"spec": "기본 (명세 규칙 유지)", "extended": "확장 (비교용)"}
TIER_LABELS = {"standard": "일반 한도", "small": "소액 한도", "declined": "거절",
               "step_up": "증액된 소액 한도"}
BAND_LABELS = {
    "standard": "일반",
    "small": "소액",
    "extension": "확장",
    "below_455": "거절 구간",
}
ACTION_LABELS = {
    "increase": "단계적 증액",
    "keep": "유지",
    "decrease": "감액",
    "suspend": "이용 정지",
}
GUIDANCE_GROUP_LABELS = {
    "small_tier": "소액 한도 고객",
    "standard_cut": "일반 한도 감액·정지 고객",
}
GUIDANCE_SUBGROUP_LABELS = {
    "all": "전체",
    "thin_filers": "그중 씬파일러",
    "action_increase": "그중 증액 판정",
    "action_keep": "그중 유지 판정",
    "action_decrease": "그중 감액 판정",
    "action_suspend": "그중 정지 판정",
}
OUTCOME_LABELS = {
    "not_cut": "감액·정지되지 않음 (승인 고객 전체)",
    "step_up": "단계적 증액 (소액 한도 고객)",
}
ATTRIBUTE_LABELS = {
    "gender": "성별 (시뮬레이션)",
    "age_band": "연령대",
    "thin_filer": "씬파일러 여부",
}
GROUP_LABELS = {
    "female": "여성",
    "male": "남성",
    "20-34": "20~34세",
    "35-54": "35~54세",
    "55+": "55세 이상",
    "thin": "씬파일러",
    "general": "일반",
}
BSCORE_INPUT_LABELS = {
    "late_months": "연체한 달 수",
    "max_dpd": "가장 긴 연체 단계",
    "late_last3": "최근 3개월 연체",
    "util_mean": "평균 한도 사용률",
    "util_last3": "최근 3개월 한도 사용률",
    "util_trend": "한도 사용률 증가 추세",
    "telecom_missed_months": "통신비 미납 개월 수",
    "utility_missed_months": "공과금 미납 개월 수",
    "spending_inconsistency": "소비 비일관성",
    "ascore_logodds": "승인 당시 신용평가 (A-score)",
}


def lifecycle_config() -> dict:
    return load_config(PROJECT_ROOT / "configs" / "lifecycle.yaml")


def _scenarios(stage1: dict) -> list[dict]:
    out = []
    for name, s in stage1["scenarios"].items():
        t = s["tiers"]
        out.append({
            "scenario": name,
            "label": SCENARIO_LABELS.get(name, name),
            "standard_min_score": s["rule"]["standard_min_score"],
            "small_min_score": s["rule"]["small_min_score"],
            "tiers": [
                {
                    "tier": tier,
                    "label": TIER_LABELS[tier],
                    "rows": t[tier]["rows"],
                    "share": t[tier]["share"],
                    "thin_rows": t[tier]["thin_rows"],
                    "default_rate": t[tier]["default_rate"],
                }
                for tier in ("standard", "small", "declined")
            ],
            "approval_rate": t["approval_rate"],
            "approval_rate_thin": t["approval_rate_thin"],
            "approval_rate_not_thin": t["approval_rate_not_thin"],
        })
    return out


def _break_even(stage1: dict) -> list[dict]:
    """A-score 구간별 손익분기 금리. 키 'lgd=0.4|util=0.3' 를 가정 목록으로 푼다."""
    out = []
    for band, b in stage1["break_even"].items():
        grid = []
        for key, rate in b["break_even_rate"].items():
            parts = dict(p.split("=") for p in key.split("|"))
            grid.append({"lgd": float(parts["lgd"]), "utilization": float(parts["util"]),
                         "rate": rate})
        rates = [g["rate"] for g in grid]
        lo, hi = b["score_range"]
        out.append({
            "band": band,
            "label": BAND_LABELS.get(band, band),
            "score_min": lo,
            "score_max": hi,
            "accounts": b["accounts"],
            "default_rate": b["default_rate"],
            "rate_min": min(rates),
            "rate_max": max(rates),
            "assumptions": len(grid),
            "assumptions_within_cap": round(b["share_of_cases_within_cap"] * len(grid)),
            "grid": grid,
        })
    return out


def _bscore(stage2: dict) -> dict:
    auc = stage2["auc"]
    small = []
    for name, s in auc["small_tier_by_scenario"].items():
        lo, hi = s["score_range"]
        small.append({
            "scenario": name,
            "label": SCENARIO_LABELS.get(name, name),
            "score_min": lo,
            "score_max": hi,
            "accounts": s["accounts"],
            "defaults": s["defaults"],
            "ascore_auc": s["ascore"],
            "bscore_auc": s["bscore"],
        })
    approved = auc["approved"]
    return {
        "population_scenario": stage2["population"]["scenario"],
        "accounts": stage2["population"]["accounts"],
        "defaults": stage2["population"]["defaults"],
        "approved_ascore_auc": approved["ascore"],
        "approved_behavior_only_auc": approved["behavior_only"],
        "approved_bscore_auc": approved["bscore"],
        "small_tier": small,
        "inputs": [
            {"feature": f, "label": BSCORE_INPUT_LABELS.get(f, f), "coefficient": c}
            for f, c in sorted(stage2["coefficients"].items(), key=lambda kv: -kv[1])
        ],
        "observation_months": lifecycle_config()["observation_months"],
    }


def _actions(stage2: dict) -> dict[str, list[dict]]:
    out = {}
    for name, s in stage2["scenarios"].items():
        rows = []
        for action, label in ACTION_LABELS.items():
            every = s["actions_all"].get(action, {})
            small = s["actions_small_tier"].get(action, {})
            thin = s["actions_small_tier_thin"].get(action, {})
            rows.append({
                "action": action,
                "label": label,
                "accounts": every.get("accounts", 0),
                "default_rate": every.get("default_rate"),
                "small_accounts": small.get("accounts", 0),
                "small_default_rate": small.get("default_rate"),
                "small_thin_accounts": thin.get("accounts", 0),
                "small_thin_default_rate": thin.get("default_rate"),
            })
        out[name] = rows
    return out


def _action_rules(lcfg: dict) -> list[dict]:
    """B-score 등급별 조치 (configs/lifecycle.yaml actions) 와 등급 최저 점수 (scoring.yaml)."""
    from src.models.scoring import load_config as load_scoring

    min_score = {g["grade"]: g["min_score"] for g in load_scoring()["grades"]}
    return [
        {
            "grade": grade,
            "min_score": min_score[grade],
            "action": a["action"],
            "label": ACTION_LABELS[a["action"]],
            "multiplier": a.get("multiplier"),
        }
        for grade, a in lcfg["actions"].items()
    ]


def _guidance(stage3: dict) -> list[dict]:
    rows = []
    for group, subgroups in stage3["guidance"].items():
        if group not in GUIDANCE_GROUP_LABELS:  # examples
            continue
        for sub, g in subgroups.items():
            rows.append({
                "group": group,
                "group_label": GUIDANCE_GROUP_LABELS[group],
                "subgroup": sub,
                "subgroup_label": GUIDANCE_SUBGROUP_LABELS.get(sub, sub),
                "accounts": g["accounts"],
                "within_6m": g["achievable_at_6m_share"],
                "within_12m": g["achievable_at_12m_share"],
                "not_achievable": g["not_achievable_share"],
                "within_6m_without_bill_payments": (
                    g["achievable_at_6m_without_bill_payments_share"]
                ),
                "on_track": g["on_track_share"],
                "needs_lower_use": g["needs_lower_use_share"],
                "median_required_util": g["median_required_util"],
                "median_required_amount": g["median_required_amount"],
                "keep_rate_mean": g["keep_rate"]["mean"],
            })
    return rows


def _groups_fairness(block: dict) -> dict:
    """기본 시드 공정성 한 속성 (src.fairness 형식) → 집단별 비율과 판정."""
    return {
        "groups": [
            {"group": g, "label": GROUP_LABELS.get(g, g), "n": v["n"],
             "rate": v["approval_rate"], "default_rate": v["default_rate"]}
            for g, v in block["groups"].items()
        ],
        "di_ratio": block["di_ratio_min_over_max"],
        "tpr_diff": block["eo_tpr_diff"],
        "fpr_diff": block["eo_fpr_diff"],
        "di_pass": block["di_pass"],
        "eo_pass": block["eo_pass"],
    }


def _fairness_over_seeds(stage3: dict) -> list[dict]:
    seeds = stage3["fairness_over_seeds"]
    rows = []
    for outcome, by_attr in seeds["summary"].items():
        for attribute in ("gender", "age_band"):
            s = by_attr[attribute]
            base = stage3["fairness_noise_baseline"][outcome][attribute]
            runs = [r for r in seeds["runs"]
                    if r["outcome"] == outcome and r["attribute"] == attribute]
            worst = s["worst_fpr_group_counts"]
            rows.append({
                "outcome": outcome,
                "outcome_label": OUTCOME_LABELS.get(outcome, outcome),
                "attribute": attribute,
                "attribute_label": ATTRIBUTE_LABELS[attribute],
                "defaulters_per_group": {
                    GROUP_LABELS.get(g, g): n for g, n in base["defaulters_per_group"].items()
                },
                "default_seed_eo_gap": stage3["fairness"][outcome][attribute]["eo_gap"],
                "eo_gap_mean": s["eo_gap"]["mean"],
                "eo_gap_min": s["eo_gap"]["min"],
                "eo_gap_max": s["eo_gap"]["max"],
                "eo_fail_share": s["eo_fail_share"],
                "tpr_diff_mean": round(sum(r["tpr_diff"] for r in runs) / len(runs), 4),
                "fpr_diff_mean": round(sum(r["fpr_diff"] for r in runs) / len(runs), 4),
                "di_mean": s["di"]["mean"],
                "di_min": s["di"]["min"],
                "di_fail_share": s["di_fail_share"],
                "worst_fpr_group_counts": {GROUP_LABELS.get(g, g): n for g, n in worst.items()},
                "baseline_eo_gap_mean": base["eo_gap_mean"],
                "baseline_eo_gap_p95": base["eo_gap_p95"],
                "baseline_share_above_limit": base["share_above_limit"],
            })
    return rows


def summary() -> dict:
    """요약 파일 3개 → GET /lifecycle/summary 응답 본문 (source, note 제외).

    파일이 하나라도 없으면 FileNotFoundError."""
    stage1, stage2, stage3 = (reports.read_json(k) for k in STAGE_KEYS)
    lcfg = lifecycle_config()
    fair_cfg = load_config()["fairness"]
    versions = {k.removeprefix("lifecycle_"): s["model"]
                for k, s in zip(STAGE_KEYS, (stage1, stage2, stage3), strict=True)}
    trained = reports.trained_model_id()
    examples = [
        {k: e[k] for k in ("group", "kind", "action", "reasons_ko", "message_ko",
                           "reasons_en", "message_en")}
        for e in stage3["guidance"].get("examples", [])
    ]
    return {
        "model_version": stage1["model"],
        "stage_model_versions": versions,
        "model_match": None if trained is None else all(v == trained for v in versions.values()),
        "population": stage1["population"],
        "rows": stage1["rows"],
        "default_rate": stage1["default_rate"],
        "main_scenario": stage3["scenario"],
        "limits": stage1["limits"],
        "annual_rates": lcfg["economics"]["annual_rate"],
        "rate_cap": lcfg["break_even"]["rate_cap"],
        "scenarios": _scenarios(stage1),
        "break_even": _break_even(stage1),
        "bscore": _bscore(stage2),
        "action_rules": _action_rules(lcfg),
        "actions": _actions(stage2),
        "guidance": {
            "scenario": stage3["scenario"],
            "horizons_months": stage3["horizons_months"],
            "target_scores": stage3["target_scores"],
            "margin": stage3["margin"],
            "min_keep_rate": stage3["robustness"]["min_keep_rate"],
            "rows": _guidance(stage3),
            "fairness": {
                a: {"attribute_label": ATTRIBUTE_LABELS[a],
                    **_groups_fairness(stage3["guidance_fairness"][a])}
                for a in ("gender", "age_band", "thin_filer")
                if a in stage3["guidance_fairness"]
            },
            "examples": examples,
        },
        "fairness": {
            "seeds": len(stage3["fairness_over_seeds"]["seeds"]),
            "baseline_runs": lcfg["checks"]["noise_baseline_runs"],
            "di_ratio_bounds": fair_cfg["di_ratio_bounds"],
            "equalized_odds_max_diff": fair_cfg["equalized_odds_max_diff"],
            "rows": _fairness_over_seeds(stage3),
        },
    }


# 고객 한 명의 승인 후 관리 --------------------------------------------------------------

MONTH_COLUMNS = ("dpd", "utilization", "telecom_paid", "utility_paid", "spending_consistency")
GOAL_LABELS = {
    "increase": "한도 증액",
    "keep_increase": "증액된 한도 유지",
    "restore": "한도 회복",
}


class BscoreUnavailable(RuntimeError):
    """B-score 파일이 없거나 지금 배포 모델·설정과 맞지 않는다 (python -m src.lifecycle 재실행)."""


def presets() -> dict:
    """12개월 기록 예시 (configs/config.yaml api.lifecycle_presets) → GET /lifecycle/presets."""
    out = []
    for key, p in load_config()["api"]["lifecycle_presets"].items():
        cols = [p[c] for c in MONTH_COLUMNS]
        rows = zip(*cols, strict=True)
        months = [dict(zip(MONTH_COLUMNS, values, strict=True)) for values in rows]
        out.append({"key": key, "label": p["label"], "description": p["description"],
                    "months": months})
    return {"observation_months": lifecycle_config()["observation_months"], "presets": out}


def bscore_path() -> Path:
    """src.lifecycle.__main__.bscore_path 와 같은 파일 (A-score 모델마다 하나)."""
    settings = get_settings()
    return settings.model_dir / f"bscore_{settings.model_id}.joblib"


@lru_cache
def bscore_bundle() -> dict:
    """B-score (전체 적합 모델, 안정성 점검용 재학습 모델, 입력 순서, A-score 모델 이름)."""
    import joblib

    path = bscore_path()
    if not path.exists():
        raise BscoreUnavailable(f"{path.name} 이 없습니다. python -m src.lifecycle 로 만드세요")
    bundle = joblib.load(path)
    if bundle["ascore_model"] != get_settings().model_id:
        raise BscoreUnavailable(
            f"{path.name} 은 {bundle['ascore_model']} 기준입니다. python -m src.lifecycle 을 다시 "
            "실행하세요"
        )
    return bundle


def month_arrays(months: list[dict]) -> dict:
    """월별 기록 → src.lifecycle 이 쓰는 형태 (MONTH_COLUMNS → 1 x 개월 배열, 오래된 달부터)."""
    import numpy as np

    arr = {c: np.array([[float(m[c]) for m in months]]) for c in MONTH_COLUMNS}
    for c in ("dpd", "telecom_paid", "utility_paid"):
        arr[c] = arr[c].astype(int)
    return arr


def review(row, months: list[dict]) -> dict:
    """배포 모델의 점수 행 (score, pd) 과 12개월 기록 → 첫 한도, B-score, 조치, 이유, 개선 안내.

    한도 구간은 개선 안내와 같은 시나리오 (configs/lifecycle.yaml guidance.scenario) 를 쓴다.
    거절 고객은 재평가하지 않는다. B-score 를 쓸 수 없으면 BscoreUnavailable."""
    import numpy as np

    from src.lifecycle.accounts import assign_tiers, credit_limits
    from src.lifecycle.behavior import window_features
    from src.lifecycle.bscore import b_grades, bscore_inputs, manage_lines
    from src.lifecycle.guidance import AT_APPROVAL, _reason_text, goals, reasons
    from src.models.scoring import load_config as load_scoring

    cfg = lifecycle_config()
    rates = cfg["economics"]["annual_rate"]
    scenario = cfg["guidance"]["scenario"]
    tier = str(assign_tiers(np.array([int(row["score"])]), cfg["scenarios"][scenario])[0])
    line = float(credit_limits(np.array([tier]), cfg["limits"])[0])
    out = {
        "scenario": scenario,
        "tier": tier,
        "tier_label": TIER_LABELS[tier],
        "line": line,
        "annual_rate": rates.get(tier),
        "observation_months": cfg["observation_months"],
        "reviewed": False,
    }
    if tier == "declined":
        return out

    bundle = bscore_bundle()
    model = bundle["model"]
    arr = month_arrays(months)
    behavior = window_features(arr)
    a_pd = np.array([float(row["pd"])])
    X = bscore_inputs(behavior, a_pd, cfg)
    if list(X.columns) != list(bundle["features"]):
        raise BscoreUnavailable(
            "configs/lifecycle.yaml 의 B-score 입력이 저장된 모델과 다릅니다. "
            "python -m src.lifecycle 을 다시 실행하세요"
        )
    scoring_cfg = load_scoring()
    b_pd = model.predict_proba(X)[:, 1]
    b_score, grade = b_grades(b_pd, scoring_cfg)
    tiers = np.array([tier], dtype=object)
    lines = np.array([line])
    util_last3 = behavior["util_last3"].to_numpy()
    managed = manage_lines(lines, util_last3, grade, tiers, cfg).iloc[0]
    action = str(managed["action"])

    # 이유: 평균 고객보다 부도 확률을 높인 (점수를 낮춘) 행동 기록 (전체 분석의 안내와 같은 함수)
    goal = str(goals(tiers, np.array([action], dtype=object), cfg)[0])
    why = reasons(model, X, cfg["bscore"]["features"], cfg["guidance"]["max_reasons"])[0]
    reason_rows = [
        {"feature": f, "label": BSCORE_INPUT_LABELS.get(f, f),
         **dict(zip(("text_ko", "text_en"), _reason_text(f, float(X.iloc[0][f])), strict=True))}
        for f in why
    ]
    # 행동 기록은 평균보다 좋은데 목표에 못 미침: 승인 당시 평가 때문
    if not reason_rows and goal != "none":
        reason_rows = [{"feature": "ascore_logodds", "label": BSCORE_INPUT_LABELS["ascore_logodds"],
                        "text_ko": AT_APPROVAL[0], "text_en": AT_APPROVAL[1]}]

    guidance = None
    if goal != "none":
        guidance = path_guidance(model, bundle["refits"], arr, a_pd, goal, line, cfg, scoring_cfg)
    new_tier = str(managed["tier"])
    return out | {
        "reviewed": True,
        "behavior": {k: round(float(v), 4) for k, v in behavior.iloc[0].items()
                     if k in cfg["bscore"]["features"]},
        "behavior_labels": {k: BSCORE_INPUT_LABELS.get(k, k) for k in cfg["bscore"]["features"]},
        "b_score": int(b_score[0]),
        "b_grade": str(grade[0]),
        "b_default_probability": round(float(b_pd[0]), 6),
        "action": action,
        "action_label": ACTION_LABELS[action],
        "new_tier": new_tier,
        "new_tier_label": TIER_LABELS[new_tier],
        "new_line": round(float(managed["limit"]), 1),
        "new_annual_rate": rates.get(new_tier),
        "balance": round(float(util_last3[0] * line), 1),
        "reasons": reason_rows,
        "guidance": guidance,
        "bscore_model": bscore_path().name,
    }


def path_guidance(model, refits: list, months: dict, a_pd, goal: str, line: float, cfg: dict,
                  scoring_cfg: dict) -> dict:
    """고객 한 명의 개선 안내. src.lifecycle.guidance.build_guidance 와 같은 함수로 같은 경로를
    찾되, 유지율은 고른 경로 하나만 계산한다 (build_guidance 는 전체 분석의 비교용으로 모든
    사용률 칸과 여유 없는 경로까지 재학습 모델 20개로 다시 매겨 고객 한 명에 약 3.5초가 걸린다).
    같은 결과인지는 tests/test_api_lifecycle_review.py 가 확인한다.

    months: MONTH_COLUMNS → (1 x 관찰 개월) 배열, line: 승인 때 한도 (만 원)."""
    import numpy as np

    from src.lifecycle.behavior import ALT_FEATURES, window_features
    from src.lifecycle.bscore import bscore_inputs
    from src.lifecycle.guidance import extend, message, required_util, target_scores, what_if_scores
    from src.models.scoring import pd_to_score

    g = cfg["guidance"]
    grid = sorted(g["utilization_grid"])
    horizons = list(g["horizons"])
    target = target_scores(cfg, scoring_cfg)["restore" if goal == "restore" else "increase"]
    required, chosen = np.nan, None
    for h in horizons:                      # 첫 기간부터, 목표 + 여유에 닿는 가장 높은 사용률
        proj = what_if_scores(model, months, a_pd, grid, cfg, scoring_cfg, h)
        req = required_util(proj, np.array([target + g["margin"]]), grid)[0]
        if not np.isnan(req):
            required, chosen = float(req), h
            break
    keep = None
    if chosen is not None:                  # 재학습 모델이 이 경로를 목표 이상으로 매기는 비율
        X = bscore_inputs(window_features(extend(months, chosen, required,
                                                 cfg["observation_months"])), a_pd, cfg)
        scores = [pd_to_score(m.predict_proba(X)[:, 1], scoring_cfg)[0] for m in refits]
        keep = float(np.mean(np.asarray(scores) >= target))
    current = float(np.asarray(months["utilization"], float)[0, -3:].mean())
    bills = all(f in cfg["bscore"]["features"] for f in ALT_FEATURES)
    ko, en = message(goal, chosen, horizons, required, current, line, bills)
    return {
        "goal": goal,
        "goal_label": GOAL_LABELS[goal],
        "target_score": int(target),
        "path_score": int(target + g["margin"]),
        "achievable": chosen is not None,
        "horizon_months": chosen,
        "required_amount": None if chosen is None else round(required * line),
        "current_amount": round(current * line),
        "keep_rate": keep,
        "message_ko": ko,
        "message_en": en,
    }
