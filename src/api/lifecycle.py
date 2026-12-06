"""승인 후 관리 (B-score) 요약 서빙: GET /lifecycle/summary.

src.lifecycle (python -m src.lifecycle) 이 미리 계산한 요약 파일 3개를 읽어 응답 형태로
바꾸기만 한다.
  reports/lifecycle/stage1_summary.json  한도 구간, 시나리오별 승인율, 손익분기 금리
  reports/lifecycle/stage2_summary.json  B-score AUC, 12개월 차 조치와 이후 부도율
  reports/lifecycle/stage3_summary.json  개선 안내 도달률, 공정성 (시드 20개, 무작위 기준선)
lifecycle 코드를 실행하거나 import 하지 않고 MLflow 도 쓰지 않는다. 금액 가정 (금리, 법정 최고금리,
무작위 기준선 횟수) 은 configs/lifecycle.yaml 에서 읽는다.
교육용이며 실제 금융 의사결정에 쓰지 않는다.
"""

from __future__ import annotations

from src.api import reports
from src.config import PROJECT_ROOT, load_config

STAGE_KEYS = ("lifecycle_stage1", "lifecycle_stage2", "lifecycle_stage3")

SCENARIO_LABELS = {"spec": "기본 (명세 규칙 유지)", "extended": "확장 (비교용)"}
TIER_LABELS = {"standard": "일반 한도", "small": "소액 한도", "declined": "거절"}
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
