"""API Request/Response Pydantic 스키마.

고객 입력 JSON 의 키는 모델 학습 데이터의 컬럼명이다 (예: NumberOfTimes90DaysLate).
설명과 허용 범위는 configs/actionability.yaml, 최소 연령은 configs/data.yaml 에서 읽는다.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field
from pydantic.fields import FieldInfo

from src.config import PROJECT_ROOT

with open(PROJECT_ROOT / "configs" / "actionability.yaml", encoding="utf-8") as _f:
    _FEATURES = yaml.safe_load(_f)["features"]
with open(PROJECT_ROOT / "configs" / "data.yaml", encoding="utf-8") as _f:
    _MIN_AGE = yaml.safe_load(_f)["min_age"]

_PAST_DUE_MAX = 98  # 원본 데이터의 특수코드 96/98 도 입력 가능 (정제 규칙이 결측 + 플래그로 바꿈)


def _field(
    column: str,
    *,
    required: bool = False,
    ge: float | None = 0,
    le: float | None = None,
    use_bounds: bool = True,
) -> FieldInfo:
    """컬럼명 alias, 한국어 설명, 허용 범위(actionability.yaml bounds)를 가진 필드."""
    meta = _FEATURES[column]
    bounds = meta.get("bounds") if use_bounds else None
    if bounds:
        ge = bounds[0] if bounds[0] is not None else ge
        le = bounds[1] if bounds[1] is not None else le
    return Field(
        ... if required else None, alias=column, description=meta["label_ko"], ge=ge, le=le
    )


_APPROVE_EXAMPLE = {
    "customer_id": "C001234",
    "RevolvingUtilizationOfUnsecuredLines": 0.12,
    "age": 45,
    "NumberOfTime30-59DaysPastDueNotWorse": 0,
    "DebtRatio": 0.25,
    "MonthlyIncome": 6500,
    "NumberOfOpenCreditLinesAndLoans": 7,
    "NumberOfTimes90DaysLate": 0,
    "NumberRealEstateLoansOrLines": 1,
    "NumberOfTime60-89DaysPastDueNotWorse": 0,
    "NumberOfDependents": 1,
    "telecom_payment_rate": 0.92,
    "utility_payment_rate": 0.92,
    "telecom_tenure_months": 60,
    "insurance_paid_months": 22,
    "spending_consistency": 78.0,
    "regular_payment_count": 16,
    "app_login_frequency": 25,
}
_REJECT_EXAMPLE = {
    "customer_id": "C005678",
    "RevolvingUtilizationOfUnsecuredLines": 0.95,
    "age": 27,
    "NumberOfTime30-59DaysPastDueNotWorse": 2,
    "DebtRatio": 0.6,
    "MonthlyIncome": 2400,
    "NumberOfOpenCreditLinesAndLoans": 2,
    "NumberOfTimes90DaysLate": 0,
    "NumberRealEstateLoansOrLines": 0,
    "NumberOfTime60-89DaysPastDueNotWorse": 0,
    "NumberOfDependents": 0,
    "telecom_payment_rate": 0.75,
    "utility_payment_rate": 0.75,
    "telecom_tenure_months": 36,
    "insurance_paid_months": 17,
    "spending_consistency": 55.0,  # v2.0 model: 68.0 scored 493 (approved) after age-band reweighting
    "regular_payment_count": 14,
    "app_login_frequency": 22,
}


# 승인선 바로 위 (v2.0 모델 493점): 승인 후 관리에서 소액 한도로 시작하는 고객
_SMALL_LINE_EXAMPLE = {**_REJECT_EXAMPLE, "customer_id": "C003456", "spending_consistency": 68.0}


class CreditApplication(BaseModel):
    """고객 정보. 값이 없으면 null (학습 데이터 중앙값으로 대체)."""

    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={"examples": [_APPROVE_EXAMPLE, _REJECT_EXAMPLE, _SMALL_LINE_EXAMPLE]},
    )

    customer_id: str | None = Field(None, examples=["C001234"])
    revolving_utilization: float | None = _field(
        "RevolvingUtilizationOfUnsecuredLines", use_bounds=False
    )
    age: int = _field("age", required=True, ge=_MIN_AGE, le=120)
    past_due_30_59: int | None = _field("NumberOfTime30-59DaysPastDueNotWorse", le=_PAST_DUE_MAX)
    debt_ratio: float | None = _field("DebtRatio")
    monthly_income: float | None = _field("MonthlyIncome")
    open_credit_lines: int | None = _field("NumberOfOpenCreditLinesAndLoans")
    times_90_days_late: int | None = _field("NumberOfTimes90DaysLate", le=_PAST_DUE_MAX)
    real_estate_loans: int | None = _field("NumberRealEstateLoansOrLines")
    past_due_60_89: int | None = _field("NumberOfTime60-89DaysPastDueNotWorse", le=_PAST_DUE_MAX)
    dependents: int | None = _field("NumberOfDependents")
    telecom_payment_rate: float | None = _field("telecom_payment_rate")
    utility_payment_rate: float | None = _field("utility_payment_rate")
    telecom_tenure_months: int | None = _field("telecom_tenure_months")
    insurance_paid_months: int | None = _field("insurance_paid_months")
    spending_consistency: float | None = _field("spending_consistency")
    regular_payment_count: int | None = _field("regular_payment_count")
    app_login_frequency: int | None = _field("app_login_frequency")

    def model_inputs(self) -> dict:
        """모델 컬럼명 → 값 (customer_id 제외)."""
        return self.model_dump(by_alias=True, exclude={"customer_id"})


ApprovalStatus = Literal["APPROVED", "REJECTED"]


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: str = Field(..., examples=["healthy"])
    model_version: str = Field(..., examples=["xgboost_v1.0"])
    model_available: bool = Field(..., description="model_version 에 해당하는 모델 파일 존재 여부")
    trained_model_version: str | None = Field(
        None,
        examples=["xgboost_v1.0"],
        description="최근 학습 결과(reports/final_summary.json)의 배포 모델",
    )
    model_version_match: bool | None = Field(
        None,
        description="model_version 과 trained_model_version 이 같은지 (학습 결과가 없으면 null)",
    )
    timestamp: datetime


class PredictResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    customer_id: str | None = None
    credit_score: int = Field(..., ge=0, le=1000, examples=[687])
    approval_status: ApprovalStatus
    default_probability: float = Field(..., ge=0, le=1, examples=[0.12])
    risk_grade: str = Field(..., examples=["B"])
    is_thin_filer: bool = Field(
        ..., description="씬파일러 (대리 기준: 대출·신용한도 2개 이하, 부동산 담보대출 없음)"
    )
    model_version: str
    timestamp: datetime


class RejectionReason(BaseModel):
    rank: int
    feature: str
    feature_name_kr: str
    current_value: float | None
    reference_value: float | None = Field(None, description="학습 데이터 중앙값")
    shap_contribution: float = Field(
        ..., description="승인 방향 기준 기여도 (log-odds, 음수 = 거절 쪽)"
    )
    explanation: str
    actionability: str = Field(
        ..., description="변수별 조치 가능성 분류 (configs/actionability.yaml)"
    )
    actionability_label: str


class ExplainResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    customer_id: str | None = None
    approval_status: ApprovalStatus
    credit_score: int
    risk_grade: str
    default_probability: float
    rejection_reasons: list[RejectionReason]
    total_rejection_factors: int = Field(..., description="부도 위험을 높인 변수 수 (SHAP > 0)")
    base_value: float = Field(..., description="SHAP 기준값 (부도 log-odds)")
    shap_values: dict[str, float] = Field(
        ...,
        description="변수별 SHAP (부도 log-odds, 양수 = 위험 증가). base_value + 합 = logit(PD)",
    )
    feature_values: dict[str, float | None] = Field(..., description="정제 후 모델 입력값")
    feature_names_kr: dict[str, str]
    model_version: str
    timestamp: datetime


class GroupMetrics(BaseModel):
    n: int
    default_rate: float
    approval_rate: float
    approval_ci95: list[float] | None = None
    tpr: float = Field(..., description="실제 상환자 중 승인 비율")
    fpr: float = Field(..., description="실제 부도자 중 승인 비율")


class FairnessSummary(BaseModel):
    attribute: str
    di_ratio: float = Field(..., description="집단 승인율 최소 / 최대")
    equalized_odds_tpr_diff: float
    equalized_odds_fpr_diff: float
    di_pass: bool
    eo_pass: bool
    groups: dict[str, GroupMetrics]
    warnings: list[str]


class FairnessThresholds(BaseModel):
    di_ratio_bounds: list[float]
    equalized_odds_max_diff: float


class FairnessResponse(BaseModel):
    attribute: str
    di_ratio: float
    equalized_odds_tpr_diff: float
    equalized_odds_fpr_diff: float
    di_pass: bool
    eo_pass: bool
    groups: dict[str, GroupMetrics]
    warnings: list[str]
    attributes: dict[str, FairnessSummary] = Field(
        ..., description="모든 보호 속성 (gender, age_band)"
    )
    thresholds: FairnessThresholds
    source: str
    is_dummy: bool
    note: str


class MitigationResponse(BaseModel):
    method: str
    before: dict[str, FairnessSummary]
    after: dict[str, FairnessSummary]
    before_is_dummy: bool
    after_is_dummy: bool
    source: str
    note: str


class ConfusionMatrix(BaseModel):
    tn: int
    fp: int
    fn: int
    tp: int
    positive_label: str = "부도 (거절)"
    is_dummy: bool = False
    note: str


class OperatingPoint(BaseModel):
    """실제 승인 규칙(점수 기준)에서의 곡선 위 위치. 양성 = 부도 = 거절."""

    cutoff_score: int = Field(..., description="승인 기준 점수 (이 점수 미만이면 거절)")
    rejected: int
    fpr: float = Field(..., description="상환자 중 거절 비율")
    tpr: float = Field(..., description="부도자 중 거절 비율 (= recall)")
    recall: float
    precision: float = Field(..., description="거절자 중 실제 부도 비율")


class RocCurve(BaseModel):
    fpr: list[float]
    tpr: list[float]
    score: list[int | None] | None = Field(
        None, description="점마다 거절로 보는 최고 점수 (이 점수 이하 거절). 첫 점 (0, 0) 은 없음"
    )
    auc: float | None = Field(None, description="test 세트 전체 점수로 계산한 AUC")
    operating_point: OperatingPoint | None = None
    source: str | None = None
    is_dummy: bool
    note: str


class PrCurve(BaseModel):
    recall: list[float]
    precision: list[float]
    score: list[int] | None = Field(None, description="점마다 거절로 보는 최고 점수")
    baseline: float = Field(..., description="부도율 (무작위 모델의 정밀도)")
    average_precision: float | None = Field(None, description="Average Precision (PR 곡선 면적)")
    operating_point: OperatingPoint | None = None
    source: str | None = None
    is_dummy: bool
    note: str


class GradeRow(BaseModel):
    grade: str
    rows: int
    share: float
    mean_pd: float
    default_rate: float
    min_score: int
    max_score: int


class MetricsResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    auc: float
    ks: float
    precision: float
    recall: float
    f1: float
    auc_ci95: list[float]
    ks_ci95: list[float]
    f1_ci95: list[float]
    psi: float
    brier: float
    thin_auc: float
    thin_auc_gmsc_only: float
    thin_auc_lift: float
    approval_rate: float
    default_rate: float
    rows: int
    evaluated_on: str
    model_version: str
    confusion_matrix: ConfusionMatrix
    roc_curve: RocCurve
    pr_curve: PrCurve
    grade_table: list[GradeRow]
    source: str
    is_dummy: bool


class TukeyRow(BaseModel):
    comparison: str
    mean_diff: float
    p_adj: float
    ci_lower: float
    ci_upper: float
    significant: bool


class AnovaResult(BaseModel):
    test_name: str
    group_column: str
    groups: list[str]
    group_means: dict[str, float]
    group_sizes: dict[str, int]
    f_statistic: float
    p_value: float
    effect_size_eta_squared: float
    effect_size: str
    effect_size_ko: str
    alpha: float
    is_significant: bool
    post_hoc_tukey: list[TukeyRow] | None
    data_filter: dict[str, str]


class TwoWayEffect(BaseModel):
    effect: str
    term: str
    sum_sq: float
    df: int
    f_statistic: float
    p_value: float
    partial_eta_squared: float
    effect_size: str
    effect_size_ko: str
    is_significant: bool


class CellMean(BaseModel):
    row: str
    column: str
    mean: float
    sd: float
    n: int


class PairedCheck(BaseModel):
    description: str
    n_pairs: int
    mean_contrast: float
    sd_contrast: float
    t_statistic: float
    p_value: float
    positive_pairs: int
    is_significant: bool


class TwoWayAnovaResult(BaseModel):
    test_name: str
    factors: list[str]
    levels: dict[str, list[str]]
    effects: list[TwoWayEffect]
    residual_df: int
    cell_means: list[CellMean]
    simple_effects: dict[str, float] = Field(description="행 수준별 피처 구성 효과 (통합 - 전통)")
    alpha: float
    paired_check: PairedCheck = Field(description="폴드별 짝지은 교호작용 대비 t-검정")
    data_filter: dict[str, str | list[str]]


class AnovaResponse(BaseModel):
    test_1: AnovaResult
    test_2: AnovaResult
    test_3: TwoWayAnovaResult = Field(description="보너스: 세그먼트 × 피처 구성 Two-way ANOVA")
    source: str
    is_dummy: bool
    note: str


class GlobalShapFeature(BaseModel):
    rank: int
    feature: str
    feature_name_kr: str
    mean_abs_shap: float
    actionability: str


class GlobalShapResponse(BaseModel):
    features: list[GlobalShapFeature]
    source: str
    is_dummy: bool
    note: str


class FeatureInfo(BaseModel):
    feature: str
    label_ko: str
    group: Literal["credit", "alternative"]
    default: float | None = Field(None, description="학습 데이터 중앙값 (입력 폼 기본값)")
    min: float | None = None
    max: float | None = None
    integer: bool
    actionability: str


class FeaturesResponse(BaseModel):
    features: list[FeatureInfo]


class RecourseChange(BaseModel):
    feature: str
    feature_name_kr: str
    current_value: float = Field(..., description="정제 후 모델 입력값")
    proposed_value: float
    current_text: str = Field(..., description="표시용 현재값 (예: 72%)")
    proposed_text: str
    steps: int = Field(..., description="configs/actionability.yaml 의 step 단위로 몇 단계")
    months: float = Field(..., description="이 변수를 바꾸는 데 걸리는 기간 (단계 x 단계당 개월)")
    difficulty: float
    actionability: str
    shap_now: float | None = Field(
        None, description="지금 이 변수의 SHAP (부도 log-odds, 양수 = 위험을 높이는 중)"
    )
    score_if_only_this: int = Field(..., description="이 변수 하나만 바꿨을 때 점수")
    score_without_this: int = Field(..., description="경로에서 이 변수만 뺐을 때 점수")
    why: str = Field(..., description="이 항목을 바꾸는 이유 (위 숫자를 쉬운 말로)")


class RecoursePath(BaseModel):
    changes: list[RecourseChange]
    months: float = Field(..., description="경로 기간 = 가장 오래 걸리는 변수의 기간 (동시 진행)")
    score_after: int = Field(..., description="경로를 따랐을 때 배포 모델 점수")
    cost: float = Field(..., description="난이도 x 기간 / 선택 기간의 합 (낮을수록 쉬움)")
    linked_debt_ratio: float | None = Field(
        None,
        description="소득이 바뀌면 모델이 보는 부채비율 (부채 상환액은 그대로라는 가정)",
    )
    summary: str = Field(..., description="경로를 이렇게 정한 이유 (쉬운 말, 한두 문장)")
    approval_probability: float | None = Field(
        None,
        description="경로를 따랐을 때 승인이 유지될 확률: 배포 모델 설정을 다시 학습한 모델들 중 "
        "이 점수의 경로를 승인하는 비율 (python -m src.models.path_robustness). 표가 없으면 None",
    )
    approval_models: int | None = Field(None, description="확률 계산에 쓴 재학습 모델 수")


class RecourseResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    customer_id: str | None = None
    approval_status: ApprovalStatus
    credit_score: int = Field(..., description="현재 점수")
    status: Literal["approved", "found", "not_feasible", "not_found"] = Field(
        ...,
        description="approved: 이미 승인 / found: 경로 있음 / not_feasible: 기간 안에 변수 "
        "max_changed_features 개 이하로는 목표에 닿을 수 없음 / not_found: 닿을 수 있지만 "
        "DiCE 가 찾지 못함",
    )
    horizon_months: int
    target_score: int = Field(..., description="경로 목표 점수 (configs/scoring.yaml)")
    approval_cutoff: int
    max_changed_features: int
    path: RecoursePath | None = None
    blockers: list[str] = Field(
        default_factory=list,
        description="경로가 없을 때: 경로로 바꿀 수 없는 변수 중 지금 위험을 가장 많이 높이는 것",
    )
    elapsed_seconds: float
    note: str
    model_version: str
    timestamp: datetime


class RecourseHorizon(BaseModel):
    horizon_months: int
    rejected: int
    dice_coverage: float = Field(..., description="거절자 중 경로를 찾은 비율")
    dice_coverage_thin: float | None = None
    dice_coverage_not_thin: float | None = None
    corner_bound: float = Field(..., description="경로가 존재할 수 있는 비율의 상한")
    median_months: float | None = Field(None, description="찾은 경로의 기간 중앙값")
    vars_needed: dict[str, int] = Field(..., description="바꾼 변수 수별 경로 수")
    top_paths: list[dict] = Field(..., description="가장 많은 경로 (변수 이름, 건수)")
    meets_target: bool


class RecourseSummaryResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    horizons: list[RecourseHorizon]
    default_horizon: int
    target_score: int
    coverage_target: float
    max_changed_features: int
    approval: dict | None = Field(
        None,
        description="재학습 모델 기준 승인 유지율 (전체, 경로 점수 구간별). 표가 없으면 None",
    )
    model_match: bool | None = Field(
        None,
        description="거절자 수가 배포 모델의 test 세트 거절자 수와 맞는지 "
        "(아니면 경로를 다시 계산해야 함). final_summary.json 이 없으면 None",
    )
    source: str
    is_dummy: bool
    note: str


# ---------------------------------------------------------------------------
# 승인 후 관리 (B-score): GET /lifecycle/summary (reports/lifecycle/stage*_summary.json)
# ---------------------------------------------------------------------------
class LifecycleTier(BaseModel):
    tier: Literal["standard", "small", "declined"]
    label: str
    rows: int
    share: float = Field(..., description="test 세트 신청자 중 비율")
    thin_rows: int = Field(..., description="그중 씬파일러 수")
    default_rate: float = Field(..., description="실제 부도율 (GMSC 라벨)")


class LifecycleScenario(BaseModel):
    scenario: str = Field(..., description="spec: 명세 규칙 유지 (475점 승인) / extended: 비교용")
    label: str
    standard_min_score: int = Field(..., description="일반 한도 최저 A-score")
    small_min_score: int = Field(..., description="소액 한도 최저 A-score (이 점수 미만은 거절)")
    tiers: list[LifecycleTier]
    approval_rate: float
    approval_rate_thin: float
    approval_rate_not_thin: float


class BreakEvenAssumption(BaseModel):
    lgd: float = Field(..., description="부도 시 손실률")
    utilization: float = Field(..., description="한도 사용률")
    rate: float = Field(..., description="손익분기 연 금리")


class BreakEvenBand(BaseModel):
    band: str
    label: str
    score_min: int
    score_max: int
    accounts: int
    default_rate: float = Field(..., description="구간의 실제 부도율 (GMSC 라벨)")
    rate_min: float = Field(..., description="가정별 손익분기 금리 중 최소")
    rate_max: float = Field(..., description="가정별 손익분기 금리 중 최대")
    assumptions: int
    assumptions_within_cap: int = Field(..., description="법정 최고금리 이내인 가정 수")
    grid: list[BreakEvenAssumption]


class SmallTierAuc(BaseModel):
    scenario: str
    label: str
    score_min: int
    score_max: int
    accounts: int
    defaults: int
    ascore_auc: float = Field(..., description="승인 당시 점수 (A-score) 로 이 구간을 구분하는 AUC")
    bscore_auc: float = Field(..., description="12개월 이용 기록을 더한 B-score AUC")


class BscoreInput(BaseModel):
    feature: str
    label: str
    coefficient: float = Field(
        ..., description="표준화 계수 (클수록 위험을 많이 올림, 모두 0 이상)"
    )


class LifecycleBscore(BaseModel):
    population_scenario: str = Field(
        ..., description="B-score 학습 대상 (승인자가 더 많은 시나리오)"
    )
    accounts: int
    defaults: int
    approved_ascore_auc: float
    approved_behavior_only_auc: float
    approved_bscore_auc: float
    small_tier: list[SmallTierAuc]
    inputs: list[BscoreInput]
    observation_months: int = Field(..., description="B-score 가 보는 승인 후 기간 (개월)")


class LifecycleAction(BaseModel):
    action: Literal["increase", "keep", "decrease", "suspend"]
    label: str
    accounts: int = Field(..., description="12개월 차에 이 조치를 받은 승인 계좌 수")
    default_rate: float | None = Field(None, description="그 계좌의 이후 부도율")
    small_accounts: int = Field(..., description="그중 소액 한도 계좌")
    small_default_rate: float | None = None
    small_thin_accounts: int = Field(..., description="그중 소액 한도 씬파일러")
    small_thin_default_rate: float | None = None


class LifecycleActionRule(BaseModel):
    grade: str = Field(..., description="12개월 차 B-score 등급")
    min_score: int = Field(..., description="등급 최저 점수 (configs/scoring.yaml)")
    action: Literal["increase", "keep", "decrease", "suspend"]
    label: str
    multiplier: float | None = Field(
        None, description="새 한도 = 기존 한도 x multiplier (증액은 소액 한도만 step_up 한도로)"
    )


class GuidanceRow(BaseModel):
    group: str
    group_label: str
    subgroup: str
    subgroup_label: str
    accounts: int
    within_6m: float = Field(..., description="6개월 안에 도달하는 경로를 받은 비율")
    within_12m: float = Field(..., description="6개월은 어렵고 12개월 안에 도달하는 비율")
    not_achievable: float = Field(..., description="12개월 안에 도달하기 어려운 비율")
    within_6m_without_bill_payments: float = Field(
        ..., description="통신비·공과금 정시 납부 없이도 6개월 안에 도달하는 비율 (보수적 기준)"
    )
    on_track: float = Field(..., description="지금 사용 수준을 유지하면 되는 비율")
    needs_lower_use: float = Field(..., description="사용 잔액을 줄여야 하는 비율")
    median_required_util: float = Field(..., description="필요 사용률 중앙값 (승인 당시 한도 대비)")
    median_required_amount: float = Field(..., description="필요 사용 잔액 중앙값 (만 원)")
    keep_rate_mean: float = Field(
        ..., description="재학습 B-score 에서도 목표 이상이 유지되는 평균 비율"
    )


class FairnessGroupRate(BaseModel):
    group: str
    label: str
    n: int
    rate: float = Field(..., description="유리한 결과 (예: 6개월 내 도달) 를 받은 비율")
    default_rate: float


class GuidanceFairness(BaseModel):
    attribute_label: str
    groups: list[FairnessGroupRate]
    di_ratio: float
    tpr_diff: float
    fpr_diff: float
    di_pass: bool
    eo_pass: bool


class GuidanceExample(BaseModel):
    group: str
    kind: str = Field(..., description="6m / 12m / not_achievable")
    action: str
    reasons_ko: str
    message_ko: str
    reasons_en: str
    message_en: str


class LifecycleGuidance(BaseModel):
    scenario: str
    horizons_months: list[int]
    target_scores: dict[str, int] = Field(
        ..., description="increase: 증액 기준 점수, restore: 회복 기준 점수"
    )
    margin: int = Field(..., description="목표 점수에 더한 여유 점수")
    min_keep_rate: float
    rows: list[GuidanceRow]
    fairness: dict[str, GuidanceFairness] = Field(
        ..., description="기본 시드에서 6개월 내 도달 비율의 집단별 비교 (소액 한도 고객)"
    )
    examples: list[GuidanceExample]


class SeedFairnessRow(BaseModel):
    outcome: str
    outcome_label: str
    attribute: str
    attribute_label: str
    defaulters_per_group: dict[str, int]
    default_seed_eo_gap: float = Field(..., description="기본 시드 하나의 EO 차이")
    eo_gap_mean: float
    eo_gap_min: float
    eo_gap_max: float
    eo_fail_share: float = Field(..., description="시드 중 EO 기준을 넘은 비율")
    tpr_diff_mean: float
    fpr_diff_mean: float
    di_mean: float
    di_min: float
    di_fail_share: float
    worst_fpr_group_counts: dict[str, int] = Field(..., description="가장 불리했던 집단별 시드 수")
    baseline_eo_gap_mean: float = Field(..., description="집단 표시를 무작위로 섞었을 때 EO 평균")
    baseline_eo_gap_p95: float
    baseline_share_above_limit: float = Field(..., description="무작위 기준선에서 기준을 넘은 비율")


class LifecycleFairness(BaseModel):
    seeds: int
    baseline_runs: int
    di_ratio_bounds: list[float]
    equalized_odds_max_diff: float
    rows: list[SeedFairnessRow]


class LifecycleSummaryResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_version: str = Field(
        ..., examples=["xgboost_v2.0"], description="요약을 계산한 A-score 모델"
    )
    stage_model_versions: dict[str, str]
    model_match: bool | None = Field(
        None,
        description="세 요약 파일의 모델이 최근 학습 결과 (final_summary.json) 와 같은지 "
        "(아니면 python -m src.lifecycle 을 다시 실행). final_summary.json 이 없으면 None",
    )
    population: str
    rows: int
    default_rate: float
    main_scenario: str = Field(..., description="본문 기준 시나리오 (개선 안내, 공정성)")
    limits: dict[str, float] = Field(..., description="한도 (만 원): standard, small, step_up")
    annual_rates: dict[str, float] = Field(..., description="연 금리 가정 (configs/lifecycle.yaml)")
    rate_cap: float = Field(..., description="법정 최고금리 (configs/lifecycle.yaml)")
    scenarios: list[LifecycleScenario]
    break_even: list[BreakEvenBand]
    bscore: LifecycleBscore
    action_rules: list[LifecycleActionRule] = Field(..., description="등급별 조치 규칙")
    actions: dict[str, list[LifecycleAction]] = Field(..., description="시나리오별 12개월 차 조치")
    guidance: LifecycleGuidance
    fairness: LifecycleFairness
    source: str
    is_dummy: bool
    note: str


# 고객 한 명의 승인 후 관리 (POST /lifecycle/review, GET /lifecycle/presets) ----------------


class MonthRecord(BaseModel):
    """승인 후 한 달의 이용 기록. 한도 사용률은 승인 때 받은 한도 대비 비율."""

    dpd: int = Field(
        ..., ge=0, le=3,
        description="연체 단계: 0 제때 냄, 1 1~29일, 2 30~59일, 3 60~89일 "
        "(90일 이상은 부도라 관찰 기간에 넣지 않는다)",
    )
    utilization: float = Field(..., ge=0, le=1, description="월말 한도 사용률 (0~1)")
    telecom_paid: bool = Field(..., description="통신비를 제때 냈는지")
    utility_paid: bool = Field(..., description="공과금을 제때 냈는지")
    spending_consistency: float = Field(..., ge=0, le=100, description="소비 일관성 (0~100)")


class MonthPreset(BaseModel):
    key: str
    label: str
    description: str
    months: list[MonthRecord]


class LifecyclePresetsResponse(BaseModel):
    observation_months: int = Field(..., description="재평가가 보는 개월 수")
    presets: list[MonthPreset]


class LifecycleReviewRequest(BaseModel):
    application: CreditApplication = Field(
        ..., description="심사할 고객 (POST /predict 와 같은 입력)"
    )
    months: list[MonthRecord] = Field(
        ..., description="승인 후 1개월부터 순서대로 관찰 기간 개월 수만큼 (configs/lifecycle.yaml)"
    )


class ReviewReason(BaseModel):
    feature: str = Field(..., description="B-score 입력 변수 (승인 당시 평가면 ascore_logodds)")
    label: str
    text_ko: str
    text_en: str


class ReviewGuidance(BaseModel):
    goal: Literal["increase", "keep_increase", "restore"]
    goal_label: str
    target_score: int = Field(..., description="목표 등급의 최저 점수")
    path_score: int = Field(..., description="경로가 노리는 점수 (목표 + 여유)")
    achievable: bool = Field(..., description="안내 기간 안에 경로가 있는지")
    horizon_months: int | None = Field(None, description="경로 기간 (개월). 경로가 없으면 None")
    required_amount: float | None = Field(None, description="유지할 사용 잔액 상한 (만 원)")
    current_amount: float = Field(..., description="최근 3개월 평균 사용 잔액 (만 원)")
    keep_rate: float | None = Field(
        None, description="B-score 를 다시 학습해도 경로가 목표를 넘는 비율 (재학습 모델 기준)"
    )
    message_ko: str
    message_en: str


class LifecycleReviewResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    customer_id: str | None = None
    credit_score: int = Field(..., description="신청 시점 점수 (A-score)")
    approval_status: ApprovalStatus
    default_probability: float
    risk_grade: str
    is_thin_filer: bool
    scenario: str = Field(..., description="한도 구간 시나리오 (configs/lifecycle.yaml guidance)")
    tier: Literal["standard", "small", "declined"]
    tier_label: str
    line: float = Field(..., description="승인 때 한도 (만 원). 거절이면 0")
    annual_rate: float | None = Field(None, description="연 금리 가정. 거절이면 None")
    reviewed: bool = Field(..., description="12개월 재평가를 했는지 (거절 고객은 하지 않음)")
    observation_months: int
    behavior: dict[str, float] = Field(
        default_factory=dict, description="12개월 기록에서 만든 B-score 입력 (변수명 → 값)"
    )
    behavior_labels: dict[str, str] = Field(default_factory=dict)
    b_score: int | None = Field(None, description="12개월 차 재평가 점수 (B-score)")
    b_grade: str | None = None
    b_default_probability: float | None = None
    action: Literal["increase", "keep", "decrease", "suspend"] | None = None
    action_label: str | None = None
    new_tier: str | None = None
    new_tier_label: str | None = None
    new_line: float | None = Field(None, description="재평가 후 한도 (만 원)")
    new_annual_rate: float | None = None
    balance: float | None = Field(None, description="최근 3개월 평균 사용 잔액 (만 원)")
    reasons: list[ReviewReason] = Field(
        default_factory=list, description="평균 고객보다 B-score 를 가장 많이 낮춘 기록 (큰 순서)"
    )
    guidance: ReviewGuidance | None = Field(
        None, description="다음 재평가를 위한 개선 안내. 일반 한도를 유지한 고객은 None"
    )
    model_version: str
    bscore_model: str | None = Field(None, description="B-score 파일 (models/)")
    note: str
    timestamp: datetime
