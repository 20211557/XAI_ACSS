"""심사역용 Streamlit 대시보드.

왼쪽 사이드바 메뉴 6개: 고객 심사 (+ 거절 고객의 DiCE 승인 경로), XAI 분석,
승인 후 관리 (고객 한 명의 첫 한도 → 12개월 기록 → 재평가, 이유와 개선 안내),
공정성, 모델 성능, 통계 검증.

실행: streamlit run src/dashboard/app.py
(PYTHONPATH 에 프로젝트 루트가 있어야 한다. Docker 이미지는 자동 설정)
모델 파일을 직접 로드하지 않고 모든 결과를 FastAPI 에서 HTTP 로 받는다 (MSA).
"""

from __future__ import annotations

import re

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yaml

from src.config import PROJECT_ROOT, load_config
from src.dashboard.api_client import ApiClient, ApiError

config = load_config()
client = ApiClient()
with open(PROJECT_ROOT / "configs" / "scoring.yaml", encoding="utf-8") as _f:
    SCORING = yaml.safe_load(_f)

RISK_LEVELS = config["dashboard"]["risk_levels"]
# 위험도: (표시 이름, 배경색, 글자색) - 고위험 빨강, 중위험 노랑, 저위험 초록
RISK_STYLE = {
    "low": ("저위험", "#2e7d32", "#ffffff"),
    "medium": ("중위험", "#f9c80e", "#1f1f1f"),
    "high": ("고위험", "#c62828", "#ffffff"),
}
RISK_UP, RISK_DOWN, NEUTRAL = "#c62828", "#2e7d32", "#546e7a"
SERIES = ["#1565c0", "#ef6c00"]

st.set_page_config(page_title="XAI 대안신용평가", page_icon="💳", layout="wide")

# Streamlit 은 지금 화면에 그리지 않은 위젯의 값을 지운다. 다른 메뉴에 갔다 와도 고객 입력과 고른
# 예시가 남도록, 그 위젯 값을 매 실행 처음에 다시 넣어 둔다.
for _key in [k for k in st.session_state if str(k).startswith(("in_", "lc_preset"))]:
    st.session_state[_key] = st.session_state[_key]
st.title("XAI 대안신용평가 · 심사역 대시보드")
st.caption(f"⚠️ {config['project']['disclaimer']}")


@st.cache_data(ttl=60, show_spinner=False)
def fetch(name: str, **kwargs):
    """GET 엔드포인트 결과 (60초 캐시)."""
    return getattr(client, name)(**kwargs)


def short(label: str) -> str:
    return re.sub(r"\s*\([^()]*\)\s*$", "", label).strip()


def source_caption(is_dummy: bool, source: str | None = None, note: str | None = None) -> None:
    """그림·표 아래 출처와 설명. 예시 값을 넣은 경우 (is_dummy) 에만 따로 표시한다."""
    if is_dummy:
        st.caption(f"🟡 **더미 데이터** · {note or '실제 값을 계산할 수 없어 넣은 예시 값'}")
    elif source or note:
        st.caption(" · ".join(p for p in (source, note) if p))


def risk_badge(grade: str) -> str:
    name, bg, fg = RISK_STYLE[RISK_LEVELS.get(grade, "high")]
    return (
        f"<span style='background:{bg};color:{fg};padding:6px 14px;border-radius:14px;"
        f"font-weight:700;font-size:1.1rem'>등급 {grade} · {name}</span>"
    )


def fmt_p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def chart(fig: go.Figure, height: int = 360) -> None:
    fig.update_layout(height=height, margin={"l": 10, "r": 10, "t": 40, "b": 10})
    st.plotly_chart(fig, width="stretch")


with st.sidebar:
    st.subheader("API 서버 상태")
    try:
        health = client.health()
        st.success(f"연결됨 · 모델 `{health['model_version']}`")
        if not health.get("model_available"):
            st.warning("학습된 모델 파일이 없습니다. 고객 심사와 XAI 분석은 사용할 수 없습니다.")
        if health.get("model_version_match") is False:
            st.warning(
                f"API 모델 `{health['model_version']}` 이 최근 학습 결과 "
                f"`{health['trained_model_version']}` 와 다릅니다 "
                "(MODEL_NAME / MODEL_VERSION 확인)."
            )
    except requests.RequestException:
        st.error(f"API 서버에 연결할 수 없습니다: {client.base_url}")
        st.stop()


# ---------------------------------------------------------------------------
# 1. 고객 심사
# ---------------------------------------------------------------------------
def _initial(f: dict, value):
    value = f["default"] if value is None else value
    value = 0 if value is None else value
    return int(round(value)) if f["integer"] else float(value)


def _step(f: dict) -> float | int:
    if f["integer"]:
        return 1
    base = f["default"] or 0
    return 100.0 if base >= 1000 else 1.0 if base >= 10 else 0.01


def _load_values(feats: list[dict], values: dict) -> None:
    for f in feats:
        st.session_state[f"in_{f['feature']}"] = _initial(f, values.get(f["feature"]))
    st.session_state["in_customer_id"] = values.get("customer_id") or ""


def score_gauge(score: int) -> go.Figure:
    grades = sorted(SCORING["grades"], key=lambda g: g["min_score"])
    bounds = [g["min_score"] for g in grades] + [SCORING["score"]["max"]]
    steps = [
        {"range": [bounds[i], bounds[i + 1]], "color": RISK_STYLE[RISK_LEVELS[g["grade"]]][1]}
        for i, g in enumerate(grades)
    ]
    cutoff = min(
        g["min_score"] for g in grades if g["grade"] in SCORING["approval"]["approve_grades"]
    )
    return go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            title={"text": "신용 점수"},
            gauge={
                "axis": {"range": [SCORING["score"]["min"], SCORING["score"]["max"]]},
                "bar": {"color": "#263238", "thickness": 0.25},
                "steps": steps,
                "threshold": {"line": {"color": "#000000", "width": 3}, "value": cutoff},
            },
        )
    )


def tab_review() -> None:
    feats = fetch("features")["features"]
    if "in_customer_id" not in st.session_state:
        _load_values(feats, {})
    try:
        examples = fetch("examples")
    except ApiError:
        examples = []

    st.markdown(
        "고객 정보를 입력하고 **심사하기** 를 누르세요. "
        "입력란은 학습 데이터 중앙값으로 미리 채워져 있습니다."
    )
    b1, b2, b3, b4 = st.columns(4)
    if b1.button("승인 예시", disabled=len(examples) < 1):
        _load_values(feats, examples[0])
    if b2.button("거절 예시", disabled=len(examples) < 2):
        _load_values(feats, examples[1])
    if b3.button("소액 한도 예시", disabled=len(examples) < 3,
                 help="승인선 바로 위 고객 (승인 후 관리 메뉴에서 소액 한도로 시작)"):
        _load_values(feats, examples[2])
    if b4.button("중앙값으로 초기화"):
        _load_values(feats, {})

    with st.form("application"):
        st.text_input("고객 ID", key="in_customer_id")
        left, right = st.columns(2)
        for column, group, title in (
            (left, "credit", "신용 정보"),
            (right, "alternative", "대안 데이터 (시뮬레이션)"),
        ):
            with column:
                st.markdown(f"**{title}**")
                for f in (f for f in feats if f["group"] == group):
                    cast = int if f["integer"] else float
                    st.number_input(
                        f["label_ko"],
                        key=f"in_{f['feature']}",
                        step=_step(f),
                        min_value=None if f["min"] is None else cast(f["min"]),
                        max_value=None if f["max"] is None else cast(f["max"]),
                        help=f"{f['feature']} · 중앙값 {f['default']}",
                    )
        submitted = st.form_submit_button("심사하기", type="primary")

    if submitted:
        payload = {f["feature"]: st.session_state[f"in_{f['feature']}"] for f in feats}
        payload["customer_id"] = st.session_state["in_customer_id"] or None
        st.session_state.pop("recourse", None)  # 이전 고객의 경로는 지운다
        try:
            st.session_state["result"] = client.predict(payload)
            st.session_state["explanation"] = client.explain(payload)
            st.session_state["payload"] = payload
            if st.session_state["result"]["approval_status"] == "REJECTED":
                with st.spinner("DiCE 로 승인 경로를 찾는 중..."):
                    st.session_state["recourse"] = client.recourse(
                        payload,
                        RECOURSE_HORIZON,
                        timeout=config["dashboard"]["recourse_timeout_seconds"],
                    )
        except ApiError as exc:
            st.error(str(exc))

    result = st.session_state.get("result")
    if not result:
        return
    st.divider()
    approved = result["approval_status"] == "APPROVED"
    (st.success if approved else st.error)(
        f"**{'승인' if approved else '거절'} ({result['approval_status']})** · "
        f"고객 {result.get('customer_id') or '-'}"
    )
    gauge, info = st.columns(2)
    with gauge:
        chart(score_gauge(result["credit_score"]), height=300)
    with info:
        st.markdown(risk_badge(result["risk_grade"]), unsafe_allow_html=True)
        st.write("")
        c1, c2 = st.columns(2)
        c1.metric("신용 점수", result["credit_score"], border=True)
        c2.metric("부도 확률", f"{result['default_probability'] * 100:.2f}%", border=True)
        c1.metric("리스크 등급", result["risk_grade"], border=True)
        c2.metric("씬파일러", "예" if result["is_thin_filer"] else "아니오", border=True)
    explanation = st.session_state.get("explanation")
    if explanation and explanation["rejection_reasons"]:
        st.markdown("**주요 위험 요인** (자세한 내용은 XAI 분석 메뉴)")
        for r in explanation["rejection_reasons"][:3]:
            st.markdown(f"- {r['explanation']}")
    if not approved and st.session_state.get("recourse"):
        recourse_section(st.session_state["recourse"])


# ---------------------------------------------------------------------------
# 1-1. DiCE 승인 경로 (고객 심사, 거절 고객). 기간은 api.recourse_default_horizon 으로 고정
# ---------------------------------------------------------------------------
RECOURSE_HORIZON = config["api"]["recourse_default_horizon"]


def recourse_section(rec: dict) -> None:
    st.divider()
    st.subheader(f"승인 경로 ({rec['horizon_months']}개월)")
    st.caption(
        f"바꿀 수 있는 항목 {rec['max_changed_features']}가지 이하를 {rec['horizon_months']}개월 "
        f"안에 바꿔 {rec['target_score']}점에 닿는 가장 쉬운 방법입니다 (DiCE)."
    )
    if rec["status"] != "found":
        st.warning(rec["note"])
        return
    path = rec["path"]
    prob = path["approval_probability"]
    m1, m2 = st.columns(2)
    m3, m4 = st.columns(2)
    m1.metric(
        "바뀐 뒤 점수",
        path["score_after"],
        f"{path['score_after'] - rec['credit_score']:+d}점",
        border=True,
        help=f"목표 {rec['target_score']}점, 승인 기준 {rec['approval_cutoff']}점",
    )
    m2.metric(
        "승인 가능성",
        "-" if prob is None else f"약 {prob * 100:.0f}%",
        border=True,
        help=f"평가 모델을 조금씩 다른 데이터로 {path['approval_models']}번 다시 만들었을 때 "
        "이 점수의 경로를 승인한 비율",
    )
    m3.metric("걸리는 기간", f"약 {path['months']:g}개월", border=True)
    m4.metric("바꿀 항목", f"{len(path['changes'])}가지", border=True)
    chance = "" if prob is None else f" 이 경로의 승인 가능성은 약 {prob * 100:.0f}% 입니다."
    st.warning(
        f"**이 경로를 따라도 승인이 보장되지는 않습니다.**{chance}\n\n"
        "- 평가 모델은 새 자료로 다시 만들어지므로, 같은 경로라도 결과가 달라질 수 있습니다.\n"
        "- 그동안 다른 항목이 나빠지면 (새 연체, 소득 감소 등) 점수가 내려갑니다.\n"
        "- 승인 기준이나 심사 정책이 바뀔 수 있습니다."
    )
    single = len(path["changes"]) == 1
    rows = []
    for c in path["changes"]:
        row = {
            "항목": short(c["feature_name_kr"]),
            "지금": c["current_text"],
            "바뀐 뒤": c["proposed_text"],
            "기간": f"약 {c['months']:g}개월",
            "이것만 바뀌면": f"{c['score_if_only_this']}점",
        }
        if not single:
            row["이것이 빠지면"] = f"{c['score_without_this']}점"
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.markdown("**왜 이 경로인가요?**")
    st.markdown(path["summary"])
    for c in path["changes"]:
        st.markdown(f"- {c['why']}")
    if path["linked_debt_ratio"] is not None:
        st.caption(
            "소득이 늘어도 갚는 돈은 그대로라고 보고, 부채비율을 "
            f"{path['linked_debt_ratio'] * 100:.0f}% 로 다시 계산했습니다."
        )
    st.caption(
        f"계산 {rec['elapsed_seconds']:.2f}초 · 배포 모델 {rec['model_version']}"
    )


# ---------------------------------------------------------------------------
# 2. XAI 분석
# ---------------------------------------------------------------------------
def waterfall(exp: dict, top: int = 10) -> go.Figure:
    shap = exp["shap_values"]
    names, values = exp["feature_names_kr"], exp["feature_values"]
    ordered = sorted(shap, key=lambda f: -abs(shap[f]))
    shown, rest = ordered[:top], ordered[top:]
    labels = ["기준값 (평균 고객)"]
    for f in shown:
        v = values.get(f)
        labels.append(f"{short(names.get(f, f))} = {'없음' if v is None else round(v, 2)}")
    x = [exp["base_value"]] + [shap[f] for f in shown]
    measure = ["absolute"] + ["relative"] * len(shown)
    if rest:
        labels.append(f"기타 {len(rest)}개 변수")
        x.append(sum(shap[f] for f in rest))
        measure.append("relative")
    labels.append(f"최종 (PD {exp['default_probability'] * 100:.2f}%)")
    x.append(0)
    measure.append("total")
    fig = go.Figure(
        go.Waterfall(
            orientation="h",
            measure=measure,
            y=labels,
            x=x,
            increasing={"marker": {"color": RISK_UP}},
            decreasing={"marker": {"color": RISK_DOWN}},
            totals={"marker": {"color": NEUTRAL}},
            connector={"line": {"color": "#b0bec5"}},
        )
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title="SHAP Waterfall (부도 log-odds, 빨강 = 위험 증가)", showlegend=False)
    return fig


def tab_xai() -> None:
    glob = fetch("explain_global")
    left, right = st.columns(2)
    with left:
        st.markdown("**SHAP Summary Plot** · 전역 해석 (test 세트, 상위 15개 변수)")
        st.image(fetch("summary_plot"), width="stretch")
        st.caption(
            "점 하나 = 신청자 한 명. 오른쪽일수록 부도 위험을 높였고, 색은 변수 값입니다 "
            "(주황 = 높음, 파랑 = 낮음). reports/figures/13_shap_summary_ko.png"
        )
        with st.expander("평균 |SHAP| 막대 그래프 (상위 10개, 조치 가능성 표시)"):
            df = pd.DataFrame(glob["features"]).sort_values("mean_abs_shap")
            fig = go.Figure(
                go.Bar(
                    x=df["mean_abs_shap"],
                    y=[short(n) for n in df["feature_name_kr"]],
                    orientation="h",
                    marker_color=SERIES[0],
                    hovertext=df["actionability"],
                )
            )
            fig.update_layout(title="전역 변수 중요도 (평균 |SHAP|)", xaxis_title="평균 |SHAP|")
            chart(fig, height=420)
            source_caption(glob["is_dummy"], glob["source"], glob["note"])
    with right:
        exp = st.session_state.get("explanation")
        if not exp:
            st.info(
                "고객 심사 메뉴에서 심사를 실행하면 "
                "개별 고객의 Waterfall Plot 과 거절 사유가 표시됩니다."
            )
            return
        chart(waterfall(exp), height=420)
        st.caption(
            f"기준값 {exp['base_value']:.3f} + SHAP 합 = 최종 log-odds → 부도 확률 "
            f"{exp['default_probability'] * 100:.2f}% · 배포 모델"
        )

    title = (
        "거절 사유 Top 5"
        if exp["approval_status"] == "REJECTED"
        else "주요 위험 요인 Top 5 (승인 고객)"
    )
    st.subheader(title)
    st.caption(
        f"부도 위험을 높인 변수 {exp['total_rejection_factors']}개 중 기여도가 큰 순서. "
        "기여도는 승인 방향 기준 log-odds (음수 = 거절 쪽)."
    )
    for r in exp["rejection_reasons"]:
        st.markdown(
            f"**{r['rank']}. {r['feature_name_kr']}** · `{r['actionability_label']}`  \n"
            f"{r['explanation']}"
        )
    if not exp["rejection_reasons"]:
        st.success("부도 위험을 눈에 띄게 높인 변수가 없습니다.")


# ---------------------------------------------------------------------------
# 3. 승인 후 관리: 고객 한 명의 첫 한도 → 12개월 기록 → 12개월 차 재평가
# ---------------------------------------------------------------------------
DPD_LABELS = {0: "제때 냄", 1: "1~29일 연체", 2: "30~59일 연체", 3: "60~89일 연체"}
DPD_COLORS = {0: "#1565c0", 1: "#f9a825", 2: "#ef6c00", 3: RISK_UP}
ACTION_BOX = {"increase": st.success, "keep": st.info, "decrease": st.warning, "suspend": st.error}


def manwon(value: float) -> str:
    """금액 (만 원 단위) 표시."""
    return f"{value:,.0f}만 원"


def _months_table(preset: dict) -> pd.DataFrame:
    """예시 기록 → 편집 표 (사용률은 %, 납부는 체크)."""
    return pd.DataFrame(
        [
            {
                "월": i,
                "연체": DPD_LABELS[m["dpd"]],
                "한도 사용률 (%)": round(m["utilization"] * 100),
                "통신비 납부": bool(m["telecom_paid"]),
                "공과금 납부": bool(m["utility_paid"]),
                "소비 일관성": float(m["spending_consistency"]),
            }
            for i, m in enumerate(preset["months"], start=1)
        ]
    )


def _months_records(table: pd.DataFrame) -> list[dict]:
    """편집 표 → POST /lifecycle/review 의 months."""
    code = {v: k for k, v in DPD_LABELS.items()}
    return [
        {
            "dpd": code[r["연체"]],
            "utilization": float(r["한도 사용률 (%)"]) / 100,
            "telecom_paid": bool(r["통신비 납부"]),
            "utility_paid": bool(r["공과금 납부"]),
            "spending_consistency": float(r["소비 일관성"]),
        }
        for _, r in table.iterrows()
    ]


def _months_chart(table: pd.DataFrame, line: float) -> None:
    code = {v: k for k, v in DPD_LABELS.items()}
    dpd = table["연체"].map(code)
    fig = go.Figure(
        go.Bar(
            x=table["월"],
            y=table["한도 사용률 (%)"],
            marker_color=[DPD_COLORS[d] for d in dpd],
            customdata=[[DPD_LABELS[d], u / 100 * line] for d, u in
                        zip(dpd, table["한도 사용률 (%)"], strict=True)],
            hovertemplate="%{x}개월 차: 사용률 %{y}% (약 %{customdata[1]:,.0f}만 원)<br>"
            "%{customdata[0]}<extra></extra>",
        )
    )
    fig.update_layout(
        title="월별 한도 사용률 (색: 파랑 제때 냄, 노랑·주황·빨강 연체)",
        xaxis={"title": "승인 후 개월", "dtick": 1},
        yaxis={"title": "한도 사용률 (%)", "range": [0, 100]},
    )
    chart(fig, height=260)


def lifecycle_customer(s: dict) -> None:
    """고객 심사 메뉴에서 심사한 고객: ① 첫 한도 → ② 12개월 이용 기록 → ③ 12개월 차 재평가."""
    months_n = s["bscore"]["observation_months"]
    spec = next(x for x in s["scenarios"] if x["scenario"] == s["main_scenario"])
    std_min, small_min = spec["standard_min_score"], spec["small_min_score"]
    payload, result = st.session_state.get("payload"), st.session_state.get("result")
    st.markdown(
        "카드사는 한도를 작게 시작해 이용 기록을 보며 늘리거나 줄입니다. 고객 심사 메뉴에서 심사한 "
        "고객이 승인된 뒤의 과정을 따라갑니다. **① 첫 한도** 를 정하고, "
        f"**② {months_n}개월 이용 기록** 을 넣은 뒤, **③ {months_n}개월 차 재평가** 로 한도를 "
        "조정하고 이유와 개선 방법을 안내합니다."
    )
    if not payload or not result:
        st.info(
            "먼저 **고객 심사** 메뉴에서 고객을 심사하세요. 승인선 바로 위 고객의 흐름을 보려면 "
            "**소액 한도 예시** 를 불러와 심사하면 됩니다."
        )
        return

    # ① 첫 한도 ---------------------------------------------------------------
    st.subheader("① 심사 점수로 첫 한도를 정합니다")
    score = result["credit_score"]
    tier = "standard" if score >= std_min else "small" if score >= small_min else "declined"
    line = s["limits"].get(tier, 0)
    rate = s["annual_rates"].get(tier)
    c1, c2, c3 = st.columns(3)
    c1.metric("고객", result.get("customer_id") or "-", border=True)
    c2.metric("신청 점수", score, border=True)
    c3.metric(f"첫 한도 (연 {rate * 100:g}%)" if rate else "첫 한도",
              manwon(line) if line else "없음", border=True)
    if tier == "standard":
        st.success(f"{std_min}점 이상이라 **일반 한도 {manwon(line)}** 으로 시작합니다.")
    elif tier == "small":
        st.warning(
            f"승인선 ({small_min}점) 바로 위 ({small_min}~{std_min - 1}점) 라 위험을 가늠하기 "
            f"어려워 **소액 한도 {manwon(line)}** 으로 시작합니다. {months_n}개월 기록이 좋으면 "
            f"{manwon(s['limits']['step_up'])} 으로 올립니다."
        )
    else:
        st.error(
            f"{small_min}점 미만이라 거절되어 한도가 없습니다. 승인까지 가는 방법은 고객 심사 "
            "메뉴의 결과 아래에서 볼 수 있습니다."
        )
        return

    # ② 12개월 이용 기록 ------------------------------------------------------
    st.subheader(f"② 승인 후 {months_n}개월 이용 기록")
    presets = fetch("lifecycle_presets")["presets"]
    labels = {p["label"]: p for p in presets}
    pick = st.radio("예시 기록", list(labels), horizontal=True, key="lc_preset")
    preset = labels[pick]
    st.caption(
        f"{preset['description']}. 표의 값을 직접 고칠 수 있습니다. 한도 사용률은 승인 때 "
        f"받은 한도 ({manwon(line)}) 대비 월말 사용 잔액의 비율입니다. 설명을 위한 예시이며 "
        "실제 고객 기록이 아닙니다."
    )
    # 다른 메뉴나 다른 예시에 갔다 오면 표의 편집 상태가 지워진다. 그때는 마지막으로 고친 표를 새
    # 편집기 (새 key) 에 다시 넣고, 같은 화면에서 고치는 동안에는 편집기를 그대로 둔다.
    base, saved = f"lc_base_{preset['key']}", f"lc_saved_{preset['key']}"
    if st.session_state["page_changed"] or st.session_state.get("lc_last_preset") != preset["key"]:
        st.session_state["lc_version"] = st.session_state.get("lc_version", 0) + 1
        st.session_state[base] = st.session_state.get(saved, _months_table(preset))
    st.session_state["lc_last_preset"] = preset["key"]
    table = st.data_editor(
        st.session_state[base],
        key=f"lc_months_{preset['key']}_{st.session_state['lc_version']}",
        hide_index=True,
        width="stretch",
        num_rows="fixed",
        disabled=["월"],
        column_config={
            "연체": st.column_config.SelectboxColumn(options=list(DPD_LABELS.values()),
                                                   required=True),
            "한도 사용률 (%)": st.column_config.NumberColumn(min_value=0, max_value=100, step=1,
                                                         required=True),
            "통신비 납부": st.column_config.CheckboxColumn(help="체크 = 제때 냄"),
            "공과금 납부": st.column_config.CheckboxColumn(help="체크 = 제때 냄"),
            "소비 일관성": st.column_config.NumberColumn(
                min_value=0, max_value=100, step=1, required=True,
                help="매달 소비 금액이 얼마나 일정한지 (0~100, 높을수록 일정)",
            ),
        },
    )
    st.session_state[saved] = table
    _months_chart(table, line)

    # ③ 12개월 차 재평가 ------------------------------------------------------
    st.subheader(f"③ {months_n}개월 차 재평가")
    months = _months_records(table)
    signature = (repr(payload), repr(months))
    if st.button(f"{months_n}개월 차 재평가하기", type="primary"):
        try:
            with st.spinner("이용 기록으로 다시 평가하는 중..."):
                body = client.lifecycle_review(payload, months)
            st.session_state["lc_review"] = (signature, body)
        except ApiError as exc:
            st.error(str(exc))
            return
    saved = st.session_state.get("lc_review")
    if not saved:
        st.caption("기록을 확인한 뒤 버튼을 누르세요.")
        return
    if saved[0] != signature:
        st.caption("고객이나 기록이 바뀌었습니다. 버튼을 다시 누르면 새 기록으로 평가합니다.")
        return
    lifecycle_review_result(saved[1], s)


def lifecycle_review_result(r: dict, s: dict) -> None:
    """POST /lifecycle/review 결과: 조치와 한도 변화, 이유, 개선 안내."""
    action = r["action"]
    rate = f" (연 {r['new_annual_rate'] * 100:g}%)" if r.get("new_annual_rate") else ""
    change = (
        f"{manwon(r['line'])} → {manwon(r['new_line'])}{rate}"
        if r["new_line"] != r["line"] else f"{manwon(r['line'])} 그대로{rate}"
    )
    extra = {
        "suspend": " 새로 쓸 수 없고, 한도는 지금 쓰고 있는 잔액까지 줄어듭니다.",
        "decrease": " 단, 지금 쓰고 있는 잔액 아래로는 줄이지 않습니다.",
    }.get(action, "")
    ACTION_BOX[action](f"**{r['action_label']}**: 한도 {change}.{extra}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("재평가 점수 (B-score)", r["b_score"], f"{r['b_score'] - r['credit_score']:+d} "
              "(신청 점수 대비)", border=True)
    c2.metric("재평가 등급", r["b_grade"], border=True)
    c3.metric("최근 3개월 사용 잔액", manwon(r["balance"]), border=True)
    c4.metric("새 한도", manwon(r["new_line"]), border=True)
    grades = sorted(s["action_rules"], key=lambda x: -x["min_score"])
    rules = ", ".join(
        f"{x['grade']} ({x['min_score']}점 이상) {x['label']}" if x["min_score"] > 0
        else f"{x['grade']} ({grades[i - 1]['min_score']}점 미만) {x['label']}"
        for i, x in enumerate(grades)
    )
    st.caption(
        f"등급별 조치: {rules}. 증액은 소액 한도 고객만 받습니다. B-score 는 "
        f"{r['observation_months']}개월 기록과 신청 점수를 함께 보는 점수로, 신청 점수와 같은 "
        "눈금입니다."
    )

    st.markdown("**왜 이런 결과인가요?**")
    if r["reasons"]:
        st.markdown("\n".join(f"- {x['text_ko']}" for x in r["reasons"]))
        st.caption("평균 고객보다 점수를 가장 많이 낮춘 기록부터 보여 줍니다.")
    else:
        st.markdown("- 평균 고객보다 점수를 낮춘 기록이 없습니다.")

    st.markdown("**어떻게 하면 좋아지나요?**")
    g = r.get("guidance")
    if not g:
        st.markdown("- 일반 한도를 그대로 씁니다. 지금처럼 제때 갚으면 됩니다.")
    else:
        (st.success if g["achievable"] else st.warning)(g["message_ko"])
        keep = "-" if g["keep_rate"] is None else f"{g['keep_rate'] * 100:.0f}%"
        detail = (
            f"목표: {g['goal_label']} ({g['target_score']}점 이상, 여유를 두고 "
            f"{g['path_score']}점을 노림)"
        )
        if g["achievable"]:
            detail += (
                f" · 기간 {g['horizon_months']}개월 · 유지할 사용 잔액 "
                f"{manwon(g['required_amount'])} 이하 (지금 {manwon(g['current_amount'])}) · "
                f"B-score 를 다시 학습해도 이 경로가 목표를 넘는 비율 {keep}"
            )
        st.caption(
            f"심사역용: {detail}. 안내 문구에는 점수와 모델을 쓰지 않고 행동과 금액만 씁니다."
        )

    with st.expander(f"B-score 입력값 ({r['observation_months']}개월 기록 요약)"):
        pct_keys = ("util_mean", "util_last3", "util_trend")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "항목": r["behavior_labels"].get(k, k),
                        "값": f"{v * 100:.0f}%" if k in pct_keys else f"{v:g}",
                    }
                    for k, v in r["behavior"].items()
                ]
            ),
            hide_index=True,
            width="stretch",
        )
    st.caption(f"{r.get('bscore_model') or 'B-score'} · {r['note']}")


def tab_lifecycle() -> None:
    s = fetch("lifecycle_summary")   # 한도 구간, 금리, 등급별 조치 규칙 (configs/lifecycle.yaml)
    if s["model_match"] is False:
        st.warning(
            f"B-score 를 만든 모델 ({s['model_version']}) 이 지금 배포 모델과 다릅니다. "
            "python -m src.lifecycle 을 다시 실행해야 합니다."
        )
    lifecycle_customer(s)


# ---------------------------------------------------------------------------
# 4. 공정성
# ---------------------------------------------------------------------------
ATTRIBUTES = {"gender": "성별 (시뮬레이션)", "age_band": "연령대"}


def tab_fairness() -> None:
    fair = fetch("fairness")
    th = fair["thresholds"]
    lo, hi = th["di_ratio_bounds"]
    cols = st.columns(2)
    for column, (attr, title) in zip(cols, ATTRIBUTES.items(), strict=True):
        s = fair["attributes"][attr]
        with column:
            st.subheader(title)
            groups = list(s["groups"])
            rates = [s["groups"][g]["approval_rate"] for g in groups]
            ci = [
                s["groups"][g]["approval_ci95"] or [r, r]
                for g, r in zip(groups, rates, strict=True)
            ]
            fig = go.Figure(
                go.Bar(
                    x=groups,
                    y=rates,
                    marker_color=SERIES[0],
                    text=[f"{r * 100:.1f}%" for r in rates],
                    textposition="outside",
                    error_y={
                        "type": "data",
                        "symmetric": False,
                        "array": [c[1] - r for c, r in zip(ci, rates, strict=True)],
                        "arrayminus": [r - c[0] for c, r in zip(ci, rates, strict=True)],
                    },
                )
            )
            fig.update_layout(
                title="집단별 승인율 (95% 신뢰구간)",
                yaxis={"range": [0, 1.05], "tickformat": ".0%"},
            )
            chart(fig, height=320)
            m1, m2, m3 = st.columns(3)
            m1.metric(
                "DI Ratio",
                f"{s['di_ratio']:.3f}",
                "통과" if s["di_pass"] else "기준 위반",
                delta_color="normal" if s["di_pass"] else "inverse",
                border=True,
                help=f"집단 승인율 최소/최대, 허용 범위 {lo}~{hi}",
            )
            m2.metric(
                "EO · TPR 차이",
                f"{s['equalized_odds_tpr_diff']:.3f}",
                border=True,
                help="상환자 중 승인 비율의 집단 간 최대 차이 "
                f"(기준 ≤ {th['equalized_odds_max_diff']})",
            )
            m3.metric(
                "EO · FPR 차이",
                f"{s['equalized_odds_fpr_diff']:.3f}",
                "통과" if s["eo_pass"] else "기준 위반",
                delta_color="normal" if s["eo_pass"] else "inverse",
                border=True,
                help="부도자 중 승인 비율의 집단 간 최대 차이 "
                f"(기준 ≤ {th['equalized_odds_max_diff']})",
            )
            for w in s["warnings"]:
                st.warning(w)
    source_caption(fair["is_dummy"], fair["source"], fair["note"])

    st.divider()
    mit = fetch("mitigation")
    served = fetch("health")["model_version"]
    # v2.0: the shipped model is the reweighted one, so "after" (reweighting) is what the API serves
    applied = mit["method"] == "reweighting"
    st.subheader("Bias Mitigation 전/후 비교" + (" (배포 모델에 적용)" if applied else " (배포 모델 미적용)"))
    if applied:
        st.info(
            f"'적용 전'은 완화 전 모델(v1.0), '적용 후'는 가중치 재학습으로 다시 학습한 현재 배포 모델 "
            f"`{served}` 의 test 세트 결과입니다. 위 공정성 지표와 고객 심사, 모델 성능 메뉴도 "
            "배포 모델 기준입니다."
        )
    else:
        st.info(
            f"'적용 후'는 완화 방법을 적용했다면 나왔을 test 세트 결과입니다. 현재 배포 모델 "
            f"`{served}` 에는 적용하지 않았습니다."
        )
    names = [ATTRIBUTES[a] for a in mit["before"]]
    left, right = st.columns(2)
    for column, metric, title, line in (
        (left, lambda s: s["di_ratio"], "DI Ratio (높을수록 공정)", lo),
        (
            right,
            lambda s: max(s["equalized_odds_tpr_diff"], s["equalized_odds_fpr_diff"]),
            "Equalized Odds 최대 차이 (낮을수록 공정)",
            th["equalized_odds_max_diff"],
        ),
    ):
        fig = go.Figure()
        for (side, label), color in zip(
            (
                ("before", "적용 전 (v1.0)" if applied else "적용 전 (배포 모델)"),
                ("after", "적용 후 (더미)" if mit["after_is_dummy"]
                 else ("적용 후 (배포 모델)" if applied else "적용 후 (미적용)")),
            ),
            SERIES,
            strict=True,
        ):
            fig.add_bar(
                name=label, x=names, y=[metric(mit[side][a]) for a in mit[side]], marker_color=color
            )
        fig.add_hline(y=line, line_dash="dash", line_color=RISK_UP, annotation_text=f"기준 {line}")
        fig.update_layout(title=title, barmode="group")
        with column:
            chart(fig, height=320)
    source_caption(False, mit["source"],
                   "적용 전 = 완화 전 모델 v1.0" if applied else f"적용 전 = 배포 모델 {served}")
    source_caption(
        mit["after_is_dummy"],
        note=f"적용 후 ({mit['method']}, {'배포 모델 ' + served if applied else '배포 모델 미적용'}): "
        f"{mit['note']}",
    )


# ---------------------------------------------------------------------------
# 5. 모델 성능
# ---------------------------------------------------------------------------
def _score_hover(curve: dict, x_name: str, y_name: str) -> dict:
    """Hover text with the score cutoff of each point (real curves only)."""
    scores = curve.get("score")
    if not scores:
        return {}
    return {
        "customdata": ["-" if s is None else s for s in scores],
        "hovertemplate": f"{x_name} %{{x:.3f}}<br>{y_name} %{{y:.3f}}"
        "<br>%{customdata}점 이하 거절<extra></extra>",
    }


def _add_operating_point(fig: go.Figure, op: dict | None, x_key: str, y_key: str) -> None:
    """Marks where the actual approval rule (score cutoff) sits on the curve."""
    if not op:
        return
    fig.add_scatter(
        x=[op[x_key]],
        y=[op[y_key]],
        mode="markers",
        name=f"승인 기준 {op['cutoff_score']}점",
        marker={"color": RISK_UP, "size": 12, "symbol": "diamond"},
        hovertemplate=f"승인 기준 {op['cutoff_score']}점<br>"
        f"{x_key} {op[x_key]:.3f}, {y_key} {op[y_key]:.3f}<extra></extra>",
    )


def tab_performance() -> None:
    m = fetch("metrics")
    cols = st.columns(5)
    for column, (label, key) in zip(
        cols,
        (
            ("AUC-ROC", "auc"),
            ("KS", "ks"),
            ("Precision", "precision"),
            ("Recall", "recall"),
            ("F1", "f1"),
        ),
        strict=True,
    ):
        ci = m.get(f"{key}_ci95")
        column.metric(
            label,
            f"{m[key]:.3f}",
            border=True,
            help=f"95% 신뢰구간 {ci[0]:.3f}~{ci[1]:.3f}" if ci else None,
        )
    cols = st.columns(4)
    cols[0].metric(
        "씬파일러 AUC 향상",
        f"{m['thin_auc_lift']:+.3f}",
        border=True,
        help=f"대안 데이터 포함 {m['thin_auc']:.3f} vs 미포함 {m['thin_auc_gmsc_only']:.3f}",
    )
    cols[1].metric("PSI", f"{m['psi']:.4f}", border=True)
    cols[2].metric("승인율", f"{m['approval_rate'] * 100:.1f}%", border=True)
    cols[3].metric("test 행 수", f"{m['rows']:,}", border=True)
    source_caption(
        m["is_dummy"], m["source"], f"모델 {m['model_version']}, {m['evaluated_on']} 세트"
    )

    left, mid, right = st.columns(3)
    with left:
        roc = m["roc_curve"]
        fig = go.Figure()
        fig.add_scatter(
            x=roc["fpr"],
            y=roc["tpr"],
            mode="lines",
            name=f"모델 (AUC {roc.get('auc') or m['auc']:.3f})",
            line={"color": SERIES[0], "width": 3},
            **_score_hover(roc, "FPR", "TPR"),
        )
        fig.add_scatter(
            x=[0, 1], y=[0, 1], mode="lines", name="무작위", line={"dash": "dash", "color": NEUTRAL}
        )
        _add_operating_point(fig, roc.get("operating_point"), "fpr", "tpr")
        fig.update_layout(
            title="ROC Curve",
            xaxis_title="FPR (상환자 중 거절 비율)",
            yaxis_title="TPR (부도자 중 거절 비율)",
            legend={"x": 0.35, "y": 0.05},
        )
        chart(fig)
        source_caption(roc["is_dummy"], roc.get("source"), roc["note"])
    with mid:
        pr = m["pr_curve"]
        fig = go.Figure()
        ap = pr.get("average_precision")
        fig.add_scatter(
            x=pr["recall"],
            y=pr["precision"],
            mode="lines",
            name=f"모델 (AP {ap:.3f})" if ap is not None else "모델",
            line={"color": SERIES[0], "width": 3},
            **_score_hover(pr, "Recall", "Precision"),
        )
        fig.add_hline(
            y=pr["baseline"],
            line_dash="dash",
            line_color=NEUTRAL,
            annotation_text=f"부도율 {pr['baseline']:.3f}",
        )
        _add_operating_point(fig, pr.get("operating_point"), "recall", "precision")
        fig.update_layout(
            title="Precision-Recall Curve",
            xaxis_title="Recall (부도자 중 거절 비율)",
            yaxis_title="Precision (거절자 중 부도 비율)",
            yaxis={"range": [0, 1.02]},
            legend={"x": 0.02, "y": 0.05},
        )
        chart(fig)
        source_caption(pr["is_dummy"], pr.get("source"), pr["note"])
    with right:
        cm = m["confusion_matrix"]
        z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
        fig = go.Figure(
            go.Heatmap(
                z=z,
                x=["예측: 승인", "예측: 거절"],
                y=["실제: 상환", "실제: 부도"],
                colorscale="Blues",
                text=[[f"{v:,}" for v in row] for row in z],
                texttemplate="%{text}",
                showscale=False,
            )
        )
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(title="혼동행렬 (양성 = 부도 = 거절)")
        chart(fig)
        source_caption(cm["is_dummy"], note=cm["note"])

    st.subheader("등급별 분포 (test 세트)")
    grades = pd.DataFrame(m["grade_table"]).rename(
        columns={
            "grade": "등급",
            "rows": "고객 수",
            "share": "비중",
            "mean_pd": "평균 PD",
            "default_rate": "실제 부도율",
            "min_score": "최저 점수",
            "max_score": "최고 점수",
        }
    )
    grades["위험도"] = grades["등급"].map(lambda g: RISK_STYLE[RISK_LEVELS.get(g, "high")][0])
    st.dataframe(
        grades,
        hide_index=True,
        width="stretch",
        column_config={
            "비중": st.column_config.NumberColumn(format="percent"),
            "평균 PD": st.column_config.NumberColumn(format="percent"),
            "실제 부도율": st.column_config.NumberColumn(format="percent"),
        },
    )


# ---------------------------------------------------------------------------
# 6. 통계 검증
# ---------------------------------------------------------------------------
def tab_statistics() -> None:
    a = fetch("anova")
    for key in ("test_1", "test_2"):
        t = a[key]
        st.subheader(t["test_name"])
        left, right = st.columns([3, 2])
        with left:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "F 통계량": t["f_statistic"],
                            "p-value": fmt_p(t["p_value"]),
                            "η² (효과 크기)": t["effect_size_eta_squared"],
                            "해석": t["effect_size_ko"],
                            "유의 (p < α)": "예" if t["is_significant"] else "아니오",
                            "α": t["alpha"],
                            "집단당 표본": ", ".join(str(n) for n in t["group_sizes"].values()),
                        }
                    ]
                ),
                hide_index=True,
                width="stretch",
            )
            if t["post_hoc_tukey"]:
                st.markdown("**Tukey HSD 사후 검정**")
                tukey = pd.DataFrame(t["post_hoc_tukey"]).rename(
                    columns={
                        "comparison": "비교",
                        "mean_diff": "평균 차이",
                        "p_adj": "보정 p",
                        "ci_lower": "CI 하한",
                        "ci_upper": "CI 상한",
                        "significant": "유의",
                    }
                )
                tukey["보정 p"] = tukey["보정 p"].map(fmt_p)
                st.dataframe(tukey, hide_index=True, width="stretch")
            else:
                st.caption("p ≥ α 이므로 사후 검정(Tukey HSD)을 하지 않습니다.")
        with right:
            means = t["group_means"]
            low, high = min(means.values()), max(means.values())
            pad = max((high - low) * 0.5, 0.005)
            fig = go.Figure(
                go.Bar(
                    x=list(means),
                    y=list(means.values()),
                    marker_color=SERIES[0],
                    text=[f"{v:.4f}" for v in means.values()],
                    textposition="outside",
                )
            )
            fig.update_layout(title="집단별 평균 AUC", yaxis={"range": [low - pad, high + pad]})
            chart(fig, height=300)
    two_way_section(a["test_3"])
    source_caption(a["is_dummy"], a["source"], a["note"])


def two_way_section(t: dict) -> None:
    """보너스 Two-way ANOVA: 효과 표, 칸 평균, 짝지은 교호작용 검정, 교호작용 그래프."""
    st.subheader(f"보너스 · {t['test_name']}")
    row_factor, col_factor = t["factors"]
    left, right = st.columns([3, 2])
    with left:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "효과": e["effect"],
                        "F 통계량": e["f_statistic"],
                        "p-value": fmt_p(e["p_value"]),
                        "부분 η²": e["partial_eta_squared"],
                        "해석": e["effect_size_ko"],
                        "유의 (p < α)": "예" if e["is_significant"] else "아니오",
                    }
                    for e in t["effects"]
                ]
            ),
            hide_index=True,
            width="stretch",
        )
        cells = pd.DataFrame(t["cell_means"]).pivot(index="row", columns="column", values="mean")
        cells = cells.loc[t["levels"][row_factor], t["levels"][col_factor]]
        cells[f"향상 ({' - '.join(reversed(t['levels'][col_factor]))})"] = pd.Series(
            t["simple_effects"]
        )
        st.markdown(f"**칸별 평균 AUC** (칸당 {t['cell_means'][0]['n']}개)")
        st.dataframe(cells.rename_axis(row_factor).round(4), width="stretch")
        pc = t["paired_check"]
        st.markdown(
            f"**보조 점검 (짝지은 교호작용 검정)**: 향상 차이 평균 {pc['mean_contrast']:+.4f}, "
            f"t = {pc['t_statistic']:.2f}, p = {fmt_p(pc['p_value'])}, "
            f"{pc['n_pairs']}개 폴드 중 {pc['positive_pairs']}개 양수"
        )
        st.caption(f"{pc['description']}. 같은 폴드의 두 값이 같은 모델에서 나오는 상관을 지운다.")
    with right:
        fig = go.Figure()
        for i, level in enumerate(t["levels"][row_factor]):
            rows = [c for c in t["cell_means"] if c["row"] == level]
            fig.add_trace(
                go.Scatter(
                    x=[c["column"] for c in rows],
                    y=[c["mean"] for c in rows],
                    name=level,
                    mode="lines+markers+text",
                    marker_color=SERIES[i % len(SERIES)],
                    text=[f"{c['mean']:.4f}" for c in rows],
                    textposition="top left" if i == 0 else "bottom right",
                )
            )
        fig.update_layout(
            title="교호작용 그래프 (기울기 차이 = 교호작용)",
            xaxis_title=col_factor,
            yaxis_title="평균 AUC",
            legend={"orientation": "h", "y": -0.25},
        )
        chart(fig, height=340)


PAGES = [  # (제목, 그리는 함수, 주소, 아이콘)
    ("고객 심사", tab_review, "review", ":material/person_search:"),
    ("XAI 분석", tab_xai, "xai", ":material/insights:"),
    ("승인 후 관리", tab_lifecycle, "lifecycle", ":material/credit_card:"),
    ("공정성", tab_fairness, "fairness", ":material/balance:"),
    ("모델 성능", tab_performance, "performance", ":material/monitoring:"),
    ("통계 검증", tab_statistics, "statistics", ":material/functions:"),
]


def _page(title: str, render):
    def run() -> None:
        # 이번 실행이 이 메뉴에 막 들어온 것인지 (승인 후 관리의 표 편집 상태 복원에 쓴다)
        st.session_state["page_changed"] = st.session_state.get("page") != title
        st.session_state["page"] = title
        st.header(title)
        try:
            render()
        except (ApiError, requests.RequestException) as exc:
            st.error(f"API 호출에 실패했습니다: {exc}")

    return run


st.navigation(
    [
        st.Page(_page(title, render), title=title, url_path=path, icon=icon, default=i == 0)
        for i, (title, render, path, icon) in enumerate(PAGES)
    ],
    position="sidebar",
).run()
