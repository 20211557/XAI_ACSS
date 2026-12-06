"""심사역용 Streamlit 대시보드.

7개 탭: 고객 심사 (+ DiCE 승인 경로), XAI 분석, 승인 경로, 승인 후 관리 (소액 한도, B-score
재평가, 개선 안내), 공정성, 모델 성능, 통계 검증.

실행: streamlit run src/dashboard/app.py
(PYTHONPATH 에 프로젝트 루트가 있어야 한다. Docker 이미지는 자동 설정)
모델 파일을 직접 로드하지 않고 모든 결과를 FastAPI 에서 HTTP 로 받는다 (MSA).
"""

from __future__ import annotations

import math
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
st.title("XAI 대안신용평가 · 심사역 대시보드")
st.caption(f"⚠️ {config['project']['disclaimer']}")


@st.cache_data(ttl=60, show_spinner=False)
def fetch(name: str, **kwargs):
    """GET 엔드포인트 결과 (60초 캐시)."""
    return getattr(client, name)(**kwargs)


def short(label: str) -> str:
    return re.sub(r"\s*\([^()]*\)\s*$", "", label).strip()


def source_caption(is_dummy: bool, source: str | None = None, note: str | None = None) -> None:
    if is_dummy:
        st.caption(f"🟡 **더미 데이터** · {note or '실제 값을 계산할 수 없어 넣은 예시 값'}")
    else:
        st.caption(" · ".join(p for p in ("✅ 실제 데이터", source, note) if p))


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
    st.caption("🟡 표시는 아직 계산할 수 없어 넣은 더미 데이터입니다.")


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
    b1, b2, b3, _ = st.columns([1, 1, 1, 3])
    if b1.button("승인 예시", disabled=len(examples) < 1):
        _load_values(feats, examples[0])
    if b2.button("거절 예시", disabled=len(examples) < 2):
        _load_values(feats, examples[1])
    if b3.button("중앙값으로 초기화"):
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
        st.markdown("**주요 위험 요인** (자세한 내용은 XAI 분석 탭)")
        for r in explanation["rejection_reasons"][:3]:
            st.markdown(f"- {r['explanation']}")
    if not approved and st.session_state.get("recourse"):
        recourse_section(st.session_state["recourse"])


# ---------------------------------------------------------------------------
# 1-1. DiCE 승인 경로 (고객 심사 탭, 거절 고객). 기간은 api.recourse_default_horizon 으로 고정
# ---------------------------------------------------------------------------
RECOURSE = config["explainer"]["recourse"]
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
        f"계산 {rec['elapsed_seconds']:.2f}초 · ✅ 실제 데이터 (배포 모델 {rec['model_version']})"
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
            "(주황 = 높음, 파랑 = 낮음). ✅ 실제 데이터 · reports/figures/13_shap_summary_ko.png"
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
                "고객 심사 탭에서 심사를 실행하면 "
                "개별 고객의 Waterfall Plot 과 거절 사유가 표시됩니다."
            )
            return
        chart(waterfall(exp), height=420)
        st.caption(
            f"기준값 {exp['base_value']:.3f} + SHAP 합 = 최종 log-odds → 부도 확률 "
            f"{exp['default_probability'] * 100:.2f}% · 실제 데이터 (배포 모델)"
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
# 2-1. 승인 경로 (test 세트 거절자 전체, 미리 계산)
# ---------------------------------------------------------------------------
def tab_recourse() -> None:
    s = fetch("recourse_summary")
    rows = s["horizons"]
    st.markdown(
        f"배포 모델이 test 세트에서 거절한 신청자 **{rows[0]['rejected']:,}명** 에게 DiCE 로 "
        f"경로를 찾았습니다. 경로 = 바꿀 수 있는 변수 {s['max_changed_features']}개 이하를 기간 "
        f"안에 바꿔 {s['target_score']}점에 닿는 방법. 개별 고객의 경로는 고객 심사 탭에서 찾을 수 "
        "있습니다."
    )
    if s["model_match"] is False:
        st.warning("거절자 수가 지금 배포 모델과 다릅니다. 경로를 다시 계산해야 합니다.")

    horizons = [r["horizon_months"] for r in rows]
    pick = s["default_horizon"] if s["default_horizon"] in horizons else horizons[-1]
    r = rows[horizons.index(pick)]
    st.markdown(f"**적용 기간: {pick}개월** (고객 심사 탭의 경로도 이 기간으로 찾습니다)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "경로 커버리지",
        f"{r['dice_coverage'] * 100:.1f}%",
        "목표 충족" if r["meets_target"] else "목표 미달",
        delta_color="normal" if r["meets_target"] else "inverse",
        border=True,
        help=f"거절자 중 경로가 있는 비율, 목표 {s['coverage_target'] * 100:.0f}% 이상",
    )
    m2.metric("씬파일러", f"{(r['dice_coverage_thin'] or 0) * 100:.1f}%", border=True)
    m3.metric("그 외", f"{(r['dice_coverage_not_thin'] or 0) * 100:.1f}%", border=True)
    m4.metric(
        "경로 기간 중앙값",
        f"{r['median_months']:g}개월" if r["median_months"] else "-",
        border=True,
    )

    approval = s.get("approval")
    if approval:
        o = approval["overall"]
        st.markdown(f"**경로를 따랐을 때 승인 가능성** ({approval['horizon_months']}개월 경로)")
        st.warning(
            f"경로가 있어도 승인이 보장되지는 않습니다. 평가 모델을 조금씩 다른 데이터로 "
            f"{approval['models']}번 다시 만들어 {approval['paths']:,}개 경로를 확인해 보면, "
            f"평균 {o['approval_rate'] * 100:.1f}% 에서 승인이 유지되고, "
            f"{approval['models']}번 모두 승인된 경로는 {o['approved_by_all_models'] * 100:.1f}% "
            "입니다. 경로 점수가 승인 기준에 가까울수록 승인 가능성이 낮습니다."
        )
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "경로 점수": f"{b['min_score']}~{b['max_score']}점",
                        "경로 수": f"{b['paths']:,}",
                        "승인 가능성": f"{b['approval_rate'] * 100:.1f}%",
                        f"{approval['models']}번 모두 승인": (
                            f"{b['approved_by_all_models'] * 100:.1f}%"
                        ),
                    }
                    for b in approval["bins"]
                ]
            ),
            hide_index=True,
            width="stretch",
        )

    st.markdown("**기간별 비교** (참고)")
    x = [f"{r['horizon_months']}개월" for r in rows]
    fig = go.Figure()
    for key, name, color in (
        ("dice_coverage", "전체", SERIES[0]),
        ("dice_coverage_thin", "씬파일러", SERIES[1]),
        ("dice_coverage_not_thin", "그 외", NEUTRAL),
    ):
        values = [h[key] for h in rows]
        fig.add_bar(
            name=name,
            x=x,
            y=values,
            marker_color=color,
            # 적용 기간만 진하게, 나머지는 흐리게
            marker_opacity=[1.0 if h == pick else 0.45 for h in horizons],
            # 숫자는 전체 막대에만 (씬파일러·그 외는 마우스를 올리면 보인다)
            text=[f"{v * 100:.1f}%" for v in values] if key == "dice_coverage" else None,
            textposition="outside",
            hovertemplate="%{x} " + name + ": %{y:.1%}<extra></extra>",
        )
    fig.add_hline(
        y=s["coverage_target"],
        line_dash="dash",
        line_color=RISK_UP,
        annotation_text=f"목표 {s['coverage_target'] * 100:.0f}%",
        annotation_position="top left",
    )
    fig.update_layout(
        title="기간별 경로 커버리지 (거절자 중 경로가 있는 비율)",
        barmode="group",
        yaxis={"range": [0, 1.08], "tickformat": ".0%"},
    )
    chart(fig, height=360)

    table = pd.DataFrame(
        [
            {
                "기간": f"{h['horizon_months']}개월"
                + (" (적용)" if h["horizon_months"] == pick else ""),
                "커버리지": f"{h['dice_coverage'] * 100:.1f}%",
                "씬파일러": f"{(h['dice_coverage_thin'] or 0) * 100:.1f}%",
                "그 외": f"{(h['dice_coverage_not_thin'] or 0) * 100:.1f}%",
                "상한 (코너)": f"{h['corner_bound'] * 100:.1f}%",
                "경로 기간 중앙값": f"{h['median_months']:g}개월" if h["median_months"] else "-",
                "목표 충족": "예" if h["meets_target"] else "아니오",
            }
            for h in rows
        ]
    )
    st.dataframe(table, hide_index=True, width="stretch")

    left, right = st.columns(2)
    with left:
        top = list(reversed(r["top_paths"]))
        fig = go.Figure(
            go.Bar(
                x=[p["count"] for p in top],
                y=[" + ".join(short(lb) for lb in p["labels"]) for p in top],
                orientation="h",
                marker_color=SERIES[0],
            )
        )
        fig.update_layout(title=f"많이 쓰인 경로 Top {len(top)} ({pick}개월)", xaxis_title="건수")
        chart(fig, height=320)
    with right:
        need = r["vars_needed"]
        fig = go.Figure(
            go.Bar(
                x=[f"{k}개" for k in need],
                y=list(need.values()),
                marker_color=SERIES[1],
                text=list(need.values()),
                textposition="outside",
            )
        )
        fig.update_layout(title=f"경로가 바꾸는 변수 수 ({pick}개월)", yaxis_title="건수")
        chart(fig, height=320)
    source_caption(s["is_dummy"], s["source"], s["note"])


# ---------------------------------------------------------------------------
# 2-2. 승인 후 관리 (소액 한도, B-score 재평가, 개선 안내; 미리 계산)
# ---------------------------------------------------------------------------
TIER_COLORS = {"standard": RISK_DOWN, "small": "#f9a825", "declined": RISK_UP}
LOG_TICKS = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]


def manwon(value: float) -> str:
    """금액 (만 원 단위) 표시."""
    return f"{value:,.0f}만 원"


def pct(value: float | None, digits: int = 1) -> str:
    return "-" if value is None else f"{value * 100:.{digits}f}%"


def tab_lifecycle() -> None:
    s = fetch("lifecycle_summary")
    lim, rates = s["limits"], s["annual_rates"]
    main = s["main_scenario"]
    spec = next(x for x in s["scenarios"] if x["scenario"] == main)
    st.markdown(
        "은행 대출은 한 번 빌려주면 조건을 바꾸기 어렵지만, 카드사는 한도를 작게 시작해 "
        "이용 기록을 보며 늘리거나 줄입니다. 이 탭은 그 방식을 붙인 결과입니다. 승인선 바로 위 "
        f"고객을 소액 한도로 승인하고, 승인 후 {s['bscore']['observation_months']}개월 이용 "
        "기록으로 다시 평가해 한도를 조정하며, 이유와 개선 방법을 안내합니다."
    )
    st.info(
        "승인 후 이용 기록과 대안 데이터는 실제 카드 데이터 구조에 맞춘 **시뮬레이션** 이고, 한도, "
        "금리, 회수율은 설명을 위한 **가정값** 입니다. 점수 구간별 실제 부도율은 실제 데이터 "
        f"(test 세트 {s['rows']:,}명) 입니다. {config['project']['disclaimer']}"
    )
    if s["model_match"] is False:
        st.warning(
            f"요약을 계산한 모델 ({s['model_version']}) 이 지금 배포 모델과 다릅니다. "
            "python -m src.lifecycle 을 다시 실행해야 합니다."
        )

    # ① 한도 구간과 승인율 -------------------------------------------------
    st.subheader("① 점수에 따라 한도를 나눕니다")
    st.markdown(
        f"- **{spec['standard_min_score']}점 이상**: 일반 한도 {manwon(lim['standard'])} "
        f"(연 {rates['standard'] * 100:g}%)\n"
        f"- **{spec['small_min_score']}~{spec['standard_min_score'] - 1}점**: 소액 한도 "
        f"{manwon(lim['small'])} (연 {rates['small'] * 100:g}%). 승인선 바로 위라 위험을 가늠하기 "
        "어려운 고객입니다.\n"
        f"- **{spec['small_min_score']}점 미만**: 거절 (승인 경로 탭에서 승인까지 가는 방법을 "
        "안내합니다)"
    )
    m1, m2, m3, m4 = st.columns(4)
    small = next(t for t in spec["tiers"] if t["tier"] == "small")
    m1.metric("승인율 (전체)", pct(spec["approval_rate"]), border=True)
    m2.metric("승인율 (씬파일러)", pct(spec["approval_rate_thin"]), border=True,
              help="금융 거래 기록이 적은 고객 (대출·신용한도 2개 이하, 부동산 담보대출 없음)")
    m3.metric("소액 한도 고객", f"{small['rows']:,}명", border=True,
              help=f"test 세트 신청자의 {pct(small['share'])}")
    m4.metric("소액 한도 실제 부도율", pct(small["default_rate"]), border=True,
              help="실제 데이터의 부도율 (2년 안에 90일 이상 연체)")

    fig = go.Figure()
    names = [f"{x['label']}<br>({x['small_min_score']}점부터 승인)" for x in s["scenarios"]]
    for i, tier in enumerate(("standard", "small", "declined")):
        rows = [next(t for t in x["tiers"] if t["tier"] == tier) for x in s["scenarios"]]
        fig.add_bar(
            name=rows[0]["label"],
            y=names,
            x=[t["share"] for t in rows],
            orientation="h",
            marker_color=TIER_COLORS[tier],
            text=[f"{t['label']} {pct(t['share'])}" for t in rows],
            textposition="inside",
            insidetextanchor="middle",
            customdata=[[t["rows"], t["default_rate"]] for t in rows],
            hovertemplate="%{y}: %{x:.1%} (%{customdata[0]:,}명)<br>"
            "실제 부도율 %{customdata[1]:.1%}<extra>" + rows[0]["label"] + "</extra>",
            legendrank=i,
        )
    fig.update_layout(
        title="시나리오별 신청자 구성 (test 세트)",
        barmode="stack",
        xaxis={"tickformat": ".0%", "range": [0, 1]},
        yaxis={"autorange": "reversed"},
        legend={"orientation": "h", "y": -0.2, "traceorder": "normal"},
    )
    chart(fig, height=260)
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "시나리오": x["label"],
                    "소액 한도 구간": f"{x['small_min_score']}~{x['standard_min_score'] - 1}점",
                    **{
                        f"{t['label']} (명 / 실제 부도율)": (
                            f"{t['rows']:,} / {pct(t['default_rate'])}"
                        )
                        for t in x["tiers"]
                    },
                    "승인율 (전체 / 씬파일러 / 그 외)": (
                        f"{pct(x['approval_rate'])} / {pct(x['approval_rate_thin'])} / "
                        f"{pct(x['approval_rate_not_thin'])}"
                    ),
                }
                for x in s["scenarios"]
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "기본 시나리오는 명세의 승인 규칙 (475점 이상 승인) 을 그대로 두고, 승인 고객 중 "
        "475~529점에게 일반 한도 대신 소액 한도를 줍니다. 확장 시나리오는 비교용으로 455점부터 "
        "소액 한도로 승인합니다."
    )

    # ② 손익분기 금리 ------------------------------------------------------
    st.subheader("② 금리로 감당할 수 있는 위험인가요?")
    cap = s["rate_cap"]
    st.markdown(
        "**손익분기 금리** 는 돈을 갚은 고객에게 받는 이자로 부도 고객의 손실을 겨우 메우는 최소 "
        "연 금리입니다. 점수 구간별 실제 부도율로, 회수율과 한도 사용률을 바꿔 가며 "
        f"{s['break_even'][0]['assumptions']}가지 가정으로 계산했습니다. 자금 조달 비용과 운영비는 "
        "빠져 있어 실제로 필요한 금리는 이보다 높습니다."
    )
    bands = s["break_even"]
    labels = [
        f"{b['label']} ({b['score_min']}점 이상)" if b["score_max"] >= 1000
        else f"{b['label']} ({b['score_max'] + 1}점 미만)" if b["score_min"] == 0
        else f"{b['label']} ({b['score_min']}~{b['score_max']}점)"
        for b in bands
    ]
    fig = go.Figure(
        go.Bar(
            y=labels,
            x=[b["rate_max"] - b["rate_min"] for b in bands],
            base=[b["rate_min"] for b in bands],
            orientation="h",
            marker_color=[RISK_DOWN if b["assumptions_within_cap"] == b["assumptions"]
                          else "#f9a825" if b["assumptions_within_cap"] else RISK_UP
                          for b in bands],
            text=[f"{pct(b['rate_min'])} ~ {pct(b['rate_max'])}" for b in bands],
            textposition="outside",
            customdata=[[b["default_rate"], b["accounts"]] for b in bands],
            hovertemplate="%{y}<br>실제 부도율 %{customdata[0]:.1%} (%{customdata[1]:,}명)"
            "<extra></extra>",
        )
    )
    fig.add_vline(x=cap, line_dash="dash", line_color=RISK_UP)
    # log axis: annotation x is given in log10 units
    fig.add_annotation(x=math.log10(cap), y=1, yref="paper", yanchor="bottom", showarrow=False,
                       text=f"법정 최고금리 {cap * 100:g}%", font={"color": RISK_UP})
    low = min(b["rate_min"] for b in bands)
    high = max(b["rate_max"] for b in bands)
    fig.update_layout(
        title="점수 구간별 손익분기 금리 (가정에 따른 범위)",
        xaxis={
            "type": "log",
            "title": "연 금리 (로그 눈금)",
            "range": [math.log10(low / 2), math.log10(high * 4)],
            "tickvals": LOG_TICKS,
            "ticktext": [f"{t * 100:g}%" for t in LOG_TICKS],
        },
        yaxis={"autorange": "reversed"},
    )
    chart(fig, height=300)
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "점수 구간": lb,
                    "고객 수": f"{b['accounts']:,}",
                    "실제 부도율": pct(b["default_rate"]),
                    "손익분기 금리": f"{pct(b['rate_min'])} ~ {pct(b['rate_max'])}",
                    f"{cap * 100:g}% 이내인 가정": (
                        f"{b['assumptions_within_cap']} / {b['assumptions']}"
                    ),
                }
                for lb, b in zip(labels, bands, strict=True)
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    hopeless = [lb for lb, b in zip(labels, bands, strict=True) if not b["assumptions_within_cap"]]
    if hopeless:
        st.caption(
            f"{', '.join(hopeless)} 은 어떤 가정으로도 법정 최고금리 안에서 손실을 메울 수 "
            "없습니다. 거절을 '합법적인 금리로 감당할 수 없는 위험' 으로 설명할 수 있습니다. "
            "소액 구간은 금리로 감당할 수 있지만 여유가 적어, 작게 시작해 관리하는 이유가 됩니다."
        )

    # ③ A-score vs B-score -------------------------------------------------
    b = s["bscore"]
    months = b["observation_months"]
    st.subheader(f"③ {months}개월 이용 기록이 더해지면 위험을 더 잘 가려냅니다")
    st.markdown(
        "**AUC** 는 부도 고객과 정상 고객을 얼마나 잘 구분하는지를 나타냅니다 (0.5 = 동전 던지기, "
        "1 = 완벽). **A-score** 는 신청할 때의 점수, **B-score** 는 여기에 승인 후 "
        f"{months}개월 동안의 상환·한도 사용·통신비·공과금 납부 기록을 더해 다시 매긴 점수입니다."
    )
    main_band = next(x for x in b["small_tier"] if x["scenario"] == main)
    c1, c2, c3 = st.columns(3)
    c1.metric(
        f"소액 구간 ({main_band['score_min']}~{main_band['score_max']}점) A-score",
        f"{main_band['ascore_auc']:.3f}",
        border=True,
        help="승인선 바로 위 고객끼리는 신청 정보만으로 거의 구분하지 못합니다",
    )
    c2.metric(
        "같은 구간 B-score",
        f"{main_band['bscore_auc']:.3f}",
        f"{main_band['bscore_auc'] - main_band['ascore_auc']:+.3f}",
        border=True,
    )
    c3.metric(
        "대상 고객 (그중 부도)",
        f"{main_band['accounts']:,}명 ({main_band['defaults']:,}명)",
        border=True,
    )
    groups = [("승인 고객 전체", b["approved_ascore_auc"], b["approved_bscore_auc"])] + [
        (f"소액 구간<br>{x['score_min']}~{x['score_max']}점", x["ascore_auc"], x["bscore_auc"])
        for x in b["small_tier"]
    ]
    fig = go.Figure()
    for idx, (name, color) in enumerate((("A-score (신청 시점)", SERIES[0]),
                                          ("B-score (+ 이용 기록)", SERIES[1]))):
        values = [g[idx + 1] for g in groups]
        fig.add_bar(name=name, x=[g[0] for g in groups], y=values, marker_color=color,
                    text=[f"{v:.3f}" for v in values], textposition="outside")
    fig.add_hline(y=0.5, line_dash="dot", line_color=NEUTRAL)
    fig.update_layout(title="A-score와 B-score의 구분력 (AUC)", barmode="group",
                      yaxis={"range": [0.4, 1.0], "title": "AUC (점선 0.5 = 동전 던지기)"},
                      legend={"orientation": "h", "y": -0.2})
    chart(fig, height=340)
    with st.expander("B-score가 보는 기록 (영향이 큰 순서)"):
        inputs = list(reversed(b["inputs"]))
        fig = go.Figure(
            go.Bar(
                x=[i["coefficient"] for i in inputs],
                y=[i["label"] for i in inputs],
                orientation="h",
                marker_color=SERIES[0],
                text=[f"{i['coefficient']:.2f}" for i in inputs],
                textposition="outside",
            )
        )
        fig.update_layout(title="표준화 계수 (클수록 위험을 많이 올림)", xaxis_title="계수")
        chart(fig, height=360)
        st.caption(
            f"승인 고객 {b['accounts']:,}명 (부도 {b['defaults']:,}명) 으로 학습한 로지스틱 회귀. "
            "모든 기록은 '값이 클수록 위험' 방향이고 계수는 0 이상입니다."
        )

    # ④ 12개월 차 조치 ----------------------------------------------------
    st.subheader(f"④ {months}개월 차에 한도를 조정합니다")
    rule_text = {
        "increase": lambda r: f"소액 한도는 {manwon(lim['small'])} → {manwon(lim['step_up'])} 으로 "
        "**단계적 증액**, 일반 한도는 유지",
        "keep": lambda r: "**유지**",
        "decrease": lambda r: f"한도 {(1 - r['multiplier']) * 100:g}% **감액** (쓰고 있는 잔액 "
        "아래로는 줄이지 않음)",
        "suspend": lambda r: "**이용 정지** (새로 쓰지 못하고 한도를 쓰고 있는 잔액까지 줄임)",
    }
    by_action: dict[str, list[dict]] = {}
    for r in s["action_rules"]:
        by_action.setdefault(r["action"], []).append(r)
    cutoffs = sorted(r["min_score"] for r in s["action_rules"])

    def score_range(rs: list[dict]) -> str:
        lo = min(r["min_score"] for r in rs)
        above = [c for c in cutoffs if c > max(r["min_score"] for r in rs)]
        if not above:
            return f"{lo}점 이상"
        if lo == cutoffs[0]:
            return f"{above[0]}점 미만"
        return f"{lo}~{above[0] - 1}점"

    st.markdown(
        "\n".join(
            f"- B-score {'·'.join(r['grade'] for r in rs)}등급 ({score_range(rs)}): "
            f"{rule_text[action](rs[0])}"
            for action, rs in by_action.items()
        )
    )
    scenario_names = {x["scenario"]: x["label"] for x in s["scenarios"]}
    pick = st.radio(
        "시나리오",
        list(s["actions"]),
        index=list(s["actions"]).index(main),
        format_func=lambda k: scenario_names.get(k, k),
        horizontal=True,
        key="lifecycle_action_scenario",
    )
    actions = s["actions"][pick]
    standard_rate = next(
        t["default_rate"]
        for x in s["scenarios"] if x["scenario"] == pick
        for t in x["tiers"] if t["tier"] == "standard"
    )
    left, right = st.columns([3, 2])
    with left:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "조치": a["label"],
                        "계좌 수": f"{a['accounts']:,}",
                        "이후 부도율": pct(a["default_rate"]),
                        "소액 한도 (계좌 / 부도율)": (
                            f"{a['small_accounts']:,} / {pct(a['small_default_rate'])}"
                        ),
                        "소액 한도 씬파일러 (계좌 / 부도율)": (
                            f"{a['small_thin_accounts']:,} / {pct(a['small_thin_default_rate'])}"
                        ),
                    }
                    for a in actions
                ]
            ),
            hide_index=True,
            width="stretch",
        )
        step = next(a for a in actions if a["action"] == "increase")
        st.caption(
            f"단계적 증액을 받은 소액 고객의 이후 부도율 ({pct(step['default_rate'])}) 은 "
            f"처음부터 일반 한도를 받은 고객 ({pct(standard_rate, 2)}) 보다 높습니다. "
            f"{months}개월 기록만으로 '일반 고객만큼 안전하다' 고 보증할 수 없어, 일반 한도로 바로 "
            "올리지 않고 한 단계만 올립니다."
        )
    with right:
        colors = {"increase": SERIES[0], "keep": RISK_DOWN, "decrease": "#f9a825",
                  "suspend": RISK_UP}
        fig = go.Figure(
            go.Bar(
                x=[a["label"] for a in actions],
                y=[a["default_rate"] or 0 for a in actions],
                marker_color=[colors[a["action"]] for a in actions],
                text=[pct(a["default_rate"]) for a in actions],
                textposition="outside",
            )
        )
        fig.add_hline(y=standard_rate, line_dash="dash", line_color=NEUTRAL)
        fig.update_layout(
            title=f"조치별 이후 부도율 (점선 = 일반 한도 고객 {pct(standard_rate, 2)})",
            yaxis={"tickformat": ".0%"},
        )
        chart(fig, height=320)

    # ⑤ 사유와 개선 안내 --------------------------------------------------
    g = s["guidance"]
    h1, h2 = g["horizons_months"][:2]
    st.subheader("⑤ 이유를 설명하고 개선 방법을 안내합니다")
    st.markdown(
        "소액 한도 고객과 감액·정지된 일반 한도 고객에게, 점수를 가장 많이 낮춘 이용 기록 "
        f"(사유) 과 다음 재평가에서 증액 ({g['target_scores']['increase']}점) 또는 회복 "
        f"({g['target_scores']['restore']}점) 기준에 닿는 방법을 안내합니다. 안내는 '앞으로 "
        f"{h1}개월 (안 되면 {h2}개월) 동안 상환금과 통신비·공과금을 제때 내고, 한도 사용 잔액을 "
        "얼마 이하로 유지하기' 입니다. 평가 모델을 다시 만들어도 결과가 바뀌지 않도록 기준보다 "
        f"{g['margin']}점 여유를 두었습니다."
    )
    rows = g["rows"]
    show = [r for r in rows if r["subgroup"] in ("all", "thin_filers")]
    fig = go.Figure()
    y = [f"{r['group_label']}" + ("" if r["subgroup"] == "all" else f" · {r['subgroup_label']}")
         for r in show]
    for key, name, color in (
        ("within_6m", f"{h1}개월 안", RISK_DOWN),
        ("within_12m", f"{h2}개월 안", "#f9a825"),
        ("not_achievable", f"{h2}개월 안에 어려움", RISK_UP),
    ):
        fig.add_bar(name=name, y=y, x=[r[key] for r in show], orientation="h",
                    marker_color=color, text=[pct(r[key]) for r in show],
                    textposition="inside", insidetextanchor="middle")
    fig.add_scatter(
        name=f"통신비·공과금 정시 납부 없이 {h1}개월 안",
        y=y,
        x=[r["within_6m_without_bill_payments"] for r in show],
        mode="markers",
        marker={"symbol": "line-ns-open", "size": 22, "color": "#263238", "line": {"width": 3}},
        hovertemplate="%{y}: %{x:.1%}<extra>정시 납부 없이</extra>",
    )
    fig.update_layout(title="개선 경로에 닿는 시점", barmode="stack",
                      xaxis={"tickformat": ".0%", "range": [0, 1]},
                      yaxis={"autorange": "reversed"},
                      legend={"orientation": "h", "y": -0.25, "traceorder": "normal"})
    chart(fig, height=320)
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "대상": r["group_label"],
                    "구분": r["subgroup_label"],
                    "고객 수": f"{r['accounts']:,}",
                    f"{h1}개월 안": pct(r["within_6m"]),
                    f"{h2}개월 안 (누적)": pct(1 - r["not_achievable"]),
                    "어려움": pct(r["not_achievable"]),
                    "필요 사용 잔액 (중앙값)": manwon(r["median_required_amount"]),
                    f"통신비·공과금 정시 납부 없이 {h1}개월 안": (
                        pct(r["within_6m_without_bill_payments"])
                    ),
                }
                for r in rows
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    st.warning(
        "통신비·공과금 정시 납부가 도달 여부를 크게 바꾸는 것은 시뮬레이션 데이터와 모델의 "
        "성질이고, 실제 효과의 근거는 아닙니다. 마지막 열 (이 행동 없이도 도달하는 비율) 을 "
        "보수적인 기준으로 보십시오. 안내를 따른 고객의 실제 결과는 기록이 없어 검증할 수 "
        "없습니다."
    )
    st.markdown("**안내 예시** (고객에게는 점수나 모델을 말하지 않고 행동과 금액만 안내합니다)")
    picked, seen = [], set()
    for e in g["examples"]:
        key = (e["group"], e["kind"])
        if key not in seen:
            seen.add(key)
            picked.append(e)
    action_label = {r["action"]: r["label"] for r in s["action_rules"]}
    cols = st.columns(2)
    for i, e in enumerate(picked):
        with cols[i % 2], st.container(border=True):
            who = "소액 한도 고객" if e["group"] == "small_tier" else "감액·정지된 일반 한도 고객"
            verdict = action_label.get(e["action"], e["action"])
            st.caption(f"{who} · {months}개월 차 판정: {verdict}")
            st.markdown(f"**사유**: {e['reasons_ko'].replace('; ', ', ')}")
            st.markdown(f"**안내**: {e['message_ko']}")

    gf = g["fairness"]
    if gf:
        limit = s["fairness"]["equalized_odds_max_diff"]
        st.markdown(f"**집단별 {h1}개월 안 도달 비율** (소액 한도 고객, 기본 시드)")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "구분": f["attribute_label"],
                        "집단별 비율": ", ".join(
                            f"{x['label']} {pct(x['rate'])}" for x in f["groups"]
                        ),
                        "DI (최소/최대)": f"{f['di_ratio']:.3f}",
                        "갚은 고객 쪽 차이": f"{f['tpr_diff']:.3f}",
                        "부도 고객 쪽 차이": f"{f['fpr_diff']:.3f}",
                        "판정": "통과" if f["di_pass"] and f["eo_pass"]
                        else "DI 통과, EO 기준 초과" if f["di_pass"] else "기준 위반",
                    }
                    for f in gf.values()
                ]
            ),
            hide_index=True,
            width="stretch",
        )
        failed = [f for f in gf.values() if not f["eo_pass"]]
        if failed:
            counts = [
                round(x["n"] * x["default_rate"]) for f in failed for x in f["groups"]
            ]
            st.caption(
                f"{', '.join(f['attribute_label'] for f in failed)} 의 부도 고객 쪽 차이가 기준 "
                f"{limit} 을 넘지만, 집단당 부도자가 {min(counts)}~{max(counts)}명뿐이라 우연히 "
                "생길 수 있는 크기입니다 (아래 ⑥ 의 무작위 기준선 참고). 갚은 고객 쪽 차이는 "
                "작습니다."
            )

    # ⑥ 공정성 (시드 20개) -------------------------------------------------
    fair = s["fairness"]
    limit = fair["equalized_odds_max_diff"]
    lo, hi = fair["di_ratio_bounds"]
    st.subheader("⑥ 성별·연령대에 따라 다르게 작동하지 않는지 점검합니다")
    st.markdown(
        "유리한 결과 두 가지를 봅니다: 한도가 깎이지 않음 (승인 고객 전체), 단계적 증액 (소액 한도 "
        "고객). 시뮬레이션은 무작위 값을 쓰므로 한 번만 돌리면 우연히 좋거나 나쁘게 나올 수 "
        f"있어, **{fair['seeds']}번** 반복했습니다. 그리고 집단 표시를 무작위로 섞은 경우 "
        f"(실제로는 차이가 없는 경우, {fair['baseline_runs']:,}번) 에 나오는 차이와 비교합니다."
    )
    st.caption(
        f"**결과 차이 (EO)**: 실제로 갚은 고객끼리, 부도 낸 고객끼리 비교했을 때 집단 간 유리한 "
        f"결과 비율의 최대 차이 (기준 {limit} 이하). **DI**: 집단별 유리한 결과 비율의 최소/최대 "
        f"(기준 {lo}~{hi})."
    )
    fr = fair["rows"]
    x = [f"{r['outcome_label'].split(' (')[0]}<br>{r['attribute_label']}" for r in fr]
    fig = go.Figure()
    fig.add_bar(
        name=f"실제 ({fair['seeds']}번 평균, 막대 = 최소~최대)",
        x=x,
        y=[r["eo_gap_mean"] for r in fr],
        marker_color=SERIES[0],
        error_y={
            "type": "data",
            "symmetric": False,
            "array": [r["eo_gap_max"] - r["eo_gap_mean"] for r in fr],
            "arrayminus": [r["eo_gap_mean"] - r["eo_gap_min"] for r in fr],
        },
        text=[f"{r['eo_gap_mean']:.3f}" for r in fr],
        textposition="inside",
    )
    fig.add_bar(
        name="무작위로 섞었을 때 평균",
        x=x,
        y=[r["baseline_eo_gap_mean"] for r in fr],
        marker_color=NEUTRAL,
        text=[f"{r['baseline_eo_gap_mean']:.3f}" for r in fr],
        textposition="inside",
    )
    fig.add_hline(y=limit, line_dash="dash", line_color=RISK_UP,
                  annotation_text=f"기준 {limit}", annotation_position="top left")
    top = max(max(r["eo_gap_max"], r["baseline_eo_gap_mean"]) for r in fr)
    fig.update_layout(title="결과 차이 (EO): 실제 vs 무작위 기준선", barmode="group",
                      yaxis={"range": [0, max(top, limit) * 1.12]},
                      legend={"orientation": "h", "y": -0.25})
    chart(fig, height=360)
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "유리한 결과": r["outcome_label"],
                    "구분": r["attribute_label"],
                    "집단별 부도자 수": ", ".join(
                        f"{k} {v}" for k, v in r["defaulters_per_group"].items()
                    ),
                    "기본 시드 하나": f"{r['default_seed_eo_gap']:.3f}",
                    f"실제 {fair['seeds']}번: EO 평균 / 기준 초과": (
                        f"{r['eo_gap_mean']:.3f} / {pct(r['eo_fail_share'], 0)}"
                    ),
                    "무작위: EO 평균 / 기준 초과": (
                        f"{r['baseline_eo_gap_mean']:.3f} / "
                        f"{pct(r['baseline_share_above_limit'], 0)}"
                    ),
                    "갚은 고객 쪽 차이 (평균)": f"{r['tpr_diff_mean']:.3f}",
                    "DI 최소": f"{r['di_min']:.3f}",
                }
                for r in fr
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    di_ok = all(r["di_fail_share"] == 0 for r in fr)
    near_noise = all(r["eo_gap_mean"] <= r["baseline_eo_gap_p95"] for r in fr)
    smallest = min(v for r in fr for v in r["defaulters_per_group"].values())
    largest = max(v for r in fr for v in r["defaulters_per_group"].values())
    verdict = [
        "DI 는 모든 경우 기준을 통과했습니다." if di_ok
        else "DI 가 기준을 벗어난 경우가 있습니다.",
        "실제 차이는 무작위로 섞었을 때 나오는 범위 안에 있어, 표본이 작아서 생긴 차이로 봅니다."
        if near_noise else "일부 차이는 무작위 기준선보다 커서 따로 살펴봐야 합니다.",
        f"다만 집단당 부도자가 {smallest}~{largest}명이라 '공정하다' 고 단정할 수는 없고, "
        "실제 운영에서는 부도자가 쌓인 뒤 다시 점검해야 합니다.",
    ]
    st.info(" ".join(verdict))
    source_caption(s["is_dummy"], s["source"], s["note"])


# ---------------------------------------------------------------------------
# 3. 공정성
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
            f"`{served}` 의 test 세트 결과입니다. 위 공정성 지표와 고객 심사, 모델 성능 탭도 "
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
# 4. 모델 성능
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
# 5. 통계 검증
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


TABS = {
    "고객 심사": tab_review,
    "XAI 분석": tab_xai,
    "승인 경로": tab_recourse,
    "승인 후 관리": tab_lifecycle,
    "공정성": tab_fairness,
    "모델 성능": tab_performance,
    "통계 검증": tab_statistics,
}

for tab, render in zip(st.tabs(list(TABS)), TABS.values(), strict=True):
    with tab:
        try:
            render()
        except (ApiError, requests.RequestException) as exc:
            st.error(f"API 호출에 실패했습니다: {exc}")
