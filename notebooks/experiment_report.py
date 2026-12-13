"""Experiment report (checklist item 27): summary figures 16 to 19 and the HTML printed to PDF.

The report text is docs/experiment_report_{ko,en}.md. A line `<!-- include reports/x.md -->`
there pulls in that report as a chapter: its title line and its disclaimer quote are dropped and
links to repo files become GitHub links. Text before the first `# ` heading is the cover page.
Educational use only.

1. Figures and HTML (dev container; Korean figures need a font passed in, as for
   src.explainer.global_shap):
       docker compose --profile dev run --rm -T \
         -v C:/Windows/Fonts/NanumGothic.ttf:/fonts/ko.ttf:ro -e KO_FONT_PATH=/fonts/ko.ttf \
         dev python notebooks/experiment_report.py
2. PDF (host, Chrome or Edge), one call per language (EN: experiment_report_en.pdf from _en.html):
       chrome --headless --no-pdf-header-footer --generate-pdf-document-outline \
         --print-to-pdf=docs/experiment_report.pdf docs/experiment_report_ko.html
3. Page numbers in the contents: rebuild the HTML with the chapter pages read from the PDF
   outline of step 2, then print again (the contents page keeps its size, so pages do not move):
       docker compose --profile dev run --rm -T dev python notebooks/experiment_report.py \
         --skip-figures --toc-from-pdf

Writes reports/figures/{16_test_curves,17_recourse_coverage,18_fairness_age,19_bscore}_{ko,en}.png
and docs/experiment_report_{ko,en}.html (not committed; the PDFs are).
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks"))

import matplotlib.pyplot as plt  # noqa: E402
import mistune  # noqa: E402
import numpy as np  # noqa: E402
from eda import BLUE, GRAY_BAR, INK_2, MUTED, ORANGE, save, set_style  # noqa: E402

DOCS = ROOT / "docs"
REPO_URL = "https://github.com/20211557/XAI_ACSS/blob/main/"
DISCLAIMER_WORDS = ("교육용", "교육 목적", "Educational use only", "educational purposes")
PDF_NAMES = {"ko": "experiment_report.pdf", "en": "experiment_report_en.pdf"}
# Team roster spelling in README.md; the stage reports use the old one
NAME_FIXES = {"체민규": "채민규"}
AQUA = "#1baf7a"  # categorical slot 3, as in notebooks/model_report.py

TXT = {
    "ko": {
        "curves_title": "테스트 세트 ROC와 PR 곡선 (배포 모델 v2.0, 22,500명)",
        "roc": "ROC (AUC {auc:.3f})", "pr": "정밀도-재현율 (AP {ap:.3f})",
        "fpr": "정상 고객 중 거절 비율 (FPR)", "tpr": "부도자 중 거절 비율 (TPR)",
        "recall": "재현율 (부도자 중 거절)", "precision": "정밀도 (거절 중 부도)",
        "cutoff": "승인선 475점", "chance": "무작위", "base": "부도율 {r:.1%}",
        "curves_note": "양성 = 부도 = 거절. 점수가 낮을수록 위험하다고 보고 기준점을 바꿔 그렸다.",
        "rec_title": "DiCE 승인 경로 커버리지: 기간이 길수록 더 많은 거절자가 경로를 받는다",
        "horizon": "경로 기간 (개월)", "coverage": "경로를 받은 거절자 (%)",
        "all": "거절자 전체", "thin": "씬파일러", "target": "목표 90%",
        "rec_note": "테스트 세트 거절자 2,953명 (씬파일러 425명), 목표 점수 495, "
                    "바꾸는 변수 3개 이하.",
        "fair_title": "연령대 가중치 재학습 후 연령대 간 승인율 차이가 줄었다 (EO 0.121 → 0.025)",
        "tpr_panel": "정상 상환자 중 승인 비율", "fpr_panel": "부도자 중 승인 비율",
        "before": "v1.0 (완화 전)", "after": "v2.0 (배포, 가중치 재학습)",
        "age": {"20-34": "20~34세", "35-54": "35~54세", "55+": "55세 이상"},
        "rate": "비율 (%)",
        "fair_note": "테스트 세트 22,500명, 승인선 475점. "
                     "EO 격차 = 집단 간 최대 차이 (기준 0.10 이하).",
        "b_title": "회색 지대에서 B-score가 A-score보다 부도자를 더 잘 구분한다",
        "auc_panel": "AUC: A-score → B-score", "act_panel": "12개월 차 조치별 이후 부도율",
        "pops": ["승인 고객 전체", "소액 구간 475~529점", "확장 455~529점"],
        "ascore": "A-score (신청)", "bscore": "B-score (12개월 기록)",
        "acts": ["단계적 증액", "유지", "감액", "정지"],
        "acc_all": "승인 고객 전체", "acc_small": "소액 구간",
        "default": "이후 부도율 (%)",
        "b_note": "이용 기록은 실제 카드 데이터 (UCI Taiwan) 구조에 맞춘 시뮬레이션. "
                  "테스트 세트 5-fold 예측.",
        "toc": "목차", "header": "XAI 기반 대안신용평가 시스템 실험 리포트",
    },
    "en": {
        "curves_title": "Test-set ROC and PR curves (shipped model v2.0, 22,500 applicants)",
        "roc": "ROC (AUC {auc:.3f})", "pr": "Precision-recall (AP {ap:.3f})",
        "fpr": "Repaid applicants rejected (FPR)", "tpr": "Defaulters rejected (TPR)",
        "recall": "Recall (defaulters rejected)",
        "precision": "Precision (defaults among rejected)",
        "cutoff": "Cutoff 475", "chance": "Chance", "base": "Default rate {r:.1%}",
        "curves_note": "Positive = default = reject. Curves sweep the cutoff; "
                       "lower scores are riskier.",
        "rec_title": "DiCE recourse coverage: longer horizons give more rejected applicants a path",
        "horizon": "Path horizon (months)", "coverage": "Rejected applicants with a path (%)",
        "all": "All rejected", "thin": "Thin-filers", "target": "Goal 90%",
        "rec_note": "2,953 rejected test applicants (425 thin-filers), target score 495, "
                    "at most 3 variables changed.",
        "fair_title": "Age-band reweighting narrowed the approval gap between age bands "
                      "(EO 0.121 → 0.025)",
        "tpr_panel": "Approved among repaid", "fpr_panel": "Approved among defaulted",
        "before": "v1.0 (before mitigation)", "after": "v2.0 (shipped, reweighted)",
        "age": {"20-34": "20 to 34", "35-54": "35 to 54", "55+": "55 and over"},
        "rate": "Rate (%)",
        "fair_note": "Test set, 22,500 applicants, cutoff 475. EO gap = largest difference "
                     "between groups (limit 0.10).",
        "b_title": "In the grey zone, the B-score separates defaulters far better than the A-score",
        "auc_panel": "AUC: A-score → B-score", "act_panel": "Later default rate by month-12 action",
        "pops": ["All approved", "Small-line band 475 to 529", "Extended 455 to 529"],
        "ascore": "A-score (application)", "bscore": "B-score (12-month record)",
        "acts": ["Step-up", "Keep", "Decrease", "Suspend"],
        "acc_all": "All approved", "acc_small": "Small-line band",
        "default": "Later default rate (%)",
        "b_note": "Usage records are simulated, with the structure of real card data (UCI Taiwan). "
                  "Out-of-fold test-set predictions.",
        "toc": "Contents", "header": "XAI Alternative Credit Scoring: Experiment Report",
    },
}


def load(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def use_style(lang: str) -> None:
    set_style(lang)
    if lang == "ko":
        from src.explainer.global_shap import korean_font

        plt.rcParams["font.family"] = korean_font()


def title(fig, text: str, note: str) -> None:
    fig.suptitle(text, x=0.01, ha="left", fontsize=12)
    fig.text(0.01, -0.03, note, fontsize=7.5, color=INK_2)
    fig.tight_layout()


def fig_curves(lang: str) -> None:
    T, c = TXT[lang], load("reports/test_curves.json")
    op = c["operating_point"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.plot([0, 1], [0, 1], color=MUTED, lw=0.9, ls="--")
    a1.text(0.62, 0.55, T["chance"], color=MUTED, fontsize=8)
    a1.plot(c["roc"]["fpr"], c["roc"]["tpr"], color=BLUE, lw=2)
    a1.scatter([op["fpr"]], [op["tpr"]], s=60, marker="D", color=ORANGE, zorder=3)
    a1.annotate(f"{T['cutoff']}\nFPR {op['fpr']:.3f}, TPR {op['tpr']:.3f}", (op["fpr"], op["tpr"]),
                xytext=(18, -34), textcoords="offset points", fontsize=8, color=INK_2)
    a1.set(xlabel=T["fpr"], ylabel=T["tpr"], xlim=(0, 1), ylim=(0, 1.01))
    a1.set_title(T["roc"].format(auc=c["auc"]), loc="left")
    base = c["pr"]["baseline"]
    a2.axhline(base, color=MUTED, lw=0.9, ls="--")
    a2.text(0.02, base + 0.02, T["base"].format(r=base), color=MUTED, fontsize=8)
    a2.plot(c["pr"]["recall"], c["pr"]["precision"], color=BLUE, lw=2)
    a2.scatter([op["recall"]], [op["precision"]], s=60, marker="D", color=ORANGE, zorder=3)
    a2.annotate(f"{T['cutoff']}\n{op['recall']:.3f}, {op['precision']:.3f}",
                (op["recall"], op["precision"]), xytext=(-110, -30), textcoords="offset points",
                fontsize=8, color=INK_2)
    a2.set(xlabel=T["recall"], ylabel=T["precision"], xlim=(0, 1), ylim=(0, 1.01))
    a2.set_title(T["pr"].format(ap=c["average_precision"]), loc="left")
    title(fig, T["curves_title"], T["curves_note"])
    save(fig, "16_test_curves", lang)


def fig_recourse(lang: str) -> None:
    T, s = TXT[lang], load("reports/recourse/summary.json")
    hs = sorted(s["horizons"], key=int)
    x = [int(h) for h in hs]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.axhline(90, color=MUTED, lw=0.9, ls="--")
    ax.text(x[0], 90.8, T["target"], color=MUTED, fontsize=8)
    for key, color, label, dy in [("dice_coverage", BLUE, T["all"], 6),
                                  ("dice_coverage_thin", ORANGE, T["thin"], -13)]:
        y = [s["horizons"][h][key] * 100 for h in hs]
        ax.plot(x, y, color=color, lw=2, marker="o", ms=6, label=label)
        # 2 decimals near the goal: 89.98 must not read as 90.0
        for xi, yi in zip(x, y, strict=True):
            ax.annotate(f"{yi:.2f}" if abs(yi - 90) < 0.1 else f"{yi:.1f}", (xi, yi),
                        xytext=(0, dy), textcoords="offset points", ha="center", fontsize=7.5,
                        color=INK_2)
    ax.set(xlabel=T["horizon"], ylabel=T["coverage"], ylim=(60, 95))
    ax.set_xticks(x)
    ax.legend(loc="lower right")
    title(fig, T["rec_title"], T["rec_note"])
    save(fig, "17_recourse_coverage", lang)


def fig_fairness(lang: str) -> None:
    T = TXT[lang]
    before = load("reports/fairness/mitigation.json")["before"]["fairness"]["age_band"]["groups"]
    after = load("reports/fairness/fairness_metrics.json")["age_band"]["groups"]
    bands = list(T["age"])
    x = np.arange(len(bands))
    w = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=False)
    for ax, key, name in [(axes[0], "tpr_approval_if_repaid", T["tpr_panel"]),
                          (axes[1], "fpr_approval_if_defaulted", T["fpr_panel"])]:
        for off, groups, color, label in [(-w / 2 - 0.01, before, GRAY_BAR, T["before"]),
                                          (w / 2 + 0.01, after, BLUE, T["after"])]:
            v = [groups[b][key] * 100 for b in bands]
            ax.bar(x + off, v, w, color=color, label=label)
            for xi, vi in zip(x + off, v, strict=True):
                ax.text(xi, vi + 0.6, f"{vi:.1f}", ha="center", fontsize=7.5, color=INK_2)
        ax.set_xticks(x, [T["age"][b] for b in bands])
        ax.set_title(name, loc="left")
        ax.set_ylabel(T["rate"])
    axes[0].set_ylim(80, 100)
    axes[1].set_ylim(0, 32)
    axes[1].legend(loc="upper left")
    title(fig, T["fair_title"], T["fair_note"])
    save(fig, "18_fairness_age", lang)


def fig_bscore(lang: str) -> None:
    T, s = TXT[lang], load("reports/lifecycle/stage2_summary.json")
    auc = s["auc"]
    spec, ext = auc["small_tier_by_scenario"]["spec"], auc["small_tier_by_scenario"]["extended"]
    pairs = [(auc["approved"]["ascore"], auc["approved"]["bscore"]),
             (spec["ascore"], spec["bscore"]), (ext["ascore"], ext["bscore"])]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1.1, 1]})
    ys = np.arange(len(pairs))[::-1]
    for y, (a, b) in zip(ys, pairs, strict=True):
        a1.plot([a, b], [y, y], color=GRAY_BAR, lw=2, zorder=1)
        a1.text(a - 0.012, y + 0.18, f"{a:.3f}", ha="center", fontsize=8, color=INK_2)
        a1.text(b + 0.012, y + 0.18, f"{b:.3f}", ha="center", fontsize=8, color=INK_2)
    a1.scatter([p[0] for p in pairs], ys, s=60, color=ORANGE, zorder=2, label=T["ascore"])
    a1.scatter([p[1] for p in pairs], ys, s=60, color=BLUE, zorder=2, label=T["bscore"])
    a1.set_yticks(ys, T["pops"])
    a1.set_xlim(0.5, 0.95)
    a1.set_ylim(-0.6, len(pairs) - 0.3)
    a1.grid(axis="x", color="#e1e0d9", lw=0.6)
    a1.grid(axis="y", visible=False)
    a1.set_xlabel("AUC")
    a1.set_title(T["auc_panel"], loc="left")
    a1.legend(loc="upper left")
    acts = ["increase", "keep", "decrease", "suspend"]
    sc = s["scenarios"]["spec"]
    x = np.arange(len(acts))
    w = 0.38
    for off, key, color, label in [(-w / 2 - 0.01, "actions_all", BLUE, T["acc_all"]),
                                   (w / 2 + 0.01, "actions_small_tier", AQUA, T["acc_small"])]:
        v = [sc[key][a]["default_rate"] * 100 for a in acts]
        a2.bar(x + off, v, w, color=color, label=label)
        for xi, vi in zip(x + off, v, strict=True):
            a2.text(xi, vi + 0.6, f"{vi:.2f}" if vi < 1 else f"{vi:.1f}", ha="center",
                    fontsize=7.5, color=INK_2)
    a2.set_xticks(x, T["acts"])
    a2.set_ylabel(T["default"])
    a2.set_title(T["act_panel"], loc="left")
    a2.legend(loc="upper left")
    title(fig, T["b_title"], T["b_note"])
    save(fig, "19_bscore", lang)


# ---- HTML ----
INCLUDE = re.compile(r"^<!--\s*include\s+(\S+)(\s+demote)?\s*-->\s*$", re.M)
LINK = re.compile(r"(!?)\[([^\]]*)\]\(([^)\s]+)\)")
H1 = re.compile(r"<h1>(.*?)</h1>", re.S)
HEADING = re.compile(r"^(#{1,6}) ")
DROP = {"ko": "교육용으로만 사용합니다. 실제 금융 의사결정에 사용하지 마십시오.",
        "en": "Educational use only. Not for real financial decisions."}

# Figures placed at the end of a report section: report stem -> [(heading prefix, [figure])].
# Heading numbers are the same in the KO and EN reports.
PLACES = {
    "eda_report": [("## 1.", ["01_class_balance", "05_missing_and_flags", "07_thin_filer_preview"]),
                   ("## 2.", ["02_default_rate_by_bin"]), ("## 3.", ["06_target_correlation"]),
                   ("## 4.", ["04_feature_correlation"]), ("## 5.", ["03_distributions_log"])],
    "simulator_report": [("## 3.", ["09_alt_correlations", "10_alt_distributions"]),
                         ("## 6.", ["08_thin_lift_sweep"])],
    "model_report": [("## 2.", ["11_model_comparison"]), ("## 4.", ["16_test_curves"]),
                     ("## 6.", ["12_grades"])],
    "xai_report": [("### 2.1", ["13_shap_summary"]), ("### 2.2", ["14_shap_dependence"]),
                   ("## 3.", ["15_shap_waterfall_rejected", "15_shap_waterfall_approved"])],
    "recourse_report": [("## 3.", ["17_recourse_coverage"])],
    "fairness_report": [("## 4.", ["18_fairness_age"])],
    "lifecycle_report": [("## 6.", ["19_bscore"])],
}
CAPTIONS = {
    "01_class_balance": ("클래스 분포", "Class balance"),
    "02_default_rate_by_bin": ("변수 구간별 부도율", "Default rate by feature range"),
    "03_distributions_log": ("치우친 변수의 분포: 부도 대 정상",
                             "Skewed features, default vs. no default"),
    "04_feature_correlation": ("변수 간 순위 상관 (Spearman)",
                               "Rank correlation between features (Spearman)"),
    "05_missing_and_flags": ("정제 후 결측 비율과 플래그별 부도율",
                             "Missing values after cleaning and default rate by flag"),
    "06_target_correlation": ("부도와의 상관계수 (Pearson r)",
                              "Correlation with default (Pearson r)"),
    "07_thin_filer_preview": ("씬파일러 집단 크기와 부도율",
                              "Thin-filer group size and default rate"),
    "08_thin_lift_sweep": ("대체 데이터의 AUC 향상 폭과 신용 행동 연결 강도",
                           "AUC gain from alternative data vs. link to credit behavior"),
    "09_alt_correlations": ("시뮬레이션 변수 8개의 Pearson r",
                            "Pearson r of the 8 simulated variables"),
    "10_alt_distributions": ("부도 여부별 시뮬레이션 변수 분포",
                             "Simulated variables by default status"),
    "11_model_comparison": ("모델, 변수 집합, 불균형 처리별 교차검증 AUC",
                            "Cross-validated AUC by model, feature set and imbalance handling"),
    "12_grades": ("등급별 대출자 비율, 실제 부도율과 예측 PD",
                  "Share of borrowers, actual default rate and predicted PD by grade"),
    "13_shap_summary": ("전역 SHAP Summary Plot (test 세트)",
                        "Global SHAP summary plot (test set)"),
    "14_shap_dependence": ("SHAP Dependence Plot", "SHAP dependence plots"),
    "15_shap_waterfall_rejected": ("SHAP Waterfall Plot: 거절 예시 고객",
                                   "SHAP waterfall plot: rejected example applicant"),
    "15_shap_waterfall_approved": ("SHAP Waterfall Plot: 승인 예시 고객",
                                   "SHAP waterfall plot: approved example applicant"),
    "16_test_curves": ("테스트 세트 ROC와 PR 곡선", "Test-set ROC and PR curves"),
    "17_recourse_coverage": ("기간별 DiCE 승인 경로 커버리지", "DiCE recourse coverage by horizon"),
    "18_fairness_age": ("연령대별 승인 비율: 완화 전 (v1.0)과 후 (v2.0)",
                        "Approval rates by age band: before (v1.0) and after (v2.0) mitigation"),
    "19_bscore": ("A-score와 B-score의 AUC, 12개월 차 조치별 이후 부도율",
                  "A-score vs. B-score AUC, and later default rate by month-12 action"),
}


def figure(name: str, lang: str) -> str:
    """Figure block numbered by its file (the reports already cite "그림 06", "Figure 11")."""
    ko, en = CAPTIONS[name]
    num = name[:2] + {"rejected": "a", "approved": "b"}.get(name.rsplit("_", 1)[-1], "")
    label = f"그림 {num}. {ko}" if lang == "ko" else f"Figure {num}. {en}"
    return (f'\n<figure><img src="../reports/figures/{name}_{lang}.png" alt="{name}">'
            f"<figcaption>{html.escape(label)}</figcaption></figure>\n")


def place_figures(text: str, stem: str, lang: str) -> str:
    """Put each listed figure at the end of its section (before the next heading of the
    same or a higher level, outside code blocks)."""
    lines = text.split("\n")
    heads, fenced = [], False
    for i, line in enumerate(lines):
        if line.startswith("```"):
            fenced = not fenced
        elif not fenced and (m := HEADING.match(line)):
            heads.append((i, len(m.group(1)), line))
    inserts = []
    for prefix, names in PLACES.get(stem, []):
        found = [(i, lvl) for i, lvl, line in heads if line.startswith(prefix + " ")]
        if not found:
            raise ValueError(f"{stem}: no heading starts with {prefix!r}")
        i, lvl = found[0]
        end = next((j for j, lv, _ in heads if j > i and lv <= lvl), len(lines))
        inserts.append((end, names))
    for end, names in sorted(inserts, key=lambda t: t[0], reverse=True):
        lines[end:end] = [figure(n, lang) for n in names] + [""]
    return "\n".join(lines)


def relink(md: str, base: Path) -> str:
    """Links to repo files become GitHub links; images and web links stay."""
    def sub(m: re.Match) -> str:
        bang, text, target = m.groups()
        if bang or target.startswith(("http://", "https://", "#", "mailto:")):
            return m.group(0)
        file, _, anchor = target.partition("#")
        for cand in (base / file, ROOT / file):
            if cand.exists():
                rel = cand.resolve().relative_to(ROOT).as_posix()
                return f"[{text}]({REPO_URL}{rel}{'#' + anchor if anchor else ''})"
        return text
    return LINK.sub(sub, md)


def chapter(rel: str, lang: str, demote: bool = False) -> str:
    """A report as chapter body: no title line, the disclaimer sentence (the cover has it) taken
    out of its first quote (the rest of that quote stays), figures placed, repo links to GitHub."""
    path = ROOT / rel
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    text = re.sub(r"\A# [^\n]*\n+", "", text)
    first, _, rest = text.partition("\n\n")
    if first.startswith(">") and any(w in first for w in DISCLAIMER_WORDS):
        kept = first.replace(DROP[lang], "", 1)
        kept = re.sub(r"^>\s*", "> ", kept, count=1)
        text = rest if kept.strip("> \n") == "" else kept + "\n\n" + rest
    for old, new in NAME_FIXES.items():
        text = text.replace(old, new)
    stem = path.stem.rsplit("_", 1)[0]
    text = place_figures(text.strip(), stem, lang)
    if demote:  # a section inside a new chapter: "## " -> "### "
        text = shift_headings(text)
    return relink(text, path.parent)


def shift_headings(text: str) -> str:
    out, fenced = [], False
    for line in text.split("\n"):
        if line.startswith("```"):
            fenced = not fenced
        elif not fenced and HEADING.match(line):
            line = "#" + line
        out.append(line)
    return "\n".join(out)


CSS = """
@page { size: A4; margin: 20mm 17mm 20mm 17mm;
  @top-right { content: "__HEADER__"; font-size: 7.5pt; color: #8a8a8a; }
  @bottom-center { content: counter(page) " / " counter(pages); font-size: 8.5pt;
    color: #6a6a6a; } }
@page :first { @top-right { content: none; } @bottom-center { content: none; } }
body { font-family: __FONT__; font-size: 9.6pt; line-height: 1.55; color: #1b1b1b; }
.cover { height: 245mm; display: flex; flex-direction: column; justify-content: center; }
.cover .t1 { font-size: 27pt; font-weight: 700; color: #1b1b1b; }
.cover .t2 { font-size: 17pt; color: #2a78d6; margin: 6pt 0 26pt; font-weight: 600; }
.cover .meta { font-size: 10.5pt; line-height: 1.8; color: #333; }
.cover .warn { margin-top: 30pt; font-size: 9.5pt; padding: 8pt 10pt; border: 1px solid #e3b4a0;
  background: #fdf3ee; }
.toc { break-after: page; }
.toc ol { font-size: 10.5pt; line-height: 1.9; padding-left: 1.2em; list-style: none; }
.toc a { color: #1b1b1b; text-decoration: none; display: flex; }
.toc .dots { flex: 1; border-bottom: 1px dotted #b5b5b0; margin: 0 5pt 5pt; }
h1 { break-before: page; font-size: 17pt; border-bottom: 2px solid #2a78d6; padding-bottom: 4pt;
  margin: 0 0 10pt; }
h2 { font-size: 13pt; margin: 16pt 0 6pt; break-after: avoid; }
h3 { font-size: 11pt; margin: 12pt 0 4pt; break-after: avoid; }
h4 { font-size: 10pt; break-after: avoid; }
p, li { orphans: 2; widows: 2; }
a { color: #1d5fae; }
table { border-collapse: collapse; width: 100%; font-size: 8.4pt; margin: 6pt 0 10pt; }
th, td { border: 1px solid #d6d6d2; padding: 2.5pt 5pt; vertical-align: top; text-align: left; }
th { background: #f0f2f5; }
tr { break-inside: avoid; }
blockquote { margin: 6pt 0; padding: 4pt 9pt; border-left: 3px solid #c3c2b7; background: #f7f7f4; }
code { font-family: Consolas, "D2Coding", monospace; font-size: 8.4pt; background: #f2f2f0;
  padding: 0 2pt; border-radius: 2pt; overflow-wrap: anywhere; }
pre { background: #f6f7f8; padding: 7pt 9pt; white-space: pre-wrap; break-inside: avoid;
  border: 1px solid #e6e6e2; }
pre code { background: none; padding: 0; font-size: 8pt; }
figure { margin: 10pt 0 12pt; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; max-height: 200mm; }
figcaption { font-size: 8.6pt; color: #555; margin-top: 3pt; }
"""
FONTS = {"ko": '"Malgun Gothic", "Apple SD Gothic Neo", "Noto Sans KR", sans-serif',
         "en": '"Segoe UI", Arial, "Malgun Gothic", sans-serif'}


def pdf_string(data: bytes, i: int) -> str:
    """The PDF string object starting at data[i]: <hex> or (literal)."""
    if data[i:i + 1] == b"<":
        raw = bytes.fromhex(data[i + 1:data.index(b">", i)].decode())
    else:
        out, depth, i = bytearray(), 0, i + 1
        while True:
            c = data[i:i + 1]
            if c == b"\\":
                nxt = data[i + 1:i + 2]
                out += {b"n": b"\n", b"r": b"\r", b"t": b"\t"}.get(nxt, nxt)
                i += 2
                continue
            if c == b"(":
                depth += 1
            elif c == b")":
                if depth == 0:
                    break
                depth -= 1
            out += c
            i += 1
        raw = bytes(out)
    return raw[2:].decode("utf-16-be") if raw[:2] == b"\xfe\xff" else raw.decode("latin-1")


def pdf_outline(path: Path) -> dict[str, int]:
    """Bookmark title -> page number in a PDF that Chrome printed with
    --generate-pdf-document-outline. Reads the uncompressed object dictionaries only (enough for
    Chrome's output)."""
    data = path.read_bytes()
    objs = {int(m.group(1)): m.group(2)
            for m in re.finditer(rb"(\d+) 0 obj(.*?)endobj", data, re.S)}
    root = int(re.search(rb"/Root (\d+) 0 R", data).group(1))
    order: list[int] = []

    def walk(n: int) -> None:
        kids = re.search(rb"/Kids\s*\[(.*?)\]", objs[n], re.S)
        if kids and re.search(rb"/Type\s*/Pages", objs[n]):
            for k in re.findall(rb"(\d+) 0 R", kids.group(1)):
                walk(int(k))
        else:
            order.append(n)

    walk(int(re.search(rb"/Pages (\d+) 0 R", objs[root]).group(1)))
    page_of = {n: i + 1 for i, n in enumerate(order)}
    pages: dict[str, int] = {}
    for body in objs.values():
        t, d = body.find(b"/Title"), re.search(rb"/Dest\s*\[\s*(\d+) 0 R", body)
        if t >= 0 and d and int(d.group(1)) in page_of:
            start = re.compile(rb"[<(]").search(body, t + 6).start()
            pages.setdefault(pdf_string(body, start).strip(), page_of[int(d.group(1))])
    return pages


def build_html(lang: str, toc_pages: dict[str, int] | None = None) -> Path:
    src = DOCS / f"experiment_report_{lang}.md"
    md = src.read_text(encoding="utf-8").replace("\r\n", "\n")
    md = INCLUDE.sub(lambda m: chapter(m.group(1), lang, bool(m.group(2))), md)
    md = relink(md, DOCS)
    cover, _, body = md.partition("\n# ")
    render = mistune.create_markdown(escape=False, plugins=["table", "strikethrough"])
    body_html = render("# " + body)
    titles = H1.findall(body_html)  # from the HTML: "# " lines in code blocks are not chapters
    counter = iter(range(len(titles)))
    body_html = re.sub(r"<h1>", lambda m: f'<h1 id="ch-{next(counter)}">', body_html)
    pages = toc_pages or {}

    def entry(i: int, t: str) -> str:
        num = pages.get(html.unescape(re.sub(r"<[^>]+>", "", t)).strip(), "")
        return (f'<li><a href="#ch-{i}"><span>{t}</span><span class="dots"></span>'
                f"<span>{num}</span></a></li>")

    toc = "".join(entry(i, t) for i, t in enumerate(titles))
    T = TXT[lang]
    css = CSS.replace("__HEADER__", T["header"]).replace("__FONT__", FONTS[lang])
    page = (f'<!doctype html><html lang="{lang}"><head><meta charset="utf-8">'
            f"<title>{html.escape(T['header'])}</title><style>{css}</style></head><body>"
            f'<section class="cover">{render(cover)}</section>'
            f'<nav class="toc"><h2>{T["toc"]}</h2><ol>{toc}</ol></nav>'
            f"<main>{body_html}</main></body></html>")
    out = DOCS / f"experiment_report_{lang}.html"
    out.write_text(page, encoding="utf-8")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--skip-figures", action="store_true", help="only rebuild the HTML")
    p.add_argument("--toc-from-pdf", action="store_true",
                   help="add chapter page numbers read from the PDFs printed last time")
    args = p.parse_args()
    for lang in ("ko", "en"):
        if not args.skip_figures:
            use_style(lang)
            for fig in (fig_curves, fig_recourse, fig_fairness, fig_bscore):
                fig(lang)
        pages = pdf_outline(DOCS / PDF_NAMES[lang]) if args.toc_from_pdf else None
        print("wrote", build_html(lang, pages).relative_to(ROOT))


if __name__ == "__main__":
    main()
