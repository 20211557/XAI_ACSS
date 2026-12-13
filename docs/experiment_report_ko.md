<!--
실험 리포트 원본 (한국어). PDF: docs/experiment_report.pdf
빌드: notebooks/experiment_report.py 의 설명 참고. "include" 줄은 reports/ 의 보고서를 한 장으로 넣는다.
첫 "# " 제목 앞의 내용은 표지다.
-->
<div class="t1">XAI 기반 대안신용평가 시스템</div>
<div class="t2">실험 리포트</div>
<div class="meta">
캡스톤디자인II / 산학프로젝트 (CSE4187), 서강대학교<br>
팀 4무원: 김원빈 (데이터·모델링), 채민규 (XAI·공정성·통계), 윤제진 (MLOps·서빙), 이민지 (PM)<br>
2026년 12월, 배포 모델 v2.0 (<code>models/xgboost_v2.0.joblib</code>)<br>
코드: <a href="https://github.com/20211557/XAI_ACSS">github.com/20211557/XAI_ACSS</a><br>
위키: <a href="http://cscp2.sogang.ac.kr/CSE4187/index.php/4%EB%AC%B4%EC%9B%90">cscp2.sogang.ac.kr/CSE4187/index.php/4무원</a>
</div>
<div class="warn"><b>본 시스템은 교육 목적으로 개발되었으며, 실제 금융 의사결정에 사용할 수 없습니다.</b> 대안 데이터 변수와 성별은 실제 값이 아닌 시뮬레이션 값입니다.</div>

# 1. 요약

## 1.1 무엇을 만들었나

금융 이력이 적은 **씬파일러** (Thin-filer) 는 기존 신용평가에서 판단할 정보가 부족해 불리합니다. 이 프로젝트는 통신비·공과금 납부 같은 **대안 데이터**를 더한 신용평가 모델을 만들고, 그 결정을 **설명**하고 (SHAP), **공정한지** 확인하며 (DI, Equalized Odds), 거절된 사람에게 **승인으로 가는 현실적인 경로**를 제시하는 (DiCE Actionable Recourse) 시스템입니다. 승인 뒤에는 12개월 이용 기록으로 다시 평가해 한도를 관리합니다 (B-score).

| 단계 | 내용 | 장 |
|---|---|---|
| 데이터 | Kaggle Give Me Some Credit (GMSC) 150,000명 정제, 대안 변수 8개와 성별 시뮬레이션 (Gaussian copula) | 3~5 |
| 모델 | 3개 알고리즘 × 3개 변수 집합 × 3개 불균형 처리 비교, XGBoost 단조 제약, 연령대 가중치 재학습 (v2.0) | 6 |
| 점수 | 부도 확률 → 점수 0~1000 → 등급 A~E → 475점 이상 승인 | 2.5 |
| 설명 | SHAP 전역·지역 해석, 거절 사유 Top 5 문장 | 7 |
| 경로 | DiCE로 바꿀 수 있는 변수 3개 이하, 기간 안에 495점 도달 | 8 |
| 공정성 | 성별·연령대 DI, EO 격차, 두 가지 완화 방법 비교 | 9 |
| 통계 | One-way ANOVA 2종 + Tukey HSD, Two-way ANOVA | 10 |
| 승인 후 관리 | 회색 지대 소액 승인, 12개월 차 B-score 재평가, 사유와 개선 안내 | 11 |
| 서비스 | FastAPI (15개 엔드포인트), Streamlit 대시보드 (6개 메뉴), MLflow (실험 추적, Model Registry), Docker Compose | 14 |

## 1.2 핵심 결과 (테스트 세트 22,500명, 배포 모델 v2.0)

| 헌장 목표 | 기준 | 결과 | 판정 |
|---|---|---|---|
| AUC | 0.78 이상 | **0.946** (95% CI 0.940~0.950) | 통과 |
| KS | 0.28 이상 | **0.745** (0.730~0.764) | 통과 |
| 씬파일러 AUC 향상 (대안 데이터 포함 대 GMSC만) | +0.03 이상 | **+0.078** (0.058~0.100), 0.930 대 0.852 | 통과 |
| PSI (train+validation 대 test) | 0.1 미만 | **0.0003** | 통과 |
| 단조 제약 AUC 손실 (validation) | 0.01 이하 | **0.000** | 통과 |
| 공정성 DI (최소 ÷ 최대 승인율) | 0.8 이상 | 성별 **0.992**, 연령대 **0.912** | 통과 |
| 공정성 EO 격차 | 0.10 이하 | 성별 **0.049**, 연령대 **0.025** (v1.0은 0.121) | 통과 |
| 승인 경로 커버리지 (거절자 중 경로를 받은 비율) | 90% 이상 | 12개월 87.3%, 18개월 **89.98%**, 24개월 **90.5%** | 24개월에서 통과 |
| 경로 견고성 (재학습한 모델에서도 승인 유지) | 80% 이상 | **86.6%** | 통과 |
| 테스트 코드 | 10개 이상, 80% 통과 | **238개 통과, 2개 건너뜀** (실패 0) | 통과 |

- 점수 475 기준 승인율 86.9% (씬파일러 75.9%). 승인자 부도율 1.49%, 거절자 부도율 41.0%.
- 정밀도 0.410, 재현율 0.806, F1 0.544 (양성 = 부도 = 거절). Brier 0.036.
- 승인 경로의 공식 기간은 팀 결정 사항입니다. v1.0은 18개월에서 91.2%로 통과했고, 연령대 공정성을 고친 v2.0은 18개월에서 목표보다 0.02%p 낮습니다.

## 1.3 차별점: 신청 점수 (A-score) 에서 이용 기록 점수 (B-score) 로

신청 시점 점수만으로는 **승인선 바로 위 회색 지대** (475~529점) 안의 위험을 구분할 수 없습니다. 이 구간에서 A-score의 AUC는 **0.554**로 무작위에 가깝습니다. 그래서 이 구간은 작은 한도로 먼저 승인하고, 12개월 이용 기록으로 B-score를 계산해 한도를 조정합니다. B-score의 AUC는 **0.735** (+0.181) 이고, 실제 카드 데이터 (UCI Taiwan) 에서도 같은 방향의 개선 (+0.192) 이 나타났습니다.

| 12개월 차 조치 | 계좌 수 | 이후 부도율 |
|---|---|---|
| 단계적 증액 | 808 | 3.0% |
| 유지 | 18,247 | 0.95% |
| 감액 | 319 | 14.4% |
| 정지 | 173 | 28.3% |

조치마다 이유 (점수를 가장 많이 낮춘 기록) 와 다음 재평가까지의 개선 방법을 안내합니다. 소액 구간 고객의 94.9%는 6개월 안에 도달할 수 있는 안내를 받습니다.

## 1.4 한계 (자세한 내용은 15장)

- 대안 데이터는 실제 부도 결과로 만든 **시뮬레이션**이므로 대안 데이터를 쓴 성능은 낙관적입니다. 현실적인 기준은 GMSC만 쓴 모델 (교차검증 AUC 0.864) 입니다.
- 승인 후 이용 기록도 시뮬레이션입니다 (구조만 실제 카드 데이터에 맞춤).
- 재학습하면 승인선 근처 (±30점) 결정의 27.9%가 바뀝니다.

# 2. 프로젝트 개요와 실험 설계

## 2.1 배경과 목표

- 씬파일러는 대출·카드 이력이 적어 점수가 낮게 나오거나 평가 자체가 어렵습니다. 대안 데이터 (통신비·공과금 납부, 소비 패턴 등) 는 이들의 상환 성향을 보여줄 수 있습니다.
- 금융 AI는 결정을 설명할 수 있어야 하고, 성별·연령 같은 보호 속성에 따라 불공정하지 않아야 합니다 (금융위원회 AI 가이드라인).
- 거절된 사람에게는 이유만이 아니라, **본인이 바꿀 수 있는 행동**으로 이루어진 승인 경로가 필요합니다. 나이나 과거 연체처럼 바꿀 수 없는 것을 권하면 안 되고, 앱 로그인 횟수처럼 쉽게 조작할 수 있는 것을 권해서도 안 됩니다.

## 2.2 데이터

| 데이터 | 규모 | 용도 |
|---|---|---|
| GMSC (`cs-training.csv`, Kaggle) | 150,000명 (정제 후 149,999명), 변수 10개, 부도율 6.68% | 주 데이터. 타깃 `SeriousDlqin2yrs` (2년 안에 90일 이상 연체) |
| 대안 데이터 시뮬레이터 | 과제 변수 5개 + 추가 변수 3개 + 성별 | 미션 변수 5개는 부도와 관측 Pearson r = −0.32로 보정 |
| German Credit (UCI) | 1,000명, 실제 성별 포함 | 실제 성별 공정성 보조 점검 |
| UCI Taiwan 카드 데이터 | 30,000명, 6개월 이용 기록 | 승인 후 이용 기록 시뮬레이터의 보정 근거 |

**씬파일러 정의:** 대출·신용한도 수 2개 이하이면서 부동산 담보대출이 없는 사람 (GMSC의 7.7%). 미션의 규칙 (연체 열 결측 2개 이상 또는 카드 이력 12개월 미만) 은 GMSC 원본에서 0%를 판정해 대리 기준을 썼습니다 (`is_thin_filer_mission` 은 구현되어 있음).

## 2.3 분할과 평가 원칙

| 분할 | 비율 | 쓰임 |
|---|---|---|
| train | 70% (104,999명) | 모델 비교: 5겹 교차검증을 5번 반복 (25개 폴드) |
| validation | 15% (22,500명) | 단조 제약 손실, 기준점과 완화 방법 조정 |
| test | 15% (22,500명) | 배포 모델 (train + validation으로 학습) 이 **한 번만** 평가. 모든 공식 수치 |

- 부도 비율을 유지하는 층화 분할이며 `data/processed/split.csv` 가 모든 단계의 분할을 정합니다.
- 공식 수치의 95% 신뢰구간은 테스트 행을 500번 부트스트랩해서 구했습니다.
- 모든 난수는 시드를 고정하고, 설정값은 `configs/*.yaml` 에만 둡니다.

## 2.4 실험 목록

| 실험 | 질문 | 설정 | 장 |
|---|---|---|---|
| 모델 비교 | 어떤 알고리즘, 변수 집합, 불균형 처리가 좋은가 | {LR, LightGBM, XGBoost} × {GMSC만, 대안만, 둘 다} × {없음, 클래스 가중치, SMOTE}, 27개 실행 × 25개 폴드 | 6 |
| 단조 제약 | 제약 13개를 걸면 성능이 얼마나 떨어지는가 | 제약 대 무제약, validation | 6 |
| 씬파일러 향상 | 대안 데이터가 씬파일러에게 도움이 되는가 | 같은 설정에서 GMSC만 대 둘 다, 짝지은 부트스트랩 | 5, 6 |
| SHAP | 모델은 무엇을 보는가, 이 사람은 왜 거절됐나 | TreeExplainer, test 세트 | 7 |
| DiCE 경로 | 거절자가 승인에 닿을 수 있는가 | 기간 6·9·12·18·24개월, 변수 3개 이하, 목표 495점 | 8 |
| 공정성 | 성별·연령대 간 차이가 있는가, 줄일 수 있는가 | DI, EO 격차, 기준점 조정 대 가중치 재학습 | 9 |
| ANOVA | 성능 차이가 통계적으로 유의한가 | 변수 집합별, 알고리즘별, 세그먼트 × 변수 집합 | 10 |
| B-score | 승인 후 기록으로 회색 지대를 구분할 수 있는가 | 12개월 기록 시뮬레이션, 로지스틱 B-score, 조치와 안내 | 11 |
| 종합 점검 | 경로, 공정성, 안정성, 민감도는 괜찮은가 | 재학습 3회, 미션 r과 씬파일러 정의 변경 | 12 |
| German Credit | 실제 성별 데이터에서도 공정한가 | 별도의 작은 모델, 교차검증 예측 | 13 |

## 2.5 점수 체계와 평가 지표

**점수:** 부도 확률 (PD) 을 로그 오즈로 바꿔 점수로 만듭니다 (`configs/scoring.yaml`). 좋은 고객 대 나쁜 고객 비율 50:1 (PD 약 2%) 이 600점이며, 오즈가 2배가 될 때마다 50점이 바뀝니다 (PDO 50). 범위는 0~1000입니다.

| 등급 | 점수 | 대략의 PD | 결정 |
|---|---|---|---|
| A | 600 이상 | 2% 미만 | 승인 |
| B | 530~599 | 2~5% | 승인 |
| C | 475~529 | 5~10% | 승인 (B-score에서는 소액 한도 구간) |
| D | 420~474 | 10~20% | 거절 (경로 제시) |
| E | 420 미만 | 20% 이상 | 거절 (경로 제시) |

승인선은 475점, 경로의 목표는 재학습에도 승인이 유지되도록 여유를 둔 495점입니다.

| 지표 | 뜻 |
|---|---|
| AUC | 부도자와 정상 고객을 무작위로 한 명씩 뽑을 때 부도자의 위험 점수가 더 높을 확률 |
| KS | 부도자와 정상 고객의 누적 점수 분포가 가장 크게 벌어지는 정도 |
| PSI | 학습 데이터와 평가 데이터의 점수 분포 차이 (0.1 미만이면 안정) |
| Brier | 예측 확률과 실제 결과의 평균 제곱 오차 (보정 정도) |
| DI (Disparate Impact) | 집단별 승인율 중 최소 ÷ 최대 (0.8 이상이면 통과) |
| EO 격차 (Equalized Odds) | 정상 상환자 중 승인 비율과 부도자 중 승인 비율의 집단 간 최대 차이 (0.10 이하) |
| 경로 커버리지 | 거절자 중 기간 안에 목표 점수에 닿는 경로를 받은 비율 |
| η² (에타 제곱) | ANOVA에서 집단 차이가 설명하는 변동의 비율 (효과 크기) |

## 2.6 이 리포트를 읽는 법

- 3~13장은 프로젝트 중 단계마다 작성한 보고서 (`reports/*.md`) 를 그대로 실었습니다. 각 장의 첫 인용문은 그 단계의 전제 (예: 대안 데이터는 시뮬레이션) 입니다.
- 일부 장은 v1.0 모델로 작성되었습니다. 그런 장은 맨 앞의 **v2.0** 인용문에 바뀐 수치가 있고, 공식 수치는 1.2절 표입니다. v2.0은 v1.0과 같은 설정에 연령대 가중치 재학습만 더한 모델입니다 (2026년 11월 26일 팀 회의 결정).
- 그림 번호는 그림 파일 번호 (`reports/figures/NN_*.png`) 를 따르므로 본문의 "그림 06" 같은 언급과 맞습니다. 16~19번은 이 리포트를 위해 결과 파일에서 새로 그렸습니다.
- 파일 링크는 GitHub 레포로 연결됩니다.

## 2.7 팀 역할

| 이름 | 역할 | 담당 |
|---|---|---|
| 김원빈 | 데이터·모델링 | 데이터 정제, 대안 데이터 시뮬레이터, 씬파일러 판정, 변수별 조치 가능성, 모델 비교·단조 제약 학습, 점수 변환 |
| 채민규 | XAI·공정성·통계 | SHAP 해석·거절 사유, DiCE 경로·비용 함수, 공정성 검증·완화, ANOVA |
| 윤제진 | MLOps·서빙 | Docker, MLflow 서버·Model Registry, FastAPI, Streamlit 대시보드, 승인 후 관리 API·화면 |
| 이민지 | PM | 보고서, 발표, 회의록, 멘토 소통 |

# 3. 데이터 정제

<!-- include reports/data_report_ko.md -->

# 4. 탐색적 데이터 분석 (EDA)

<!-- include reports/eda_report_ko.md -->

# 5. 대안 데이터 시뮬레이터

<!-- include reports/simulator_report_ko.md -->

# 6. 모델 학습, 비교와 공식 결과

<!-- include reports/model_report_ko.md -->

# 7. 설명 가능성: SHAP과 거절 사유

<!-- include reports/xai_report_ko.md -->

# 8. 승인 경로: DiCE Actionable Recourse

<!-- include reports/recourse_report_ko.md -->

# 9. 공정성 검증과 편향 완화

<!-- include reports/fairness_report_ko.md -->

# 10. 통계 검증: ANOVA

<!-- include reports/anova_report_ko.md -->

# 11. 승인 후 관리: B-score

<!-- include reports/lifecycle_report_ko.md -->

# 12. 모델 종합 점검

<!-- include reports/audit_report_ko.md -->

# 13. 보조 실험: German Credit

<!-- include reports/german_report_ko.md -->

# 14. 시스템 구현

## 14.1 구성

모든 서비스는 Docker Compose 하나로 실행됩니다 (`docker compose up --build`). 대시보드는 모델 파일을 직접 읽지 않고 모든 추론과 지표를 API에 요청합니다. 그래서 대시보드 이미지에는 ML 라이브러리가 없습니다.

| 서비스 | 주소 | 역할 |
|---|---|---|
| `api` (FastAPI) | http://localhost:8000/docs | 배포 모델과 SHAP explainer를 시작할 때 불러와 점수, 설명, 경로, 재평가를 계산. 결과 파일 (`reports/`) 조회 |
| `dashboard` (Streamlit) | http://localhost:8501 | 심사역 화면. API만 호출 |
| `mlflow` | http://localhost:5000 | 실험 기록, Model Registry (`xai-credit-scoring@production`). 처음 시작하면 레포의 스냅샷 `mlflow_seed/` 를 복사 |
| `dev` (프로필) | http://localhost:8888 | Python 3.12와 전체 라이브러리. 학습, 보고서, 테스트 실행 |

- 포트는 기본으로 이 PC에서만 열립니다 (`127.0.0.1`, `::1`). 설정은 `.env` (예시 `.env.example`) 에 있고 비밀값은 커밋하지 않습니다.
- 라이브러리 버전은 배포 모델과 맞춰 고정했습니다 (scikit-learn 1.9.1, xgboost 3.4.1, MLflow 3.16).

## 14.2 API

| 엔드포인트 | 내용 | 응답 시간 |
|---|---|---|
| `POST /predict` | 점수 0~1000, 등급, 승인 여부, 부도 확률, 씬파일러 여부 | 약 0.03초 |
| `POST /explain` | 거절 사유 Top 5 (값, SHAP 기여, 문장), 변수별 SHAP | |
| `POST /recourse` | DiCE 경로: 바꿀 변수 3개 이하, 목표값, 기간, 이유, 재학습 모델에서의 승인 가능성 | 약 0.5초 |
| `POST /lifecycle/review` | 첫 한도, 12개월 기록으로 B-score 재평가, 조치와 새 한도, 이유, 개선 안내 | 약 0.2초 |
| `GET /lifecycle/presets`, `/lifecycle/summary` | 이용 기록 예시 3종, 승인 후 관리 요약 | |
| `GET /fairness`, `/fairness/mitigation` | 집단별 DI, EO, 승인율, 완화 전후 비교 | |
| `GET /metrics` | AUC, KS, F1, 혼동행렬, ROC·PR 곡선, 등급표 | |
| `GET /anova`, `/recourse/summary`, `/explain/global`, `/explain/global/summary-plot`, `/features`, `/health` | 통계 검증, 기간별 경로 커버리지, 전역 SHAP, 입력 변수 설명, 상태 | |

입력의 결측값은 학습 데이터 중앙값으로 채우고, 학습 때와 같은 정제 규칙 (특수코드 96/98, 소득 결측·0, 사용률 이상치) 을 적용합니다 (`src/models/predictor.py`).

## 14.3 대시보드

왼쪽 사이드바에 메뉴 6개가 있습니다.

| 메뉴 | 내용 |
|---|---|
| 고객 심사 | 예시 고객 또는 직접 입력 → 점수 게이지, 등급, 승인 여부, 거절 사유, 승인 경로 (18개월) |
| XAI 분석 | 개별 고객 SHAP Waterfall, 전역 변수 중요도, Summary Plot |
| 승인 후 관리 | 신청 점수로 첫 한도 결정 → 12개월 이용 기록 (예시 3종 또는 표 수정) → B-score, 조치, 새 한도, 이유, 개선 안내 |
| 공정성 | 성별·연령대 승인율 (95% 신뢰구간), DI, EO, 완화 전후 비교 |
| 모델 성능 | AUC, KS, 혼동행렬, ROC·PR 곡선, 등급표 |
| 통계 검증 | ANOVA 결과와 Tukey HSD |

## 14.4 품질 관리

- **테스트:** pytest 238개 통과, 2개 건너뜀 (dev 컨테이너, 커밋되지 않는 데이터가 없으면 건너뛰는 테스트 포함). 시뮬레이터 상관 범위, 시드 재현성, 예측 단조성, YAML 형식, 타깃 누수, API 응답, 문서의 면책 조항과 한·영 쌍 등을 검사합니다.
- **CI:** PR과 `main` push마다 GitHub Actions가 Python 3.12에서 pytest를 실행합니다.
- **협업:** 기능별 브랜치 → PR → CI 통과 → 병합. 이 리포트 전까지 PR 20개 (#1~#20) 를 병합했습니다.
- **재현성:** 시드 고정, 설정은 `configs/*.yaml` 에만, 분할은 `split.csv` 하나. MLflow 스냅샷을 커밋해 clone 직후에도 실험 기록과 등록 모델을 볼 수 있습니다 (`tests/test_mlflow_seed.py` 가 공식 결과와 일치하는지 검사).

## 14.5 MLflow 기록 구조

<!-- include reports/mlflow_schema_ko.md demote -->

# 15. 결론, 한계, 향후 과제

## 15.1 결론

1. **대안 데이터는 씬파일러 평가를 개선했습니다.** 같은 설정에서 씬파일러 AUC가 0.852에서 0.930으로 올랐고 (+0.078), ANOVA에서도 변수 집합의 효과가 매우 큽니다 (η² 0.98). 효과는 일반 고객보다 씬파일러에게 더 큽니다 (Two-way ANOVA 교호작용 p = 0.003). 다만 대안 데이터는 시뮬레이션이므로 크기는 낙관적인 값입니다.
2. **설명할 수 있는 모델로도 헌장 성능을 넘었습니다.** 단조 제약 13개를 걸어도 AUC 손실이 없었고 (0.000), 테스트 AUC 0.946, KS 0.745입니다. 모든 결정은 SHAP 합으로 정확히 분해되어 거절 사유 문장과 어긋나지 않습니다.
3. **공정성은 측정하고 고쳤습니다.** v1.0은 연령대 EO 격차가 0.121로 목표를 넘었습니다. 나이를 결정에 직접 쓰는 기준점 조정 대신 가중치 재학습을 택해 0.025로 줄였고, 그 대가는 AUC 0.003입니다.
4. **거절에는 행동 가능한 경로를 줍니다.** 거절자의 89.98%가 18개월 안에 변수 3개 이하로 495점에 닿는 경로를 받습니다. 바꿀 수 없는 변수와 조작 위험이 있는 변수는 경로에서 빼고 참고로만 보여줍니다.
5. **승인은 끝이 아니라 시작입니다.** 신청 점수로 구분할 수 없는 회색 지대를 소액으로 승인하고, 12개월 기록으로 다시 평가해 한도를 조정합니다. 이것이 이 프로젝트의 차별점입니다.

## 15.2 한계

- **시뮬레이션 편향:** 시뮬레이터가 미션 예시처럼 테스트 세트를 포함한 모든 행에 실제 부도 값을 사용합니다. 대안 데이터를 쓴 결과는 낙관적이며, GMSC만 쓴 결과 (교차검증 AUC 0.864) 가 현실적인 기준입니다.
- **상관 규칙:** 미션 변수 5개는 관측 r = −0.32로 보정되어 각각이 어떤 실제 신용 변수보다 강합니다. SHAP 1·2위 (앱 로그인 빈도, 정기결제 건수) 가 시뮬레이션 변수인 이유입니다. 이 두 변수는 조작 위험 때문에 경로에서 제외했습니다.
- **성별은 시뮬레이션 값**이고 부도와 독립입니다. 실제 성별 점검은 German Credit (1,000명) 으로만 했습니다.
- **안정성:** 같은 설정으로 다시 학습하면 승인선 ±30점 안 결정의 27.9%가 바뀝니다. 경로 목표를 495점으로 둔 이유입니다.
- **PSI**는 같은 모집단의 무작위 표본을 비교하므로 구조적으로 0에 가깝습니다. GMSC에는 날짜가 없어 시간에 따른 변화는 검증하지 못했습니다.
- **승인 후 기록**은 실제 카드 데이터 구조에 맞춘 시뮬레이션이고, 한도·금리·손실률은 가정값입니다. 개선 안내를 따랐을 때의 실제 효과는 검증할 수 없습니다.
- 등급 기준, 승인 규칙, 경로 비용은 금융기관의 값이 아닌 팀의 가정입니다.

## 15.3 향후 과제

1. **실제 대안 데이터로 교체:** 통신·공과금 납부 실데이터 (예: 신용정보원 CreDB) 로 시뮬레이션을 대체하고 성능을 다시 측정합니다.
2. **시간에 따른 검증:** 날짜가 있는 데이터로 drift (PSI) 와 재학습 주기를 검증합니다.
3. **경로 기간 결정:** 18개월 (89.98%) 과 24개월 (90.5%) 중 공식 기간을 정하고, 회색 지대 운영 기준을 확정합니다.
4. **안정성 개선:** 여러 모델의 평균이나 결정 근처의 보류 구간으로 재학습 시 결정 변경을 줄입니다.
5. **현실적인 경로:** 사용률을 한 달에 줄일 수 있는 폭을 제한하고, 통신비·공과금 정시 납부보다 대출 상환 행동을 중심으로 안내합니다.

# 부록 A. 재현 방법

모든 명령은 레포 루트에서 실행합니다. 원본 데이터 (`data/raw/cs-training.csv`, 선택: `german.data`, `taiwan/UCI_Credit_Card.csv`) 는 커밋하지 않으므로 직접 내려받아 넣습니다 (`data/README.md`). 학습된 모델과 결과 파일은 레포에 있어 서비스는 데이터 없이도 실행됩니다.

```bash
# 서비스 (API :8000, 대시보드 :8501, MLflow :5000)
docker compose up --build

# 데이터 → 시뮬레이터 → 모델 비교·단조 제약·최종 모델 (약 15~25분) → Model Registry 등록
docker compose --profile dev run --rm dev python -m src.data
docker compose --profile dev run --rm dev python -m src.data.simulator
docker compose --profile dev run --rm dev python -m src.models.train --stage all
docker compose --profile dev run --rm dev python -m src.models.registry

# 공정성, DiCE 경로, 승인 후 관리, 점검
docker compose --profile dev run --rm dev python -m src.fairness
docker compose --profile dev run --rm dev python -m src.fairness.mitigation
docker compose --profile dev run --rm dev python -m src.explainer.recourse
docker compose --profile dev run --rm dev python -m src.lifecycle
docker compose --profile dev run --rm dev python notebooks/audit.py

# 테스트
docker compose --profile dev run --rm dev pytest
```

이 리포트 (그림 16~19와 HTML, 한글 그림에는 호스트 폰트를 넘김) 와 PDF:

```bash
docker compose --profile dev run --rm -v C:/Windows/Fonts/NanumGothic.ttf:/fonts/ko.ttf:ro \
  -e KO_FONT_PATH=/fonts/ko.ttf dev python notebooks/experiment_report.py
chrome --headless --no-pdf-header-footer --generate-pdf-document-outline \
  --print-to-pdf=docs/experiment_report.pdf docs/experiment_report_ko.html
```

# 부록 B. 데이터 출처와 참고 문헌

- Credit Fusion and Will Cukierski (2011). Give Me Some Credit. Kaggle. https://www.kaggle.com/competitions/GiveMeSomeCredit
- Hofmann, H. (1994). Statlog (German Credit Data). UCI Machine Learning Repository. https://doi.org/10.24432/C5NC77 (CC BY 4.0)
- Yeh, I-C. (2009). Default of Credit Card Clients. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H (CC BY 4.0)
- Lundberg, S. M. and Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. NeurIPS.
- Mothilal, R. K., Sharma, A. and Tan, C. (2020). Explaining Machine Learning Classifiers through Diverse Counterfactual Explanations (DiCE). FAT* 2020.
- Kamiran, F. and Calders, T. (2012). Data Preprocessing Techniques for Classification without Discrimination. Knowledge and Information Systems 33.
- Hardt, M., Price, E. and Srebro, N. (2016). Equality of Opportunity in Supervised Learning. NeurIPS.
- Chen, T. and Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. KDD.
- 금융위원회 (2021). 금융분야 AI 가이드라인.
