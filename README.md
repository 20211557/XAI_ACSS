# XAI 기반 대안신용평가 시스템

> ⚠️ **본 시스템은 교육 목적으로 개발되었으며, 실제 금융 의사결정에 사용할 수 없습니다.**
> 대안 데이터 변수와 성별은 실제 값이 아닌 시뮬레이션 값입니다.

[English](README_EN.md)

## 프로젝트 개요

금융 이력이 부족한 씬파일러(Thin-filer)를 위해 통신비·공과금 납부 등 **대안 데이터**를 결합한 신용평가 모델을 만들고,
금융위원회 AI 가이드라인이 요구하는 **설명가능성(SHAP)** 과 **공정성(DI Ratio, Equalized Odds)** 을 검증하는 시스템이다.
4무원 팀의 캡스톤디자인II / 산학프로젝트(CSE4187, 서강대학교) 결과물이다.

- **데이터**: Kaggle Give Me Some Credit(GMSC) + 대안 데이터 시뮬레이터 (Gaussian copula, 과제 변수 5개 + 추가 변수 3개), 보조 데이터 German Credit
- **모델**: Logistic Regression / XGBoost / LightGBM × 피처 그룹(전통 / 대안 / 통합) × 불균형 처리(없음 / class_weight / SMOTE), 5 × 5겹 Stratified CV, 단조 제약
- **점수 체계**: 부도확률(PD) → 신용 점수(0~1000) → 리스크 등급(A~E) → 승인 (점수 475 이상)
- **XAI**: SHAP 전역·지역 해석, 거절 사유 Top 5 자연어 설명, 변수별 조치 가능성(DiCE 경로용)
- **공정성**: 성별·연령대별 DI Ratio, Equalized Odds, Bias Mitigation
- **통계 검증**: One-way ANOVA 2종 + Tukey HSD
- **승인 후 관리 (B-score)**: 승인선 바로 위 회색 지대는 소액 한도로 승인하고, 12개월 이용 기록으로 재평가해 단계적 증액·유지·감액·정지를 정하며, 사유와 개선 방법을 안내한다 (이용 기록은 실제 카드 데이터 구조에 맞춘 시뮬레이션)
- **서빙**: FastAPI(추론 API) + Streamlit(심사역 대시보드) + MLflow(실험 추적)

## 최종 결과물

| 결과물 | 위치 |
| --- | --- |
| 실험 리포트 (PDF, 70쪽) | [docs/experiment_report.pdf](docs/experiment_report.pdf) (영어: [docs/experiment_report_en.pdf](docs/experiment_report_en.pdf)). 요약, 실험 설계, 단계별 보고서 11개, 시스템 구현, 결론과 한계 |
| 팀 위키 | [CSE4187 4무원](http://cscp2.sogang.ac.kr/CSE4187/index.php/4%EB%AC%B4%EC%9B%90) |
| 시연 | `docker compose up --build` → 대시보드 http://localhost:8501, API http://localhost:8000/docs, MLflow http://localhost:5000 ([실행 방법](#실행-방법)) |
| 배포 모델 | `models/xgboost_v2.0.joblib` (MLflow 등록 모델 `xai-credit-scoring@production`), 결과는 [모델 결과](#모델-결과-공식-테스트-세트-배포-모델-modelsxgboost_v20joblib) |
| 단계별 보고서 | [보고서](#보고서) 표 (한국어·영어) |
| 개발 이력 | [개발 이력](#개발-이력) (PR 20개) |

## 시스템 아키텍처

```mermaid
flowchart LR
    U[심사역] --> D["Dashboard<br/>Streamlit :8501"]
    D -- HTTP --> A["API<br/>FastAPI :8000"]
    A -- 로드 --> M[("models/*.joblib")]
    A -- 조회 --> R[("reports/")]
    T["dev 컨테이너<br/>학습·EDA·테스트"] -- 실험 로깅 --> F["MLflow :5000"]
    T -- 저장 --> M
    T -- 저장 --> R
    F --- S[("mlflow_data/<br/>SQLite + artifacts")]
```

대시보드는 모델 파일을 직접 로드하지 않고 모든 추론·지표 조회를 API 로 요청한다 (MSA).
대시보드 이미지에는 ML 라이브러리 자체가 설치되지 않는다.

## 팀 구성원 역할

| 이름 | 역할 | 담당 |
| --- | --- | --- |
| 김원빈 | 데이터 · 모델링 | 데이터 로드·정제, 대안 데이터 시뮬레이터, 씬파일러 판정, 변수별 조치 가능성, 모델 비교·단조 제약 학습, PD → 점수 변환 |
| 채민규 | XAI · 공정성 · 통계 | SHAP 해석·거절 사유, DiCE 경로·비용 함수, 공정성 검증·Bias Mitigation, ANOVA |
| 윤제진 | MLOps · 서빙 | Docker 환경, MLflow 서버·Model Registry, FastAPI, Streamlit 대시보드 |
| 이민지 | PM | 보고서, 발표, 회의록, 멘토 소통 |

## 실행 방법

### 사전 준비

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (Docker Compose v2.22 이상 포함)
- 데이터: [data/README.md](data/README.md) 를 따라 `data/raw/cs-training.csv` (필수), `data/raw/german.data` (보조 모델용) 를 넣는다.
  학습된 모델 `models/xgboost_v2.0.joblib` (비교용 v1.0 도 보관) 과 보고서 `reports/` 는 레포에 포함되어 있어, 데이터 없이도 서비스는 실행된다.
  MLflow 실험 기록과 등록 모델도 스냅샷(`mlflow_seed/`)으로 포함되어 있다 (아래 1 참고).

### 1. 전체 서비스 실행

```bash
git clone <레포 URL>
cd <레포 디렉토리>
cp .env.example .env        # 선택: 없으면 기본값으로 실행
docker compose up --build   # docker-compose up 도 동일
```

| 서비스 | 주소 |
| --- | --- |
| API (Swagger UI) | http://localhost:8000/docs |
| 대시보드 | http://localhost:8501 |
| MLflow UI | http://localhost:5000 |

종료: `docker compose down`

포트는 기본으로 이 PC 에서만 열린다 (IPv4 `127.0.0.1`, IPv6 `::1`). 같은 네트워크의 다른 기기에서 시연하려면 `.env` 에
`BIND_ADDRESS=0.0.0.0` 과 `BIND_ADDRESS_V6=::` 을 넣는다. MLflow 는 인증이 없으므로 시연이 끝나면 되돌린다.

**MLflow 스냅샷:** `mlflow_data/` 는 git 대상이 아니다. 그래서 mlflow 서비스는 처음 시작할 때 `mlflow_data/` 가 비어 있으면
레포의 스냅샷 `mlflow_seed/` 를 복사한다 (실험 4개, 실행 31개, 등록 모델 `xai-credit-scoring`: version 2 = v2.0 (2026-11-30 학습) 이 `@production`, version 1 = v1.0 (2026-10-20 학습) 은 Archived).
clone 직후에도 MLflow UI 에서 실험과 등록 모델을 볼 수 있다. 이미 기록이 있으면 건드리지 않는다.

**MLflow UI 보는 법:** MLflow 3.16 UI 는 처음 열면 GenAI 모드(트레이스 화면)라 실험이 비어 보인다. 왼쪽 위에서
**Model training** 을 한 번 누르면 브라우저가 기억하고, 그 뒤로는 실험을 열면 학습 실행 목록이 나온다. 이 기본값은
브라우저 설정이라 서버에서 바꿀 수 없다. 학습 실행으로 바로 가는 링크 (스냅샷 기준 실험 번호):
[nextstep-lr](http://localhost:5000/#/experiments/1/runs?workflowType=machine_learning) ·
[nextstep-lgbm](http://localhost:5000/#/experiments/2/runs?workflowType=machine_learning) ·
[nextstep-xgb](http://localhost:5000/#/experiments/3/runs?workflowType=machine_learning) ·
[nextstep-final](http://localhost:5000/#/experiments/4/runs?workflowType=machine_learning) ·
[등록 모델](http://localhost:5000/#/models/xai-credit-scoring).
`nextstep-final` 에는 모델 버전마다 최종 실행이 하나씩 있고, 실행 이름 끝의 버전으로 구분한다
(`xgb__both__none__mono-full__final__v2.0`, `...__final__v1.0`).

### 2. 데이터 파이프라인과 모델 학습 (dev 컨테이너)

순서대로 실행한다 (시드 고정). dev 컨테이너는 `MLFLOW_TRACKING_URI=http://mlflow:5000` 이므로
모든 실행이 MLflow UI 에 기록된다 (실험: `nextstep-lr`, `nextstep-lgbm`, `nextstep-xgb`, `nextstep-final`, `nextstep-audit`).

```bash
# 정제: data/raw/cs-training.csv → data/processed/gmsc_clean.csv (컬럼명·타입·결측 비율 출력)
docker compose --profile dev run --rm dev python -m src.data

# 대안 데이터 시뮬레이터: → data/processed/gmsc_sim.csv
docker compose --profile dev run --rm dev python -m src.data.simulator

# 모델 비교 → 단조 제약 → 최종 모델 (약 15~25분): models/xgboost_v2.0.joblib, reports/*.csv, final_summary.json
docker compose --profile dev run --rm dev python -m src.models.train --stage all

# 최종 모델을 Model Registry 에 등록: xai-credit-scoring, alias production + 태그 stage=Production (헌장 목표 미달이면 staging / Staging)
docker compose --profile dev run --rm dev python -m src.models.registry
```

다시 학습하고 등록한 결과를 레포에 남기려면 MLflow 스냅샷도 갱신한다. `docker compose stop mlflow` 후
`mlflow_seed/mlflow.db` 와 `mlflow_seed/artifacts/` 를 `mlflow_data/` 의 같은 파일·폴더로 교체하고 `docker compose start mlflow`.
`tests/test_mlflow_seed.py` 가 스냅샷의 production 모델이 `reports/final_summary.json` 의 실행 ID 와 같은지 검사한다.

선택: 보고서·그림·점검, 조치 가능성 Excel, German Credit 보조 모델 (약 20초)

```bash
docker compose --profile dev run --rm dev python notebooks/eda.py
docker compose --profile dev run --rm dev python notebooks/simulator_report.py
docker compose --profile dev run --rm dev python notebooks/simulator_scenarios.py
docker compose --profile dev run --rm dev python notebooks/model_report.py
docker compose --profile dev run --rm dev python notebooks/audit.py
docker compose --profile dev run --rm dev python -m src.data.actionability_table
docker compose --profile dev run --rm dev python -m src.models.german
```

공정성 검증과 Bias Mitigation (배포 모델로 test 세트를 예측하므로 학습이 필요 없음. API 가 읽는 `reports/fairness/*.json` 생성)

```bash
docker compose --profile dev run --rm dev python -m src.fairness              # 몇 초
docker compose --profile dev run --rm dev python -m src.fairness.mitigation   # 약 1~2분 (가중치 재학습 포함)
```

전역 SHAP 그림 (Summary Plot 상위 15개, Dependence Plot → `reports/figures/13_*`, `14_*`, 한/영). dev 컨테이너에는
한글 폰트가 없으므로 호스트의 폰트 파일을 넘긴다 (예: Windows 의 나눔고딕. macOS 는 AppleGothic 이 있으면 생략 가능).

```bash
docker compose --profile dev run --rm -v C:/Windows/Fonts/NanumGothic.ttf:/fonts/ko.ttf:ro \
  -e KO_FONT_PATH=/fonts/ko.ttf dev python -m src.explainer.global_shap   # 약 10초
```

개별 고객 SHAP Waterfall Plot (API 의 거절·승인 예시 고객 → `reports/figures/15_*`, 한/영). 폰트는 위와 같이 넘긴다.

```bash
docker compose --profile dev run --rm -v C:/Windows/Fonts/NanumGothic.ttf:/fonts/ko.ttf:ro \
  -e KO_FONT_PATH=/fonts/ko.ttf dev python -m src.explainer.waterfall   # 몇 초
```

test 세트 ROC·PR 곡선 (배포 모델의 test 점수 → `reports/test_curves.json`, `/metrics` 와 대시보드가 읽음).
다시 학습하면 함께 다시 실행한다 (`tests/test_curves.py` 가 `reports/final_summary.json` 과 맞는지 검사).

```bash
docker compose --profile dev run --rm dev python -m src.models.curves   # 몇 초
```

승인 후 관리 (B-score). 한도 구간과 손익분기 금리, 12개월 이용 기록 시뮬레이션, B-score 재평가와 조치,
사유·개선 안내, 공정성(시드 20개 분포), ANOVA 를 한 번에 계산한다 → `reports/lifecycle/`.
Taiwan 기준 통계는 시뮬레이터 보정 근거로, `data/raw/taiwan/UCI_Credit_Card.csv` 가 필요하다.
배포 모델을 바꾸면 다시 실행한다. [reports/lifecycle_report_ko.md](reports/lifecycle_report_ko.md) 참고.
요약 결과는 API (`GET /lifecycle/summary`) 로 볼 수 있다. 대시보드 **승인 후 관리** 메뉴는 고객 한 명의 첫 한도와 12개월 차 재평가를 보여준다.
같은 실행이 B-score 파일 `models/bscore_xgboost_v2.0.joblib` (전체 적합 모델과 안정성 점검용 재학습 20개) 도
저장하며, `POST /lifecycle/review` 가 고객 한 명을 재평가할 때 이 파일을 쓴다.

```bash
docker compose --profile dev run --rm dev python -m src.lifecycle          # 약 2분
docker compose --profile dev run --rm dev python -m src.lifecycle.taiwan   # 몇 초 (모델 불필요)
```

### 3. 개발 환경 (dev 컨테이너)

Python 3.12 와 전체 라이브러리가 설치된 컨테이너에 레포 전체가 `/app` 으로 마운트된다.
컨테이너 안에서 만든 파일(노트북, 모델, 리포트)은 호스트에 그대로 남는다.

```bash
# JupyterLab → http://localhost:8888 (토큰: .env 의 JUPYTER_TOKEN, 기본값 xai-dev)
docker compose --profile dev up -d dev

# 테스트
docker compose --profile dev run --rm dev pytest

# 컨테이너 셸
docker compose --profile dev run --rm dev bash
```

API·대시보드 코드를 수정하면서 바로 확인하려면 `docker compose watch` 를 실행한다 (`src/` 변경 시 자동 반영).

> **import 규칙**: 모든 모듈은 `from src.data.loader import ...` 처럼 `src.` 부터 import 하고,
> 스크립트는 `python -m src.models.train` 형태로 실행한다. (`src/statistics` 가 표준 라이브러리 `statistics` 와
> 이름이 같으므로 `src/` 를 sys.path 에 직접 넣으면 충돌한다.)

### Docker 없이 로컬에서 실행

Python 3.12 이상이 필요하다 (xgboost 3.4, 학습된 모델의 라이브러리 버전).

```bash
bash setup.sh                 # Windows: setup.bat
source .venv/bin/activate     # Windows: .venv\Scripts\activate
python -m src.data
python -m src.data.simulator
python -m src.models.train --stage all
```

`MLFLOW_TRACKING_URI` 를 셸에 설정하지 않으면 로컬 SQLite 저장소 `mlruns/` 에 기록된다.
보기: `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`.
로컬 `mlruns/` 를 컨테이너로 복사하지 않는다 (아티팩트 절대 경로가 저장되어 있음). Docker 에서는 학습을 다시 실행한다.

> **Windows 주의:** 배포 모델은 Linux dev 컨테이너에서 학습했다 (2026-10-20, 김원빈의 macOS 모델과 test 지표 동일).
> 이전 macOS 모델은 Windows 용 XGBoost 가 모델에 저장된 난수 상태(`rng_state`) 형식을 읽지 못했고
> (`XGBoostError: input stream corrupted`), 현재 모델을 Windows 에서 직접 불러오는지는 확인하지 않았다.
> Linux 컨테이너(api·dev)에서는 정상으로 불러온다. Windows 에서는 학습과 테스트를 dev 컨테이너에서 하고,
> Windows 에서 직접 학습한 모델은 커밋하지 않는다.

### 테스트

```bash
pytest
```

일부 테스트는 커밋되지 않는 파일(`data/processed/*.csv`, `mlruns/`)이 필요하다. 위 파이프라인 명령으로 만든다.

- **기본값:** 해당 파일이 없으면 그 테스트는 실행할 명령을 알려주는 메시지와 함께 **건너뛴다(skip)**.
- **`REQUIRE_DATA=1`:** 파일이 없으면 해당 테스트가 건너뛰지 않고 **실패**한다. 데이터를 넣고 위 파이프라인을 실행한
  dev 컨테이너에서 최종 점검할 때 설정한다. dev 컨테이너에는 `.env` 의 `REQUIRE_DATA` 가 전달된다.
- **CI (GitHub Actions, `.github/workflows/tests.yml`):** PR 과 `main` push 마다 Python 3.12 에서
  `pip install -r requirements-dev.txt` 후 `pytest` 를 실행한다. CI 에는 원본 데이터가 없으므로 `REQUIRE_DATA` 를
  설정하지 않고, 데이터가 필요한 테스트는 건너뛴다. Linux 이므로 배포 모델을 불러오는 테스트는 실행된다.
- MLflow 기록 검사(`tests/test_versioning_mlflow.py`)는 로컬 저장소 `mlruns/` 를 읽는다.
  MLflow 서버에만 기록한 경우 이 테스트는 건너뛴다 (`REQUIRE_DATA=1` 이면 실패).
- Windows 에서 직접 실행하면 배포 모델을 불러오는 테스트가 위 Windows 주의 때문에 실패할 수 있다 (이전 macOS 모델에서는
  3개 실패). dev 컨테이너에서 실행한다.

## API 엔드포인트

Swagger UI: http://localhost:8000/docs (요청 예시 포함). 응답의 `is_dummy` 가 `true` 인 값은 실제 값을 쓸 수 없어
넣은 예시 값이며, 대시보드에는 🟡 **더미 데이터** 로 표시된다 (`src/api/dummy.py`). 지금은 `reports/test_curves.json` 이
없거나 배포 모델과 다를 때의 ROC·PR 곡선만 해당한다.

| 엔드포인트 | 메서드 | 내용 | 데이터 |
| --- | --- | --- | --- |
| `/health` | GET | 상태, 모델 버전 | 실제 |
| `/predict` | POST | 신용 점수(0~1000), 승인 여부, 부도 확률, 리스크 등급(A~E), 씬파일러 여부 | 실제 (배포 모델) |
| `/explain` | POST | 거절 사유 Top 5 (feature, current_value, shap_contribution, explanation), 변수별 SHAP | 실제 (배포 모델 + SHAP) |
| `/fairness` | GET | 성별·연령대 DI Ratio, Equalized Odds (TPR/FPR 차이), 집단별 승인율 | 실제 (`reports/fairness/fairness_metrics.json`) |
| `/fairness/mitigation` | GET | Mitigation 전/후 비교 (적용 후 = 가중치 재학습, 성능 변화는 `note`) | 실제 (`reports/fairness/mitigation.json`) |
| `/metrics` | GET | AUC, KS, Precision, Recall, F1, 혼동행렬, ROC·PR 곡선 (승인 기준 지점 포함), 등급표 | 실제 (`reports/final_summary.json`, 곡선은 `reports/test_curves.json`) |
| `/anova` | GET | One-way ANOVA 2종 (F, p, η²), Tukey HSD | 실제 (`reports/cv_fold_auc.csv`) |
| `/explain/global` | GET | 전역 SHAP 중요도 (대시보드용) | 실제 (Top 10, `reports/shap_global_top10.csv`) |
| `/explain/global/summary-plot` | GET | SHAP Summary Plot 이미지 (상위 15개, PNG, `lang=ko\|en`, 대시보드 XAI 분석 메뉴용) | 실제 (`reports/figures/13_shap_summary_*.png`) |
| `/features` | GET | 입력 변수 설명·범위·기본값 (대시보드 입력 폼용) | 실제 |
| `/recourse` | POST | DiCE 승인 경로: 거절 고객이 바꿀 수 있는 변수 3개 이하를 기간(`horizon`, 6/9/12/18/24개월, 기본 18) 안에 바꿔 495점에 닿는 방법 (변수별 현재값·목표값·기간, 경로 후 점수). 경로를 이렇게 정한 이유 (`summary`) 와 항목별 이유 (`why`: 이것만 바뀔 때와 빠질 때의 점수) 를 일반인도 이해할 수 있는 말로, 경로를 따랐을 때 승인 가능성 (`approval_probability`), 경로가 없으면 막는 항목 (`blockers`). 약 0.5초 | 실제 (배포 모델 + DiCE) |
| `/recourse/summary` | GET | 기간별 경로 커버리지 (test 세트 거절자, 씬파일러 구분, 많이 쓰인 경로), 목표 90% 충족 여부 | 실제 (`reports/recourse/summary.json`) |
| `/lifecycle/review` | POST | 고객 한 명의 승인 후 관리: 신청 점수로 첫 한도 (일반 1,000만 원, 소액 200만 원, 거절), 12개월 이용 기록 (`months`: 연체 단계, 한도 사용률, 통신비·공과금 납부, 소비 일관성) 으로 B-score 재평가, 등급별 조치와 새 한도, 이유 (점수를 가장 많이 낮춘 기록), 다음 재평가를 위한 개선 안내 (기간, 유지할 사용 잔액, B-score 를 다시 학습해도 경로가 유지되는 비율). 약 0.2초 | 실제 (배포 모델 + B-score 파일, 이용 기록은 입력값) |
| `/lifecycle/presets` | GET | 12개월 이용 기록 예시 3종 (성실 상환형, 보통형, 악화형) | 설정 (`configs/config.yaml` 의 `api.lifecycle_presets`) |
| `/lifecycle/summary` | GET | 승인 후 관리 (B-score): 한도 구간과 시나리오별 승인율, 점수 구간별 손익분기 금리, 소액 구간 AUC (A-score vs B-score), 12개월 차 조치와 이후 부도율, 개선 안내 도달률 (6·12개월, 통신비·공과금 정시 납부 없이), 안내 예시, 공정성 (시드 20개, 무작위 기준선) | 실제 요약 (`reports/lifecycle/stage1~3_summary.json`, 이용 기록은 시뮬레이션) |

- 고객 입력 JSON 의 키는 학습 데이터 컬럼명이다 (예: `NumberOfTimes90DaysLate`). 값이 `null` 이면 학습 데이터 중앙값으로
  대체되며, 원시 입력에는 학습 때와 같은 정제 규칙(특수코드 96/98, 소득 결측·0, 사용률 이상치)이 적용된다 (`src/models/predictor.py`).
- 거절 사유의 `shap_contribution` 은 과제 예시처럼 승인 방향 기준이다 (음수 = 거절 쪽). 비교 기준은 학습 데이터 중앙값이다.
- `/predict` 응답 시간은 약 0.03초다 (모델과 SHAP explainer 는 서버 시작 때 미리 불러온다).
- **경로를 따라도 승인은 보장되지 않는다.** `approval_probability` 는 배포 모델 설정을 (같은 연령대 가중치로) train+validation 의 80% 로 20번 다시 학습해, 18개월 경로 (test 거절자 2,657개) 를 몇 % 의 모델이 승인하는지 본 값이다 (경로 점수에 따른 증가 곡선, `python -m src.models.path_robustness`, 결과 `reports/recourse/approval_probability.json`). 평균 89.3%, 점수 495~499 경로는 84.9%, 540 이상은 99.9%, 20개 모델 모두 승인한 경로는 45.9% 다 (v1.0: 92.1%, 88.7%, 100%, 49.0%). 모델을 재학습하거나 경로를 다시 계산하면 다시 돌린다.
- `/recourse` 의 기본 기간은 18개월 (`api.recourse_default_horizon`) 이며, 대시보드는 이 기간으로 고정한다. v1.0 에서는 경로 커버리지가 목표 90% 를 처음 넘는 기간이었지만 (91.2%), v2.0 에서는 89.98% 로 목표에 조금 못 미치고 24개월이 90.5% 다 (팀 결정 필요). 시간 의존 변수 (예: 건강보험 납부 개월수) 의 설명은 행동을 권하지 않고 기간만 말한다 (`configs/actionability.yaml` 규칙).
- `/recourse` 는 `src/explainer/recourse.py` (DiCE) 의 함수를 그대로 써서 배치 실행과 같은 규칙으로 찾는다. 같은 입력이면 같은 경로가 나온다 (시드 고정). `/recourse/summary` 의 `model_match` 가 false 면 거절자 수가 지금 배포 모델과 달라 `python -m src.explainer.recourse` 를 다시 돌려야 한다.
- ANOVA 검증 정의(집단, 필터, 라벨)는 `configs/config.yaml` 의 `statistics.anova` 에서 바꿀 수 있다.
- `/lifecycle/summary` 는 `python -m src.lifecycle` 이 미리 계산한 요약 파일만 읽는다 (lifecycle 코드를 실행하지 않고, MLflow 도 쓰지 않는다). 계좌별 기록 (`data/processed/lifecycle_*.csv`) 은 커밋하지 않으므로 요약 수준만 보여준다. 금리와 법정 최고금리 가정은 `configs/lifecycle.yaml` 에서 읽는다. `model_match` 가 false 면 요약을 계산한 모델이 최근 학습 결과와 달라 `python -m src.lifecycle` 을 다시 돌려야 한다. 대시보드의 **승인 후 관리** 메뉴는 여기서 한도 구간, 금리, 등급별 조치 규칙만 읽는다.
- `/lifecycle/review` 는 `src.lifecycle` 의 함수 (한도 구간, 기록 → B-score 입력, 등급별 조치, 이유, 개선 경로) 와 `python -m src.lifecycle` 이 저장한 B-score 파일을 그대로 써서 전체 분석과 같은 규칙으로 계산한다. 개선 안내는 전체 분석의 `build_guidance` 와 같은 경로, 유지율, 문구를 내되 고른 경로 하나만 재학습 모델로 다시 매겨 빠르다 (같은 결과인지 테스트가 확인한다). B-score 파일이 없거나 다른 배포 모델 기준이면 503 이다. B-score 는 시뮬레이션 기록으로 학습했으므로 결과는 설명용이다. 대시보드 **승인 후 관리** 메뉴에서 고객 심사 메뉴의 고객으로 첫 한도, 12개월 기록 (예시를 고른 뒤 표에서 수정), 재평가 결과 (조치, 이유, 개선 방법) 를 차례로 본다. 고객 심사 메뉴의 **소액 한도 예시** 는 승인선 바로 위 고객 (493점) 이다.

## 모델 결과 (공식: 테스트 세트, 배포 모델 `models/xgboost_v2.0.joblib`)

XGBoost, 변수 21개, 불균형 처리 없음, 단조 제약 13개, **연령대 가중치 재학습** (편향 완화, v2.0). train + validation 으로 학습하고 15% 테스트 세트에서 한 번만 평가. 95% 부트스트랩 구간. 완화 전 v1.0 은 `models/xgboost_v1.0.joblib`, `reports/final_summary_v1.0.json` 으로 보관한다.

| 과제 목표 | v2.0 (배포) | v1.0 (완화 전) |
| --- | --- | --- |
| AUC ≥ 0.78 | 0.946 (0.940~0.950) | 0.949 |
| KS ≥ 0.28 | 0.745 (0.730~0.764) | 0.760 |
| 씬파일러 AUC 향상 ≥ +0.03 | +0.078 (+0.058~+0.100) | +0.071 |
| PSI < 0.1 | 0.0003 | 0.0004 |
| 단조 제약으로 인한 AUC 손실 ≤ 0.01 | 0.0000 (validation) | 0.0000 |
| 연령대 EO 격차 ≤ 0.10 | **0.025** | 0.121 (미달) |
| 연령대 DI 0.8~1.25 | 0.912 | 0.832 |

**이 수치는 낙관적이다.** 시뮬레이터가 테스트 세트를 포함한 모든 행에 실제 결과를 사용하며 (과제 예시와 같은 방식),
과제 변수 각각이 단독으로 AUC 0.80~0.84 에 도달한다. 현실적인 기준은 GMSC 만 사용한 모델이다
(CV AUC 0.864, 씬파일러 테스트 AUC 0.861). [reports/model_report_ko.md](reports/model_report_ko.md) 참고.

## 환경 변수

`.env.example` 을 `.env` 로 복사해 사용한다. 모델·비즈니스 설정값은 `configs/*.yaml` 에서 관리한다 (아래 설정 파일 참고).

| 변수 | 기본값 | 설명 |
| --- | --- | --- |
| `API_PORT` / `DASHBOARD_PORT` / `MLFLOW_PORT` / `JUPYTER_PORT` | 8000 / 8501 / 5000 / 8888 | 호스트 측 포트 |
| `BIND_ADDRESS` / `BIND_ADDRESS_V6` | `127.0.0.1` / `::1` | API·대시보드·MLflow 포트를 열 주소 (IPv4 / IPv6). `0.0.0.0` / `::` 이면 같은 네트워크의 다른 기기에서도 접속. IPv6 도 여는 이유는 Windows 의 `localhost` 가 `::1` 을 먼저 시도해서, IPv4 만 열면 요청마다 약 2초 늦어지기 때문 (JupyterLab 은 항상 이 PC 에서만) |
| `MLFLOW_WORKERS` / `MLFLOW_SERVER_ENABLE_JOB_EXECUTION` | `1` / `false` | MLflow 서버 워커 수와 GenAI 작업 실행. MLflow 3 기본값(4 / true)은 쉬고 있을 때도 약 2.2GB, 이 설정은 약 350MB |
| `API_URL` | `http://localhost:8000` | 대시보드가 호출할 API 주소 (컨테이너에서는 `http://api:8000`) |
| `MLFLOW_TRACKING_URI` | `http://localhost:5000` | MLflow 서버 주소 (컨테이너에서는 `http://mlflow:5000`). 학습 스크립트는 셸 환경 변수를 읽으며, 없거나 폴더 경로면 로컬 `mlruns/` |
| `MODEL_NAME` / `MODEL_VERSION` | `xgboost` / `v2.0` | API 가 로드할 모델 → `models/xgboost_v2.0.joblib` (`v1.0` 은 완화 전 모델) |
| `MODEL_DIR` / `DATA_DIR` / `REPORTS_DIR` | `models` / `data` / `reports` | 프로젝트 루트 기준 상대 경로 |
| `CONFIG_PATH` | `configs/config.yaml` | 공통 설정 파일 (과제 임계값, XAI·공정성·통계) |
| `LOG_LEVEL` | `INFO` | 로그 레벨 |
| `PYTHON_VERSION` | `3.12` | Docker 이미지 Python 버전 |
| `REQUIRE_DATA` | `0` | `1` 이면 데이터가 필요한 테스트가 건너뛰지 않고 실패 |
| `KAGGLE_USERNAME` / `KAGGLE_KEY` | - | Kaggle 데이터 다운로드용 ([data/README.md](data/README.md)) |
| `JUPYTER_TOKEN` | `xai-dev` | JupyterLab 접속 토큰 |

## 설정 파일 (모든 설정은 코드가 아니라 여기에 있음)

| 파일 | 내용 |
| --- | --- |
| `configs/config.yaml` | 과제 성능 목표, 면책 조항, XAI(Top 15, 거절 사유 5개), 공정성(보호 속성, DI 0.8~1.25, EO 0.10, Mitigation 대상·기준점 후보·API 표시 방법), 통계(α, η² 기준) |
| `configs/data.yaml` | 정제 규칙 (특수코드, 사용률 기준, 최소 연령) |
| `configs/simulator.yaml` | 대안 변수 8개 (분포, 관측·잠재 상관 목표, 공통 요인), 신용 연결, `thin_filer_ratio` / `thin_filer_mode` / `bias_ratio`, 씬파일러 규칙, 연령대 |
| `configs/actionability.yaml` | 변수별 조치 가능성 분류, 방향, 단위, 허용 범위, 단조 부호, `dice_vary`, `model_feature`, 비고 (한국어, 영어) |
| `configs/train.yaml` | 분할 (70/15/15), 교차검증 (5 × 5겹), 모델 비교 조합, 하이퍼파라미터, 선정 규칙, 모델 버전, MLflow 실험, Model Registry 이름·alias |
| `configs/scoring.yaml` | PD → 점수(0~1000), 등급 A~E, 승인 규칙 (점수 475 이상), 경로 목표 (495) |
| `configs/german.yaml` | German Credit 보조 모델 |
| `configs/lifecycle.yaml` | 승인 후 관리: 한도 구간·금액, 이용 기록 시뮬레이터 (Taiwan 보정 근거 포함), B-score 입력, 등급별 조치, 손익 가정, 손익분기 금리, 개선 안내 (기간, 여유 점수), 공정성 시드 점검 |

## 디렉토리 구조

```
.
├── .github/                 # PR·이슈 템플릿, workflows/tests.yml (CI: PR 마다 pytest)
├── configs/                 # 설정 YAML (위 표)
├── data/                    # raw/ · processed/ (git 미추적, data/README.md 참고)
├── docs/                    # 실험 리포트 PDF (한·영) 와 원본 .md (빌드: notebooks/experiment_report.py)
├── mlflow_data/             # MLflow 서버 DB·아티팩트 (docker 볼륨, git 미추적)
├── mlflow_seed/             # MLflow 스냅샷 (처음 시작할 때 빈 mlflow_data/ 로 복사)
├── models/                  # 학습된 모델 ({algorithm}_v{version}.joblib, 예: xgboost_v2.0.joblib), B-score (bscore_xgboost_v2.0.joblib)
├── notebooks/               # EDA·시뮬레이터·모델·점검 보고서 스크립트 (src/ 는 이것에 의존하지 않음)
├── reports/                 # 보고서(한국어·영어), figures/, 결과표, 조치 가능성 Excel, 팀 인계 파일
├── src/
│   ├── config.py            # 환경 변수(.env) + configs/config.yaml 로더
│   ├── utils/               # 로거 등 공통 유틸
│   ├── data/                # loader, preprocessor, simulator, features(씬파일러 판정), actionability_table
│   ├── models/              # train, evaluate, scoring, german, registry(Model Registry 등록), predictor(서빙), curves(test ROC·PR 곡선)
│   ├── explainer/           # shap_explainer (TreeExplainer), reasons (거절 사유 문장), global_shap (전역 그림), waterfall (개별 고객 그림)
│   ├── fairness/            # DI Ratio, Equalized Odds, Bias Mitigation
│   ├── statistics/          # anova.py (One-way ANOVA, η², Tukey HSD)
│   ├── lifecycle/           # 승인 후 관리: 한도 구간, 이용 기록 시뮬레이터, B-score, 개선 안내, 공정성·ANOVA 점검
│   ├── api/                 # FastAPI (main.py, schemas.py, reports.py, dummy.py)
│   └── dashboard/           # Streamlit (app.py, api_client.py)
├── tests/                   # pytest 단위 테스트
├── Dockerfile               # 멀티 스테이지: mlflow / api / dashboard / dev
├── docker-compose.yml       # API + Dashboard + MLflow (+ dev 프로필)
├── requirements.txt         # 런타임 의존성 (버전 고정)
├── requirements-dev.txt     # 개발 도구 (pytest, jupyterlab, ruff)
├── requirements-dashboard.txt  # 대시보드 이미지 전용 (ML 라이브러리 제외)
├── pyproject.toml           # pytest·ruff 설정
├── setup.sh / setup.bat     # Docker 없이 로컬 가상환경 설정
└── .env.example             # 환경 변수 템플릿
```

`mlruns/` (로컬 MLflow 저장소) 는 git 에서 제외되며 `python -m src.models.train` 으로 다시 만든다.

## 보고서

| 주제 | 보고서 |
| --- | --- |
| **최종 실험 리포트 (아래 보고서를 한 권으로)** | [docs/experiment_report.pdf](docs/experiment_report.pdf), 원본 [docs/experiment_report_ko.md](docs/experiment_report_ko.md) |
| 데이터 정제와 씬파일러 정의 | [reports/data_report_ko.md](reports/data_report_ko.md) |
| 탐색적 분석 | [reports/eda_report_ko.md](reports/eda_report_ko.md) |
| 대체 데이터 시뮬레이터 | [reports/simulator_report_ko.md](reports/simulator_report_ko.md) |
| 모델 비교, 테스트 결과, SHAP, 점수 체계 | [reports/model_report_ko.md](reports/model_report_ko.md) |
| 점검 (경로, 공정성, 안정성, 민감도) | [reports/audit_report_ko.md](reports/audit_report_ko.md) |
| 공정성 검증과 Bias Mitigation | [reports/fairness_report_ko.md](reports/fairness_report_ko.md) |
| XAI (SHAP 전역·지역 해석, 거절 사유) | [reports/xai_report_ko.md](reports/xai_report_ko.md) |
| DiCE 승인 경로 (기간별 비교) | [reports/recourse_report_ko.md](reports/recourse_report_ko.md) |
| 승인 후 관리 (B-score, 개선 안내) | [reports/lifecycle_report_ko.md](reports/lifecycle_report_ko.md) |
| MLflow 안내 | [reports/mlflow_schema_ko.md](reports/mlflow_schema_ko.md) |
| ANOVA 인계 | [reports/anova_handoff_ko.md](reports/anova_handoff_ko.md) |
| ANOVA 통계 검증 결과 | [reports/anova_report_ko.md](reports/anova_report_ko.md) |
| German Credit 보조 모델 | [reports/german_report_ko.md](reports/german_report_ko.md) |
| 조치 가능성 표 | `reports/actionability_table_ko.xlsx` (YAML 에서 생성, 직접 수정 금지) |

모든 보고서는 영어 버전(`_en`)도 있다. 최종 실험 리포트(PDF)는 이 보고서들을 장으로 묶고 요약, 실험 설계, 시스템 구현, 결론을 더한 것이다.
다시 만드는 방법은 `notebooks/experiment_report.py` 의 설명에 있다 (dev 컨테이너에서 그림 16~19와 HTML, 호스트 Chrome 으로 PDF).

## 팀원 연계 (인계 기록과 남은 결정)

**모두:** `data/processed/split.csv` (row_id, split) 가 train / validation / test 를 정한다. 기준점과 공정성 완화는 **validation** 에서 조정하고 **test** 에서 보고한다.

**채민규 (공정성, SHAP, DiCE, 비용 함수, ANOVA)**
- `configs/actionability.yaml` 과 Excel: DiCE 가 바꿀 수 있는 변수(`dice_vary`), 방향, 단위, 허용 범위, 난이도, 단계당 개월. `spending_consistency` 의 단위, 난이도, 기간은 멘토 검토가 필요한 팀 가정이다.
- 경로 목표: 점수 495 (`recourse_target_score`), 승인은 475 유지. 495 를 목표로 한 경로는 재학습해도 86.6% 가 승인을 유지한다 (v1.0: 90.8%).
- **거절 사유:** 권장 불가 변수 (SHAP 1위·2위인 `regular_payment_count`, `app_login_frequency` 와 대출·신용한도 수, 부동산 담보대출 수), 불변 변수 (연령 등), 감소 불가 변수 (과거 연체 횟수) 는 조언이 아니라 "참고(변경 불가)" 로만 표시한다 (`configs/config.yaml` 의 `explainer.reference_only_classes`). 시간 의존 경로는 기다리는 기간으로 표현한다.
- **공정성 (v2.0 에 적용, 2026. 11. 26. 팀 회의):** 배포 모델 `xgboost_v2.0` 은 연령대 가중치 재학습으로 학습했다. 연령대 EO 격차가 0.121 (v1.0, 목표 0.10 미달) 에서 0.025 로 줄었다 (AUC 0.9492 → 0.9458). 연령대별 기준점 방식도 0.039 로 통과하지만 결정에 나이를 직접 써서 비교로만 남겼다. `src.fairness.mitigation` 은 v1.0 (적용 전, `fairness.mitigation.baseline_model`) 과 배포 모델 v2.0 (적용 후) 을 비교한다. DiCE 경로, 승인 유지 확률, SHAP 그림, 점검(audit) 은 v2.0 기준으로 다시 계산했다. Two-way ANOVA 는 모델 비교 단계 CV 결과를 쓰므로 바뀌지 않는다. [reports/fairness_report_ko.md](reports/fairness_report_ko.md) 참고.
- **DiCE 경로 (v2.0 기준 완료, 기간 결정은 미결):** `python -m src.explainer.recourse` 로 테스트 세트 거절자 2,953명에게 기간별 경로를 찾는다 (genetic, 변수 3개 이하, 목표 495, 소득이 오르면 부채비율을 다시 계산). 커버리지는 6개월 69.8%, 9개월 81.7%, 12개월 87.3%, 18개월 89.98%, 24개월 90.5% 로, 목표 90% 는 24개월에서만 통과한다 (v1.0: 69.5 / 81.0 / 87.9 / 91.2 / 91.8%, 18개월부터 통과). 어느 기간이든 경로 소요 기간 중앙값은 5~6개월이다. 주 지표로 쓸 기간은 팀 결정이다. [reports/recourse_report_ko.md](reports/recourse_report_ko.md) 참고.
- ANOVA (완료): 피처 그룹별 (η² 0.98, 통합 > 대안 > 전통) 과 알고리즘별 (통합 피처끼리 비교, 트리 모델이 LR 보다 AUC 0.002 높음) 모두 p < 0.05, Tukey HSD 수행. [reports/anova_report_ko.md](reports/anova_report_ko.md). 데이터: `reports/cv_fold_auc.csv`, [reports/anova_handoff_ko.md](reports/anova_handoff_ko.md).
- 실제 성별 점검: `reports/german/oof_predictions.csv` ([reports/german_report_ko.md](reports/german_report_ko.md) 참고).
- **API·대시보드 연결 지점:** 거절 사유 `src/explainer/reasons.py`, ANOVA `src/statistics/anova.py` 는 1차 구현이다 (자유롭게 수정). `/fairness` 와 `/fairness/mitigation` 은 `src/fairness` 의 결과 파일을 읽는다 (적용 후로 보여줄 방법은 `configs/config.yaml` 의 `fairness.mitigation.api_method`).

**윤제진 (MLflow, Docker, FastAPI, Streamlit)**
- [reports/mlflow_schema_ko.md](reports/mlflow_schema_ko.md): 실험 (알고리즘별, final, audit), 지표 키, 입력 열 21개, 모델 불러오는 방법. 모든 모델 아티팩트에 signature 와 input example 이 있으며, 서빙 모델은 확률을 반환한다 (1번 열 = PD).
- **Model Registry:** `python -m src.models.registry` 가 실험 `nextstep-final` 의 최신 `stage=final` 실행을 `xai-credit-scoring` 으로 등록한다. MLflow 3 에서 stage 는 deprecated 이므로 alias 를 쓴다. 헌장 목표(AUC, KS, 씬파일러 lift, PSI, 단조 손실)를 모두 충족하면 `production`, 하나라도 미달이면 `staging` 이며, `staging` 은 기존 `production` 버전을 바꾸지 않는다. 과제 문구("Production 또는 Staging 태그")에 맞춰 버전에 `stage` 태그(`Production` / `Staging`)도 붙이고, alias 가 새 버전으로 옮겨 가면 이전 버전은 `Archived` 가 된다. 같은 실행을 다시 등록하면 새 버전을 만들지 않는다. 설정은 `configs/train.yaml` 의 `mlflow.registry`, 불러오기는 `mlflow.pyfunc.load_model("models:/xai-credit-scoring@production")`.
- MLflow 서버에 실험과 등록 모델을 남기려면 dev 컨테이너에서 학습과 등록 명령을 다시 실행한다 (위 실행 방법 2).
- API 는 `MODEL_NAME` / `MODEL_VERSION` 으로 `models/xgboost_v2.0.joblib` 을 로드한다 (버전은 `configs/train.yaml`, `/health` 용으로 `reports/final_summary.json` 에도 있음). PD → 점수·등급·승인 변환은 `src/models/scoring.py` 를 사용한다.

## 한계

- **시뮬레이션 편향:** 과제 예시처럼 시뮬레이터가 테스트 세트를 포함한 모든 행에 타깃을 사용한다. GMSC 만 사용한 결과가 현실적인 기준이다.
- **상관 규칙:** 과제 변수 5개는 관측 r = −0.32 로 보정된다 (체크리스트는 `df.corr()` 로 확인). 그래서 각각이 어떤 실제 신용 변수보다 강하다. r = −0.50 에서는 변수 간 0.60 상한을 지킬 수 없다.
- **공정성:** 배포 모델 (v2.0, 가중치 재학습) 은 연령대 EO 목표를 통과한다 (0.025, v1.0 은 0.121). 성별은 시뮬레이션 값이고, EO 격차에는 신뢰구간이 없다. 재학습 시 기준점 근처 결정의 27.9% 가 뒤바뀐다 (v1.0: 26.8%).
- **PSI** 는 같은 모집단의 무작위 표본을 비교하므로 구조적으로 0 에 가깝고, GMSC 에는 drift 검증용 날짜가 없다.
- **과제의 씬파일러 규칙** (연체 컬럼 2개 이상 결측 또는 카드 이력 12개월 미만) 은 원본 GMSC 에서 0% 를 판정하므로 대리 기준을 사용한다 (`is_thin_filer_mission` 은 구현되어 있음, 데이터 보고서 참고).
- 등급 기준, 승인 규칙, 경로 비용은 금융기관 값이 아닌 팀의 가정이다.
- German Credit 은 별도의 작은 모델이며 (1,000행, 미혼 여성 없음) GMSC 와 수치를 비교할 수 없다.

## 협업 규칙

- **브랜치**: `main` 은 항상 실행 가능한 상태로 유지하고, 작업은 `feat/<주제>`, `fix/<주제>`, `docs/<주제>` 브랜치에서 한다.
- **이슈 → PR**: 큰 작업은 이슈로 나눌 수 있다 (`.github/ISSUE_TEMPLATE`, PR 본문에 `closes #이슈번호`). 이번 프로젝트는 이슈 대신 PR 본문에 작업 내용과 검증 결과를 적었다.
- **CI**: PR 마다 GitHub Actions 가 `pytest` 를 실행한다. 통과한 PR 만 `main` 에 병합한다.
- **커밋 메시지**: `feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `chore:`, `build:` 접두어를 사용한다.
- **설정값**: 포트·경로·임계값은 `.env` 또는 `configs/*.yaml` 에 두고 코드에 하드코딩하지 않는다.
- **문서**: README 와 `reports/*.md` 는 한국어·영어 두 버전을 두고 면책 조항을 넣는다 (`tests/test_docs.py` 가 검사).

## 개발 이력

모든 변경은 기능별 브랜치 → PR → CI 통과 → `main` 병합 순서로 들어갔다. PR 20개는 모두 병합되었다 (2026-12-07 기준, 열린 이슈 없음).

<details>
<summary>병합된 PR 20개</summary>

| PR | 병합일 | 내용 |
| --- | --- | --- |
| [#1](https://github.com/20211557/XAI_ACSS/pull/1) | 2026-10-18 | 데이터·시뮬레이터·모델링 레포 (nextstep-modeling) 통합 |
| [#2](https://github.com/20211557/XAI_ACSS/pull/2) | 2026-10-18 | 과제 명세 API 엔드포인트 7개와 대시보드 5개 탭 |
| [#3](https://github.com/20211557/XAI_ACSS/pull/3) | 2026-10-20 | API·대시보드 main 반영, 팀원 연계 점검 수정 |
| [#4](https://github.com/20211557/XAI_ACSS/pull/4) | 2026-10-20 | GitHub Actions CI (PR 마다 pytest) |
| [#5](https://github.com/20211557/XAI_ACSS/pull/5) | 2026-10-20 | MLflow Model Registry 등록 (alias production / staging) |
| [#6](https://github.com/20211557/XAI_ACSS/pull/6) | 2026-10-20 | Linux dev 컨테이너 재학습 산출물 (MLflow 서버, Model Registry) |
| [#7](https://github.com/20211557/XAI_ACSS/pull/7) | 2026-10-30 | 공정성 지표·Bias Mitigation, ANOVA 검증 2 수정, SHAP 전역 그림과 XAI 리포트 |
| [#8](https://github.com/20211557/XAI_ACSS/pull/8) | 2026-11-02 | MLflow 스냅샷 (새 clone 에서도 실험과 등록 모델 표시) |
| [#9](https://github.com/20211557/XAI_ACSS/pull/9) | 2026-11-14 | SHAP Waterfall 이미지, 대시보드 Summary Plot, 실제 test ROC·PR 곡선 |
| [#10](https://github.com/20211557/XAI_ACSS/pull/10) | 2026-11-16 | MLflow 메모리 절감, 포트를 이 PC 로 제한, API 의 MLflow 의존 제거 |
| [#11](https://github.com/20211557/XAI_ACSS/pull/11) | 2026-11-23 | DiCE 기간별 승인 경로, Bias Mitigation 기준점 선택 수정 |
| [#12](https://github.com/20211557/XAI_ACSS/pull/12) | 2026-11-23 | Registry 버전 stage 태그, MLflow UI 보는 법 |
| [#13](https://github.com/20211557/XAI_ACSS/pull/13) | 2026-11-23 | 대시보드 Bias Mitigation 비교에 배포 모델 미적용 표시 |
| [#14](https://github.com/20211557/XAI_ACSS/pull/14) | 2026-11-25 | DiCE 승인 경로를 API·대시보드에 연결 (설명, 승인 가능성) |
| [#15](https://github.com/20211557/XAI_ACSS/pull/15) | 2026-11-29 | 보너스 Two-way ANOVA (세그먼트 × 피처 구성) |
| [#16](https://github.com/20211557/XAI_ACSS/pull/16) | 2026-11-30 | 편향 완화 모델 재학습 v2.0 (연령대 가중치 재학습) |
| [#17](https://github.com/20211557/XAI_ACSS/pull/17) | 2026-12-04 | MLflow 최종 실행 이름에 모델 버전 (v1.0, v2.0 구분) |
| [#18](https://github.com/20211557/XAI_ACSS/pull/18) | 2026-12-06 | 승인 후 관리 (소액 승인, B-score 재평가, 사유·개선 안내) |
| [#19](https://github.com/20211557/XAI_ACSS/pull/19) | 2026-12-06 | 승인 후 관리 요약 API 와 대시보드 탭 |
| [#20](https://github.com/20211557/XAI_ACSS/pull/20) | 2026-12-07 | 고객별 승인 후 관리 (12개월 차 재평가) 와 대시보드 사이드바 메뉴 |

</details>

## 진행 현황

<details>
<summary>권장 구현 순서 체크리스트</summary>

- [x] 1. Docker 기반 개발 환경 구축 (Python 3.12, 필수 라이브러리)
- [x] 2. Git 레포지토리 생성 및 프로젝트 구조 설계
- [x] 3. 공개 데이터셋 다운로드 및 EDA (Give Me Some Credit)
- [x] 4. 대안 데이터 시뮬레이터 설계 및 구현
- [x] 5. 씬파일러/씩파일러 레이블링 로직 구현
- [x] 6. 전처리 파이프라인 개발 (결측치, 정규화, 인코딩)
- [x] 7. Stratified Train/Valid/Test 분할
- [x] 8. MLflow 설정 및 실험 추적 환경 구축
- [x] 9. Logistic Regression 베이스라인 모델 학습 (MLflow 로깅)
- [x] 10. XGBoost, LightGBM 모델 학습 (하이퍼파라미터는 비교 공정성을 위해 고정, `configs/train.yaml`)
- [x] 11. 불균형 처리 기법 비교 (class_weight, SMOTE)
- [x] 12. 5-Fold Cross-Validation 및 성능 평가
- [x] 13. AUC-ROC, KS 통계량 계산 모듈 개발
- [x] 14. 씬파일러 집단 대안 데이터 효과 분석
- [x] 15. ANOVA 통계 검증 모듈 개발 (2가지 검증 + Tukey HSD) · `src/statistics/anova.py`, [리포트](reports/anova_report_ko.md)
- [x] 16. SHAP TreeExplainer 적용 및 전역 해석 시각화 · `src/explainer/global_shap.py`: Summary Plot (상위 15개), Dependence Plot 4개 (`reports/figures/13_*`, `14_*`). 대시보드 XAI 분석 메뉴에 Summary Plot 이미지 (API 로 전달)
- [x] 17. SHAP 지역 해석 (Force Plot, Waterfall) 구현 · `src/explainer/waterfall.py`: 예시 고객 Waterfall Plot 이미지 (`reports/figures/15_*`). 대시보드는 입력한 고객의 Waterfall
- [x] 18. 거절 사유 Top 5 자동 생성 로직 개발
- [x] 19. 공정성 지표 계산 모듈 (DI Ratio, Equalized Odds) · `src/fairness/metrics.py`
- [x] 20. Bias Mitigation 구현 (Reweighting, Threshold Adjustment) · `src/fairness/mitigation.py`, [리포트](reports/fairness_report_ko.md)
- [x] 21. FastAPI 서버 구현 (7개 엔드포인트) · ROC·PR 곡선은 test 세트 실제 점수 (`src/models/curves.py`)
- [x] 22. Pydantic 스키마 정의 및 Swagger UI 설정
- [x] 23. Streamlit 대시보드 구현 (왼쪽 사이드바 메뉴 6개: 고객 심사, XAI 분석, 승인 후 관리, 공정성, 모델 성능, 통계 검증). 고객 심사 메뉴에서 거절되면 DiCE 승인 경로 (18개월 고정) 와 그 근거를 바로 보여준다 (`POST /recourse`). 승인 후 관리 메뉴는 고객 한 명의 첫 한도 → 12개월 기록 → 12개월 차 재평가와 이유·개선 안내를 쉬운 말로 보여준다 (`POST /lifecycle/review`)
- [x] 24. API ↔ 대시보드 연동 테스트
- [x] 25. pytest 유닛 테스트 10개 이상 작성
- [x] 26. docker-compose.yml 작성 및 통합 테스트 (API + Dashboard + MLflow)
- [x] 27. 실험 리포트(PDF) 20페이지 이상 작성 · [docs/experiment_report.pdf](docs/experiment_report.pdf) (70쪽, 영어판 71쪽), `notebooks/experiment_report.py`
- [x] 28. README.md 완성, GitHub Issue/PR 정리, 최종 점검 · [최종 결과물](#최종-결과물), [개발 이력](#개발-이력)

</details>

## 데이터 출처

- GMSC: Kaggle "Give Me Some Credit" (주 데이터, 재배포 금지이므로 각자 내려받음).
- German Credit: Hofmann, H. (1994). Statlog (German Credit Data) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5NC77 (CC BY 4.0).
- UCI Taiwan (승인 후 이용 기록 시뮬레이터 보정): Yeh, I-C. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H (CC BY 4.0).
