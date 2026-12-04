# MLflow 안내 (서빙과 레지스트리 작업용)

> 교육용으로만 사용합니다. 실제 금융 의사결정에 사용하지 마십시오.

## 실행 기록 위치

- **기록 위치:** 환경 변수 `MLFLOW_TRACKING_URI`.
  - **설정하지 않거나 폴더 경로인 경우** (예: `./mlruns`): 프로젝트 루트 기준 `mlruns/mlflow.db` (로컬 SQLite), 아티팩트는 `mlruns/artifacts/`. MLflow 3.16이 일반 폴더 백엔드를 받지 않아 폴더 안에 데이터베이스를 둡니다.
  - **URI인 경우** (예: `http://mlflow:5000`): 그대로 사용하며, 아티팩트 위치는 서버가 정합니다.
- **docker-compose 안에서는:** `MLFLOW_TRACKING_URI`를 compose의 MLflow 서버로 설정하고 **학습을 다시 실행**하십시오 (`python -m src.models.train --stage all`, 약 15~25분, 시드 고정). 로컬 `mlruns/` 폴더를 컨테이너로 복사하지 마십시오. 그 데이터베이스는 만들어진 컴퓨터의 **절대** 아티팩트 경로를 저장하므로 아티팩트를 찾을 수 없습니다.
- **compose 서버의 스냅샷:** 서버 저장소 `mlflow_data/`는 git에서 제외되지만, 같은 내용의 스냅샷 `mlflow_seed/`를 커밋해 두었습니다. 서버는 처음 시작할 때 저장소가 비어 있으면 이 스냅샷을 복사합니다 (README 실행 방법 1). 서버 저장소의 아티팩트 경로는 서버 기준 상대 경로(`mlflow-artifacts:/...`)라 다른 컴퓨터에서도 그대로 동작합니다. 이 점이 로컬 `mlruns/`와 다릅니다.
- `mlruns/`는 git에서 제외됩니다. 로컬에서 보기: `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`.
- **UI 보는 법:** MLflow 3.16 UI는 처음 열면 GenAI 모드(트레이스 화면)라 실험이 비어 보입니다. 왼쪽 위에서 **Model training**을 한 번 누르면 브라우저가 기억합니다. 이 기본값은 브라우저 설정(`localStorage`의 `mlflow.workflowType`)이라 서버나 실험 태그로 바꿀 수 없습니다. 실행 목록 주소에 `?workflowType=machine_learning`을 붙이면 바로 학습 화면이 열립니다 (예: `http://localhost:5000/#/experiments/3/runs?workflowType=machine_learning`).

## 실험과 실행

| 실험 | 실행 | 실행 이름 형식 |
|---|---|---|
| `nextstep-lr` | 비교 실행 9개 | `lr__{features}__{resampling}` |
| `nextstep-lgbm` | 비교 실행 9개 + 단조 제약 실행 | `lgbm__...`, 단조: `lgbm__both__{resampling}__mono-{set}` |
| `nextstep-xgb` | 비교 실행 9개 + 단조 제약 실행 | `xgb__...`, 단조: `xgb__both__{resampling}__mono-{set}` |
| `nextstep-final` | 모델 버전마다 1개 (현재 v1.0, v2.0) | `{model}__both__{resampling}__mono-{set}[__platt]__final__v{model_version}`, 현재 `xgb__both__none__mono-full__final__v2.0` (v1.0은 `...__final__v1.0`). 이름 끝의 버전으로 실행 목록에서 구분합니다 |
| `nextstep-audit` | 점검 실행 (7단계) | |

값: features = `gmsc`, `alt`, `both`; resampling = `none`, `class_weight`, `smote`. 비교 실행은 **train** 분할 안의 5겹 교차검증, 단조 제약 실행은 **validation**에서 평가, 최종 실행은 train+validation으로 학습하고 **test**에서 한 번만 평가합니다 (분할은 `data/processed/split.csv`).

## 태그, 파라미터, 지표

- 태그: `step`, `stage` (compare / monotonic / final), `owner=wonbin`. 알고리즘별 최고 실행은 `best_of_algorithm=true`, 최종 실행은 `trained_on=train+validation`, `evaluated_on=test`.
- 파라미터: `model`, `feature_set`, `resampling`, `monotone_set`, `seed`, `n_splits`, `sim_b`, `data_md5`, `hp_` 접두사의 하이퍼파라미터. 최종 실행에는 `model_version`, `model_file`, `calibrated` 추가.
- 비교 실행: 폴드별 (`step` = 폴드) `auc`, `ks`, `thin_auc`, `psi`, `brier`, `precision`, `recall`, `f1`과 각각의 `*_mean` / `*_std`. `both` 실행에는 `thin_auc_gain_mean/std` 추가.
- 단조 제약 실행: `val_auc_unconstrained`, `val_auc_constrained`, `mono_auc_loss`와 `mono_auc_loss_ci_low/high`.
- 최종 실행: `test_auc`, `test_ks`, `test_thin_auc`, `test_thin_auc_lift`, `test_psi_trainval_vs_test`, `test_brier`, `test_precision`, `test_recall`, `test_f1`, `mono_auc_loss`, `approval_rate`, `approval_rate_thin`.
- 정밀도, 재현율, F1은 **부도를 양성 클래스**로 보며, "부도 예측" = `configs/scoring.yaml`의 고정 규칙(점수 475 미만)으로 거절된 경우입니다.

## 모델 아티팩트

- **알고리즘별:** 각 알고리즘의 최고 `both` 실행에 train 분할 전체로 다시 학습한 모델 아티팩트가 있습니다.
- **최종:** 최종 실행에 배포 모델이 있습니다 (`models/xgboost_v2.0.joblib`로도 저장, 모델 버전 2.0. v1.0 은 레지스트리 버전 1, 현재 Archived).
- 모든 아티팩트에 **signature** (입력 21열, 출력 = 확률 2열)와 **input_example** (변수 열의 학습 데이터 5행)이 있습니다.
- pyfunc는 클래스 라벨이 아니라 `predict_proba`를 반환하며, 1번 열이 PD입니다.
- MLflow는 skops로 저장하며, 모델 자신의 클래스를 저장 시 신뢰 목록에 넣었습니다 (imblearn.pipeline.Pipeline, numpy.dtype, xgboost.core.Booster, xgboost.sklearn.XGBClassifier).

```python
import mlflow
mlflow.set_tracking_uri("http://localhost:5000")             # compose 서버 (로컬: sqlite:///mlruns/mlflow.db)
model = mlflow.pyfunc.load_model("models:/xai-credit-scoring@production")
example = model.input_example                                 # 21열 DataFrame
pd_ = model.predict(example)[:, 1]                            # 부도 확률
```

실행 ID는 다시 학습할 때마다 바뀌므로 등록 모델의 alias로 불러오십시오 (아래 모델 레지스트리). 특정 실행의 모델은 `runs:/<run_id>/model`로 불러오며, 최종 실행은 실험 `nextstep-final`과 태그 `stage=final`로 찾습니다. PD를 점수, 등급, 승인으로 바꿀 때는 `src/models/scoring.py`와 `configs/scoring.yaml`을 사용합니다.

## 모델 레지스트리

- **등록:** 학습 후 `python -m src.models.registry`를 실행합니다 (dev 컨테이너: `docker compose --profile dev run --rm dev python -m src.models.registry`). 실험 `nextstep-final`에서 태그 `stage=final`인 최신 실행의 모델을 등록 모델 `xai-credit-scoring`의 새 버전으로 등록합니다. 같은 실행을 다시 등록하면 기존 버전을 그대로 씁니다.
- **alias:** MLflow 3에서 stage (Production / Staging)는 deprecated 이므로 alias를 씁니다. 헌장 목표를 모두 충족하면 `production`, 하나라도 미달이면 `staging`입니다. `staging`으로 등록해도 기존 `production` 버전은 바뀌지 않습니다.
- **stage 태그:** 과제 문구("Production 또는 Staging 태그")에 맞춰 버전 태그 `stage`도 붙입니다. alias `production`이면 `Production`, `staging`이면 `Staging`이고, alias가 새 버전으로 옮겨 가면 이전 버전은 `Archived`가 됩니다 (`configs/train.yaml`의 `mlflow.registry.stage_tag`).
- **헌장 목표:** `test_auc` ≥ 0.78, `test_ks` ≥ 0.28, `test_thin_auc_lift` ≥ 0.03, `test_psi_trainval_vs_test` < 0.1 (`configs/config.yaml`의 `performance_targets`), `mono_auc_loss` ≤ 0.01 (`configs/train.yaml`의 `monotonic.max_auc_loss`). 단조 제약이 없는 모델에는 마지막 항목을 적용하지 않습니다.
- **버전 태그:** `run_name`, `model_version`, `model_file`, `data_md5`, `test_auc`, `test_ks`, `charter_pass`, `charter_failed`, `stage`.
- 등록 모델 이름과 alias는 `configs/train.yaml`의 `mlflow.registry`에 있습니다. API는 레지스트리가 아니라 `models/xgboost_v2.0.joblib`을 불러옵니다.

## 입력 열 (21개, 이 순서, 모두 숫자, NaN 허용)

1. `RevolvingUtilizationOfUnsecuredLines`
2. `age`
3. `NumberOfTime30-59DaysPastDueNotWorse`
4. `DebtRatio`
5. `MonthlyIncome`
6. `NumberOfOpenCreditLinesAndLoans`
7. `NumberOfTimes90DaysLate`
8. `NumberRealEstateLoansOrLines`
9. `NumberOfTime60-89DaysPastDueNotWorse`
10. `NumberOfDependents`
11. `pastdue_special_code`
12. `income_missing`
13. `income_zero`
14. `util_outlier`
15. `telecom_payment_rate`
16. `utility_payment_rate`
17. `telecom_tenure_months`
18. `insurance_paid_months`
19. `spending_consistency`
20. `regular_payment_count`
21. `app_login_frequency`

`autopay_ratio`와 `gender_female`은 데이터셋에 있지만 모델 입력이 아닙니다.

pyfunc(`models:/...`, `runs:/...`)로 예측할 때는 입력을 `float64`로 바꿔 넣으십시오 (`df.astype("float64")`). signature가 21열 모두 `double`이라, `age`처럼 정수(`int64`)인 열은 MLflow가 거부합니다 (`Can not safely convert int64 to float64`). joblib 파일을 직접 불러올 때는 필요 없습니다.
