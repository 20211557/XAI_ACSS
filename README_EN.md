# XAI-based Alternative Credit Scoring System

> ⚠️ **This system was developed for educational purposes and must not be used for real financial decisions.**
> The alternative-data variables and gender are simulated, not real.

[한국어](README.md)

## Overview

For thin-filers (people with little credit history), we build a credit scoring model that adds **alternative data** such as telecom and utility payments, and check the **explainability (SHAP)** and **fairness (DI ratio, equalized odds)** that the Financial Services Commission AI guidelines require.
Team 4무원, Capstone Design II / Industry Project (CSE4187), Sogang University.

- **Data**: Kaggle Give Me Some Credit (GMSC) + alternative-data simulator (Gaussian copula, 5 mission variables + 3 extras); German Credit as a secondary dataset
- **Models**: Logistic Regression / XGBoost / LightGBM × feature group (traditional / alternative / combined) × imbalance handling (none / class_weight / SMOTE), 5 × 5-fold stratified CV, monotonic constraints
- **Scoring**: probability of default (PD) → credit score (0 to 1000) → risk grade (A to E) → approval (score ≥ 475)
- **XAI**: global and local SHAP, top 5 rejection reasons in plain language, per-variable actionability (for DiCE recourse)
- **Fairness**: DI ratio and equalized odds by gender and age band, bias mitigation
- **Statistics**: two one-way ANOVAs + Tukey HSD
- **Post-approval management (B-score)**: the grey zone just above the cutoff gets a small line; after 12 months of use a behavior score decides step-up, keep, decrease or suspend, with reasons and guidance for the customer (account behavior simulated with the structure of real card data)
- **Serving**: FastAPI (inference API) + Streamlit (reviewer dashboard) + MLflow (experiment tracking)

## Final deliverables

| Deliverable | Where |
| --- | --- |
| Experiment report (PDF, 71 pages) | [docs/experiment_report_en.pdf](docs/experiment_report_en.pdf) (Korean: [docs/experiment_report.pdf](docs/experiment_report.pdf)). Summary, experiment design, 11 stage reports, system implementation, conclusions and limits |
| Team wiki | [CSE4187 4무원](http://cscp2.sogang.ac.kr/CSE4187/index.php/4%EB%AC%B4%EC%9B%90) |
| Demo | `docker compose up --build` → dashboard http://localhost:8501, API http://localhost:8000/docs, MLflow http://localhost:5000 ([How to run](#how-to-run)) |
| Shipped model | `models/xgboost_v2.0.joblib` (MLflow registered model `xai-credit-scoring@production`); results in [Model results](#model-results-official-test-set-shipped-model-modelsxgboost_v20joblib) |
| Stage reports | [Reports](#reports) table (Korean and English) |
| Development history | [Development history](#development-history) (20 PRs) |

## Architecture

```mermaid
flowchart LR
    U[Reviewer] --> D["Dashboard<br/>Streamlit :8501"]
    D -- HTTP --> A["API<br/>FastAPI :8000"]
    A -- loads --> M[("models/*.joblib")]
    A -- reads --> R[("reports/")]
    T["dev container<br/>training, EDA, tests"] -- logs runs --> F["MLflow :5000"]
    T -- writes --> M
    T -- writes --> R
    F --- S[("mlflow_data/<br/>SQLite + artifacts")]
```

The dashboard never loads model files; every prediction and metric goes through the API (MSA).
The dashboard image does not even install the ML libraries.

## Team roles

| Name | Role | Responsibilities |
| --- | --- | --- |
| 김원빈 | Data, modeling | Data loading and cleaning, alternative-data simulator, thin-filer rule, per-variable actionability, model comparison and monotonic training, PD to score mapping |
| 채민규 | XAI, fairness, statistics | SHAP and rejection reasons, DiCE recourse and cost function, fairness checks and bias mitigation, ANOVA |
| 윤제진 | MLOps, serving | Docker environment, MLflow server and Model Registry, FastAPI, Streamlit dashboard |
| 이민지 | PM | Reports, presentations, meeting notes, mentor contact |

## How to run

### Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (includes Docker Compose v2.22 or later)
- Data: follow [data/README.md](data/README.md) to put `data/raw/cs-training.csv` (required) and `data/raw/german.data` (secondary model) in place.
  The trained model `models/xgboost_v2.0.joblib` (v1.0 kept for comparison) and the `reports/` folder are committed, so the services start without the data.
  The MLflow runs and the registered model are committed too, as a snapshot (`mlflow_seed/`, see step 1).

### 1. Start all services

```bash
git clone <repo URL>
cd <repo folder>
cp .env.example .env        # optional: defaults are used without it
docker compose up --build   # same as docker-compose up
```

| Service | Address |
| --- | --- |
| API (Swagger UI) | http://localhost:8000/docs |
| Dashboard | http://localhost:8501 |
| MLflow UI | http://localhost:5000 |

Stop: `docker compose down`

By default the ports are open on this computer only (IPv4 `127.0.0.1`, IPv6 `::1`). To demo from another device on the
same network, put `BIND_ADDRESS=0.0.0.0` and `BIND_ADDRESS_V6=::` in `.env`. MLflow has no authentication, so switch it
back after the demo.

**MLflow snapshot:** `mlflow_data/` is not committed. On first start, if `mlflow_data/` is empty, the mlflow service copies
the committed snapshot `mlflow_seed/` into it (4 experiments, 31 runs, registered model `xai-credit-scoring`: version 2 = v2.0 (trained 2026-11-30) is `@production`, version 1 = v1.0 (trained 2026-10-20) is Archived).
So the MLflow UI shows the experiments and the registered model right after a clone. An existing store is never touched.

**Viewing the MLflow UI:** the MLflow 3.16 UI first opens in GenAI mode (traces view), so experiments look empty. Click
**Model training** at the top left once; the browser remembers it, and experiments then open on their training runs. This
default is a browser setting, so the server cannot change it. Direct links to the training runs (experiment numbers of the
snapshot):
[nextstep-lr](http://localhost:5000/#/experiments/1/runs?workflowType=machine_learning) ·
[nextstep-lgbm](http://localhost:5000/#/experiments/2/runs?workflowType=machine_learning) ·
[nextstep-xgb](http://localhost:5000/#/experiments/3/runs?workflowType=machine_learning) ·
[nextstep-final](http://localhost:5000/#/experiments/4/runs?workflowType=machine_learning) ·
[registered model](http://localhost:5000/#/models/xai-credit-scoring).
`nextstep-final` holds one final run per model version; the version at the end of the run name tells them apart
(`xgb__both__none__mono-full__final__v2.0`, `...__final__v1.0`).

### 2. Data pipeline and training (dev container)

Run in order (fully seeded). The dev container has `MLFLOW_TRACKING_URI=http://mlflow:5000`, so every run shows up in the MLflow UI (experiments `nextstep-lr`, `nextstep-lgbm`, `nextstep-xgb`, `nextstep-final`, `nextstep-audit`).

```bash
# Cleaning: data/raw/cs-training.csv → data/processed/gmsc_clean.csv (prints column names, dtypes, missing ratios)
docker compose --profile dev run --rm dev python -m src.data

# Alternative-data simulator: → data/processed/gmsc_sim.csv
docker compose --profile dev run --rm dev python -m src.data.simulator

# Model comparison → monotonic constraints → final model (about 15 to 25 minutes): models/xgboost_v2.0.joblib, reports/*.csv, final_summary.json
docker compose --profile dev run --rm dev python -m src.models.train --stage all

# Register the final model in the Model Registry: xai-credit-scoring, alias production + tag stage=Production (staging / Staging if a charter target is missed)
docker compose --profile dev run --rm dev python -m src.models.registry
```

To keep a new training and registration in the repo, refresh the MLflow snapshot too: run `docker compose stop mlflow`,
replace `mlflow_seed/mlflow.db` and `mlflow_seed/artifacts/` with the same file and folder from `mlflow_data/`, then
`docker compose start mlflow`. `tests/test_mlflow_seed.py` checks that the snapshot's production model has the run id in
`reports/final_summary.json`.

Optional: reports, figures and checks, the actionability Excel, the German Credit secondary model (about 20 seconds)

```bash
docker compose --profile dev run --rm dev python notebooks/eda.py
docker compose --profile dev run --rm dev python notebooks/simulator_report.py
docker compose --profile dev run --rm dev python notebooks/simulator_scenarios.py
docker compose --profile dev run --rm dev python notebooks/model_report.py
docker compose --profile dev run --rm dev python notebooks/audit.py
docker compose --profile dev run --rm dev python -m src.data.actionability_table
docker compose --profile dev run --rm dev python -m src.models.german
```

Fairness check and bias mitigation (scores the test set with the shipped model, no training; writes `reports/fairness/*.json`, which the API reads)

```bash
docker compose --profile dev run --rm dev python -m src.fairness              # a few seconds
docker compose --profile dev run --rm dev python -m src.fairness.mitigation   # about 1 to 2 minutes (includes reweighted retraining)
```

Global SHAP figures (Summary Plot of the top 15, dependence plots → `reports/figures/13_*`, `14_*`, Korean and English). The dev
container has no Korean font, so pass a font file from the host (for example NanumGothic on Windows; on macOS AppleGothic is found if installed).

```bash
docker compose --profile dev run --rm -v C:/Windows/Fonts/NanumGothic.ttf:/fonts/ko.ttf:ro \
  -e KO_FONT_PATH=/fonts/ko.ttf dev python -m src.explainer.global_shap   # about 10 seconds
```

SHAP waterfall plots for individual applicants (the API's rejected and approved examples → `reports/figures/15_*`,
Korean and English). Pass the font as above.

```bash
docker compose --profile dev run --rm -v C:/Windows/Fonts/NanumGothic.ttf:/fonts/ko.ttf:ro \
  -e KO_FONT_PATH=/fonts/ko.ttf dev python -m src.explainer.waterfall   # a few seconds
```

Test-set ROC and PR curves (the shipped model's test scores → `reports/test_curves.json`, read by `/metrics` and the
dashboard). Rerun after retraining (`tests/test_curves.py` checks the file against `reports/final_summary.json`).

```bash
docker compose --profile dev run --rm dev python -m src.models.curves   # a few seconds
```

Post-approval management (B-score): line tiers and break-even rates, 12 months of simulated account behavior,
B-score review and actions, reasons and guidance, fairness over 20 seeds and ANOVA in one run → `reports/lifecycle/`.
The Taiwan reference backs the simulator calibration and needs `data/raw/taiwan/UCI_Credit_Card.csv`.
Rerun after changing the shipped model. See [reports/lifecycle_report_en.md](reports/lifecycle_report_en.md).
The summaries are served by the API (`GET /lifecycle/summary`). The dashboard's **post-approval** menu (승인 후 관리) shows the first line and the month-12 review of one customer.
The same run also saves the B-score file `models/bscore_xgboost_v2.0.joblib` (the model fit on all accounts and the 20
refits for the stability check), which `POST /lifecycle/review` uses to review one customer.

```bash
docker compose --profile dev run --rm dev python -m src.lifecycle          # about 2 minutes
docker compose --profile dev run --rm dev python -m src.lifecycle.taiwan   # seconds (no model needed)
```

### 3. Development environment (dev container)

A container with Python 3.12 and every library, with the whole repo mounted at `/app`.
Files created inside it (notebooks, models, reports) stay on the host.

```bash
# JupyterLab → http://localhost:8888 (token: JUPYTER_TOKEN in .env, default xai-dev)
docker compose --profile dev up -d dev

# Tests
docker compose --profile dev run --rm dev pytest

# Shell in the container
docker compose --profile dev run --rm dev bash
```

To see API and dashboard changes live, run `docker compose watch` (changes in `src/` are applied automatically).

> **Import rule**: import every module from `src.`, as in `from src.data.loader import ...`, and run scripts as
> `python -m src.models.train`. (`src/statistics` has the same name as the standard library `statistics`, so putting
> `src/` itself on sys.path causes a clash.)

### Running locally without Docker

Requires Python 3.12 or later (xgboost 3.4 and the library versions of the trained model).

```bash
bash setup.sh                 # Windows: setup.bat
source .venv/bin/activate     # Windows: .venv\Scripts\activate
python -m src.data
python -m src.data.simulator
python -m src.models.train --stage all
```

If `MLFLOW_TRACKING_URI` is not set in the shell, runs go to the local SQLite store `mlruns/`.
View it with `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`.
Do not copy a local `mlruns/` into a container (it stores absolute artifact paths); rerun training in Docker instead.

> **Windows note:** the shipped model was trained in the Linux dev container (2026-10-20; same test metrics as
> 김원빈's original macOS model). The Windows build of XGBoost could not read the format of the random-number state
> (`rng_state`) stored in the earlier macOS model (`XGBoostError: input stream corrupted`); loading the current
> model natively on Windows has not been tested. The Linux containers (api, dev) load it fine. On Windows, train and
> test in the dev container, and never commit a model trained natively on Windows.

### Tests

```bash
pytest
```

Some tests need files that are not committed (`data/processed/*.csv`, `mlruns/`). Create them with the pipeline commands above.

- **Default:** if those files are missing, the tests that need them are **skipped** with a message saying which command to run.
- **`REQUIRE_DATA=1`:** missing files make those tests **fail** instead. Set it for the final check in the dev
  container, after adding the data and running the pipeline above. The dev container receives `REQUIRE_DATA` from `.env`.
- **CI (GitHub Actions, `.github/workflows/tests.yml`):** on every PR and every push to `main`, runs
  `pip install -r requirements-dev.txt` and then `pytest` on Python 3.12. CI has no raw data, so `REQUIRE_DATA` is not
  set and the tests that need data are skipped. CI runs on Linux, so the tests that load the shipped model do run.
- The MLflow tracking checks (`tests/test_versioning_mlflow.py`) read the local store `mlruns/`.
  If runs were logged only to the MLflow server, these tests are skipped (they fail with `REQUIRE_DATA=1`).
- Run natively on Windows, the tests that load the shipped model may fail because of the Windows note above (3 failed
  with the earlier macOS model). Use the dev container.

## API endpoints

Swagger UI: http://localhost:8000/docs (with request examples). Values with `is_dummy: true` are placeholders used when
the real values are not available; the dashboard marks them 🟡 **dummy data** (`src/api/dummy.py`). Today this only
applies to the ROC and PR curves when `reports/test_curves.json` is missing or belongs to another model.

| Endpoint | Method | Returns | Data |
| --- | --- | --- | --- |
| `/health` | GET | Status, model version | Real |
| `/predict` | POST | Credit score (0 to 1000), approval, default probability, risk grade (A to E), thin-filer flag | Real (shipped model) |
| `/explain` | POST | Top 5 rejection reasons (feature, current_value, shap_contribution, explanation), SHAP per feature | Real (shipped model + SHAP) |
| `/fairness` | GET | DI ratio and equalized odds (TPR/FPR gaps) by gender and age band, approval rate per group | Real (`reports/fairness/fairness_metrics.json`) |
| `/fairness/mitigation` | GET | Before/after mitigation (after = reweighting; performance change in `note`) | Real (`reports/fairness/mitigation.json`) |
| `/metrics` | GET | AUC, KS, precision, recall, F1, confusion matrix, ROC and PR curves (with the approval cutoff point), grade table | Real (`reports/final_summary.json`; curves from `reports/test_curves.json`) |
| `/anova` | GET | Two one-way ANOVAs (F, p, eta squared), Tukey HSD | Real (`reports/cv_fold_auc.csv`) |
| `/explain/global` | GET | Global SHAP importance (for the dashboard) | Real (top 10, `reports/shap_global_top10.csv`) |
| `/explain/global/summary-plot` | GET | SHAP Summary Plot image (top 15, PNG, `lang=ko\|en`, for the dashboard XAI menu, XAI 분석) | Real (`reports/figures/13_shap_summary_*.png`) |
| `/features` | GET | Input variables with labels, ranges, defaults (for the dashboard form) | Real |
| `/recourse` | POST | DiCE approval path: how a rejected applicant reaches 495 by changing at most 3 changeable variables within the horizon (`horizon`, 6/9/12/18/24 months, default 18); current and target value and time per variable, score after the path. Why the path was chosen (`summary`) and why each change is in it (`why`: score with only this change and without it), in plain Korean for non-experts; the chance the path is approved (`approval_probability`); when there is no path, what blocks it (`blockers`). About 0.5 seconds | Real (shipped model + DiCE) |
| `/recourse/summary` | GET | Path coverage per horizon (rejected test applicants, thin-filer split, most common paths) and whether the 90% goal is met | Real (`reports/recourse/summary.json`) |
| `/lifecycle/review` | POST | Post-approval management for one customer: first line from the application score (standard 10,000,000 KRW, small 2,000,000 KRW, declined), B-score review from 12 months of records (`months`: days-past-due bucket, line use, telecom and utility bills paid, spending consistency), action and new line by grade, reasons (the records that lowered the score the most), guidance for the next review (horizon, balance to keep, share of B-score refits that keep the path). About 0.2 seconds | Real (shipped model + B-score file; the records are inputs) |
| `/lifecycle/presets` | GET | Three example 12-month records (steady, average, worsening) | Config (`api.lifecycle_presets` in `configs/config.yaml`) |
| `/lifecycle/summary` | GET | Post-approval management (B-score): line tiers and approval rates per scenario, break-even rates per score band, small-line band AUC (A-score vs B-score), month-12 actions with later default rates, guidance reach (6 and 12 months, and without on-time telecom and utility payments), example messages, fairness over 20 seeds with the random baseline | Real summaries (`reports/lifecycle/stage1~3_summary.json`; account behavior is simulated) |

- Customer JSON keys are the training column names (e.g. `NumberOfTimes90DaysLate`). `null` means missing and is imputed with
  the training median; raw inputs go through the same cleaning rules as training (codes 96/98, missing or zero income,
  utilization outliers) in `src/models/predictor.py`.
- `shap_contribution` in the rejection reasons follows the mission example (approval direction, negative = toward rejection).
  The reference value is the training median.
- `/predict` takes about 0.03 seconds (the model and SHAP explainer are loaded at startup).
- **A path does not guarantee approval.** `approval_probability` comes from refitting the shipped setup (with the same age-band weights) 20 times on 80% of train+validation and checking what share of the refits approve each 18-month path (2,657 paths of rejected test applicants), as an increasing curve over the path score (`python -m src.models.path_robustness`, output `reports/recourse/approval_probability.json`). Mean 89.3%, 84.9% for paths scoring 495 to 499, 99.9% from 540; only 45.9% of paths are approved by all 20 refits (v1.0: 92.1%, 88.7%, 100%, 49.0%). Rerun it after retraining the model or recomputing the paths.
- The default horizon of `/recourse` is 18 months (`api.recourse_default_horizon`); the dashboard is fixed to it. With v1.0 it was the first horizon where path coverage met the 90% goal (91.2%); with v2.0 it reaches 89.98%, just under the goal, and 24 months reaches 90.5% (team decision pending). For time-dependent variables (e.g. health insurance payment months) the explanation states the duration only and never phrases it as advice (rule in `configs/actionability.yaml`).
- `/recourse` reuses the functions of `src/explainer/recourse.py` (DiCE), so it follows the same rules as the batch run. The same input always gives the same path (fixed seed). If `model_match` in `/recourse/summary` is false, the number of rejected applicants differs from the shipped model and `python -m src.explainer.recourse` must be rerun.
- The ANOVA definitions (group, filter, labels) live in `statistics.anova` in `configs/config.yaml`.
- `/lifecycle/summary` only reads the summary files precomputed by `python -m src.lifecycle` (it never runs the lifecycle code and does not use MLflow). The per-account files (`data/processed/lifecycle_*.csv`) are not committed, so only summary figures are served. The rate assumptions and the legal rate cap come from `configs/lifecycle.yaml`. If `model_match` is false, the summaries were computed with a model other than the latest training result and `python -m src.lifecycle` must be rerun. The dashboard's **post-approval** menu (승인 후 관리) reads only the line tiers, rates and actions per grade from it.
- `/lifecycle/review` uses the `src.lifecycle` functions (line tiers, records to B-score inputs, actions per grade, reasons, guidance path) and the B-score file saved by `python -m src.lifecycle`, so one customer follows the same rules as the full analysis. The guidance gives the same path, keep rate and messages as the batch `build_guidance`, but re-scores only the chosen path with the refits, which makes it fast (a test checks that the results match). It returns 503 when the B-score file is missing or was built for another shipped model. The B-score was trained on simulated records, so its results are for explanation. In the dashboard, the **post-approval** menu (승인 후 관리) takes the customer screened in the review menu (고객 심사) through the first line, the 12-month record (pick an example, then edit the table) and the review result (action, reasons, guidance). The review menu's **small-line example** (소액 한도 예시) is a customer just above the cutoff (493 points).

## Model results (official: test set, shipped model `models/xgboost_v2.0.joblib`)

XGBoost, 21 features, no resampling, 13 monotonic constraints, **age-band reweighting** (bias mitigation, v2.0); trained on train + validation, evaluated once on the 15% test set. 95% bootstrap intervals. v1.0 (no mitigation) is kept as `models/xgboost_v1.0.joblib` and `reports/final_summary_v1.0.json`.

| Mission target | v2.0 (shipped) | v1.0 (before mitigation) |
| --- | --- | --- |
| AUC ≥ 0.78 | 0.946 (0.940 to 0.950) | 0.949 |
| KS ≥ 0.28 | 0.745 (0.730 to 0.764) | 0.760 |
| Thin-filer AUC gain ≥ +0.03 | +0.078 (+0.058 to +0.100) | +0.071 |
| PSI < 0.1 | 0.0003 | 0.0004 |
| AUC loss from monotonic constraints ≤ 0.01 | 0.0000 (validation) | 0.0000 |
| Age-band EO gap ≤ 0.10 | **0.025** | 0.121 (fail) |
| Age-band DI 0.8 to 1.25 | 0.912 | 0.832 |

**These numbers are optimistic.** The simulator uses the real outcome for every row, including the test set (as in the mission's example), and each mission variable alone reaches AUC 0.80 to 0.84. The realistic reference is the GMSC-only model (CV AUC 0.864; thin-filer test AUC 0.861). See [reports/model_report_en.md](reports/model_report_en.md).

## Environment variables

Copy `.env.example` to `.env`. Model and business settings live in `configs/*.yaml` (see Configuration below).

| Variable | Default | Description |
| --- | --- | --- |
| `API_PORT` / `DASHBOARD_PORT` / `MLFLOW_PORT` / `JUPYTER_PORT` | 8000 / 8501 / 5000 / 8888 | Host ports |
| `BIND_ADDRESS` / `BIND_ADDRESS_V6` | `127.0.0.1` / `::1` | Addresses the API, dashboard and MLflow ports open on (IPv4 / IPv6). `0.0.0.0` / `::` also allow other devices on the same network. IPv6 is opened too because `localhost` on Windows tries `::1` first, and with IPv4 only every request waits about 2 seconds (JupyterLab is always local only) |
| `MLFLOW_WORKERS` / `MLFLOW_SERVER_ENABLE_JOB_EXECUTION` | `1` / `false` | MLflow server workers and GenAI job execution. The MLflow 3 defaults (4 / true) use about 2.2 GB even when idle; these settings use about 350 MB |
| `API_URL` | `http://localhost:8000` | API address the dashboard calls (`http://api:8000` inside containers) |
| `MLFLOW_TRACKING_URI` | `http://localhost:5000` | MLflow server address (`http://mlflow:5000` inside containers). The training script reads the shell variable; unset or a folder path means the local `mlruns/` |
| `MODEL_NAME` / `MODEL_VERSION` | `xgboost` / `v2.0` | Model the API loads → `models/xgboost_v2.0.joblib` (`v1.0` loads the model before bias mitigation) |
| `MODEL_DIR` / `DATA_DIR` / `REPORTS_DIR` | `models` / `data` / `reports` | Paths relative to the project root |
| `CONFIG_PATH` | `configs/config.yaml` | Shared settings (mission thresholds, XAI, fairness, statistics) |
| `LOG_LEVEL` | `INFO` | Log level |
| `PYTHON_VERSION` | `3.12` | Python version of the Docker images |
| `REQUIRE_DATA` | `0` | `1` makes tests that need data fail instead of skip |
| `KAGGLE_USERNAME` / `KAGGLE_KEY` | - | Kaggle data download ([data/README.md](data/README.md)) |
| `JUPYTER_TOKEN` | `xai-dev` | JupyterLab token |

## Configuration (all settings live here, not in code)

| File | Controls |
| --- | --- |
| `configs/config.yaml` | Mission performance targets, disclaimer, XAI (top 15, 5 rejection reasons), fairness (protected attributes, DI 0.8 to 1.25, EO 0.10, mitigation target, cutoff candidates, method shown by the API), statistics (alpha, eta squared bands) |
| `configs/data.yaml` | Cleaning rules (special codes, utilization threshold, minimum age) |
| `configs/simulator.yaml` | The 8 alternative variables (distributions, observed / latent correlation targets, shared factor), credit link, `thin_filer_ratio` / `thin_filer_mode` / `bias_ratio`, thin-filer rules, age bands |
| `configs/actionability.yaml` | Per-variable actionability class, direction, step, bounds, monotone sign, `dice_vary`, `model_feature`, notes (Korean and English) |
| `configs/train.yaml` | Split (70/15/15), CV (5 × 5-fold), model grid, hyperparameters, winner rule, model version, MLflow experiments, Model Registry name and aliases |
| `configs/scoring.yaml` | PD to score (0 to 1000), grades A to E, approval rule (score ≥ 475), recourse target (495) |
| `configs/german.yaml` | German Credit secondary model |
| `configs/lifecycle.yaml` | Post-approval management: line tiers and amounts, behavior simulator (with the Taiwan calibration evidence), B-score inputs, actions per grade, profit and loss assumptions, break-even rates, guidance (horizons, margin), fairness seed check |

## Directory layout

```
.
├── .github/                 # PR and issue templates, workflows/tests.yml (CI: pytest on every PR)
├── configs/                 # Settings YAML (table above)
├── data/                    # raw/ and processed/ (not committed, see data/README.md)
├── docs/                    # Experiment report PDFs (KO, EN) and their .md sources (build: notebooks/experiment_report.py)
├── mlflow_data/             # MLflow server database and artifacts (docker volume, not committed)
├── mlflow_seed/             # MLflow snapshot (copied into an empty mlflow_data/ on first start)
├── models/                  # Trained models ({algorithm}_v{version}.joblib, e.g. xgboost_v2.0.joblib), B-score (bscore_xgboost_v2.0.joblib)
├── notebooks/               # EDA, simulator, model and audit report scripts (nothing in src/ depends on them)
├── reports/                 # Reports (Korean and English), figures/, result tables, actionability Excel, team handoff files
├── src/
│   ├── config.py            # Environment variables (.env) + configs/config.yaml loader
│   ├── utils/               # Shared utilities such as the logger
│   ├── data/                # loader, preprocessor, simulator, features (thin-filer rule), actionability_table
│   ├── models/              # train, evaluate, scoring, german, registry (Model Registry), predictor (serving), curves (test ROC and PR curves)
│   ├── explainer/           # shap_explainer (TreeExplainer), reasons (rejection reason sentences), global_shap (global figures), waterfall (per-applicant figures)
│   ├── fairness/            # DI ratio, equalized odds, bias mitigation
│   ├── statistics/          # anova.py (one-way ANOVA, eta squared, Tukey HSD)
│   ├── lifecycle/           # Post-approval management: line tiers, behavior simulator, B-score, guidance, fairness and ANOVA checks
│   ├── api/                 # FastAPI (main.py, schemas.py, reports.py, dummy.py)
│   └── dashboard/           # Streamlit (app.py, api_client.py)
├── tests/                   # pytest suite
├── Dockerfile               # Multi-stage: mlflow / api / dashboard / dev
├── docker-compose.yml       # API + Dashboard + MLflow (+ dev profile)
├── requirements.txt         # Runtime dependencies (pinned)
├── requirements-dev.txt     # Dev tools (pytest, jupyterlab, ruff)
├── requirements-dashboard.txt  # Dashboard image only (no ML libraries)
├── pyproject.toml           # pytest and ruff settings
├── setup.sh / setup.bat     # Local virtual environment without Docker
└── .env.example             # Environment variable template
```

`mlruns/` (local MLflow store) is not committed; `python -m src.models.train` rebuilds it.

## Reports

| Topic | Report |
| --- | --- |
| **Final experiment report (all reports below in one volume)** | [docs/experiment_report_en.pdf](docs/experiment_report_en.pdf), source [docs/experiment_report_en.md](docs/experiment_report_en.md) |
| Data cleaning and thin-filer definition | [reports/data_report_en.md](reports/data_report_en.md) |
| EDA | [reports/eda_report_en.md](reports/eda_report_en.md) |
| Alternative-data simulator | [reports/simulator_report_en.md](reports/simulator_report_en.md) |
| Model comparison, test results, SHAP, scoring | [reports/model_report_en.md](reports/model_report_en.md) |
| Audit (recourse, fairness, stability, sensitivity) | [reports/audit_report_en.md](reports/audit_report_en.md) |
| Fairness check and bias mitigation | [reports/fairness_report_en.md](reports/fairness_report_en.md) |
| XAI (global and local SHAP, rejection reasons) | [reports/xai_report_en.md](reports/xai_report_en.md) |
| DiCE approval paths (by horizon) | [reports/recourse_report_en.md](reports/recourse_report_en.md) |
| Post-approval management (B-score, guidance) | [reports/lifecycle_report_en.md](reports/lifecycle_report_en.md) |
| MLflow guide | [reports/mlflow_schema_en.md](reports/mlflow_schema_en.md) |
| ANOVA handoff | [reports/anova_handoff_en.md](reports/anova_handoff_en.md) |
| ANOVA results | [reports/anova_report_en.md](reports/anova_report_en.md) |
| German Credit secondary model | [reports/german_report_en.md](reports/german_report_en.md) |
| Actionability table | `reports/actionability_table_en.xlsx` (generated from the YAML; never edit by hand) |

Every report also has a Korean version (`_ko`). The final experiment report (PDF) collects these reports as chapters and adds a summary, the experiment design, the system implementation and conclusions.
How to rebuild it is described in `notebooks/experiment_report.py` (figures 16 to 19 and HTML in the dev container, PDF with Chrome on the host).

## Team handoff (record and open decisions)

**Everyone:** `data/processed/split.csv` (row_id, split) defines train / validation / test. Tune thresholds and fairness mitigation on **validation**; report them on **test**.

**채민규 (fairness, SHAP, DiCE, cost function, ANOVA)**
- `configs/actionability.yaml` and the Excel files: which variables DiCE may vary (`dice_vary`), direction, step, bounds, difficulty, months per step. `spending_consistency`'s step, difficulty and duration are team assumptions that need mentor review.
- Recourse target: score 495 (`recourse_target_score`); approval stays at 475. Paths aimed at 495 stay approved 86.6% of the time under retraining (v1.0: 90.8%).
- **Rejection reasons:** the NOT_RECOMMENDED variables (`regular_payment_count`, `app_login_frequency`, which are SHAP #1 and #2, plus open credit lines and real estate loans), IMMUTABLE variables (age and others) and NON_DECREASING variables (past late payments) appear only under "reference (not changeable)", never as advice (`explainer.reference_only_classes` in `configs/config.yaml`). TIME_ONLY paths are phrased as waiting time.
- **Fairness (applied in v2.0, team meeting 2026-11-26):** the shipped model `xgboost_v2.0` is retrained with age-band reweighting. The age-band equalized-odds gap drops from 0.121 (v1.0, fails the 0.10 target) to 0.025 (AUC 0.9492 to 0.9458). Cutoffs per age band also pass (0.039), but they use age directly in the decision, so they are kept as a comparison. `src.fairness.mitigation` compares v1.0 (before, `fairness.mitigation.baseline_model`) with the shipped v2.0 (after); DiCE paths, approval probabilities, SHAP figures and the audit are recomputed on v2.0. Two-way ANOVA uses the comparison CV folds, which the retraining does not change. See [reports/fairness_report_en.md](reports/fairness_report_en.md).
- **DiCE paths (done on v2.0, horizon choice open):** `python -m src.explainer.recourse` finds paths per horizon for the 2,953 rejected test applicants (genetic, at most 3 variables, target 495, DebtRatio recomputed when income rises). Coverage is 69.8% at 6 months, 81.7% at 9, 87.3% at 12, 89.98% at 18 and 90.5% at 24, so the 90% goal is met only at 24 months (v1.0: 69.5 / 81.0 / 87.9 / 91.2 / 91.8%, met from 18). At every horizon the median path takes 5 to 6 months. Which horizon is the official figure is a team decision. See [reports/recourse_report_en.md](reports/recourse_report_en.md).
- ANOVA (done): by feature group (eta squared 0.98, combined > alternative > traditional) and by algorithm (compared within combined features; tree models beat LR by 0.002 AUC), both p < 0.05 with Tukey HSD. See [reports/anova_report_en.md](reports/anova_report_en.md). Data: `reports/cv_fold_auc.csv`, [reports/anova_handoff_en.md](reports/anova_handoff_en.md).
- Real-gender check: `reports/german/oof_predictions.csv` (see [reports/german_report_en.md](reports/german_report_en.md)).
- **Where the API and dashboard plug in:** rejection reasons (`src/explainer/reasons.py`) and ANOVA (`src/statistics/anova.py`) are first versions; change them freely. `/fairness` and `/fairness/mitigation` read the output files of `src/fairness` (the method shown as "after" is `fairness.mitigation.api_method` in `configs/config.yaml`).

**윤제진 (MLflow, Docker, FastAPI, Streamlit)**
- [reports/mlflow_schema_en.md](reports/mlflow_schema_en.md): experiments (one per algorithm, plus final and audit), metric keys, the 21 input columns, how to load the model. Every model artifact has a signature and input example; the served model returns probabilities (column 1 = PD).
- **Model Registry:** `python -m src.models.registry` registers the latest `stage=final` run of experiment `nextstep-final` as `xai-credit-scoring`. Stages are deprecated in MLflow 3, so an alias marks the version: `production` when the run meets every charter target (AUC, KS, thin-filer lift, PSI, monotonic loss), `staging` when it misses one; a `staging` version leaves the current `production` version in place. To match the mission wording ("Production or Staging tag"), the version also gets a `stage` tag (`Production` / `Staging`), and when an alias moves to a newer version the old one becomes `Archived`. Registering the same run again creates no new version. Settings: `mlflow.registry` in `configs/train.yaml`. Load with `mlflow.pyfunc.load_model("models:/xai-credit-scoring@production")`.
- To get the runs and the registered model into the MLflow server, rerun training and the register command in the dev container (How to run, step 2).
- The API loads `models/xgboost_v2.0.joblib` from `MODEL_NAME` / `MODEL_VERSION` (version in `configs/train.yaml`; also in `reports/final_summary.json` for `/health`). Use `src/models/scoring.py` for PD to score, grade and approval.

## Limitations

- **Simulation bias:** the simulator uses the target for all rows, test included, as in the mission's example. The GMSC-only results are the realistic reference.
- **Correlation rule:** the 5 mission variables are calibrated to observed r = −0.32 (the checklist verifies `df.corr()`), which makes each of them stronger than any real credit feature. At r = −0.50 the 0.60 cap between variables cannot be met.
- **Fairness:** the shipped model (v2.0, reweighting) passes the age-band EO target (0.025; v1.0 was 0.121). Gender is simulated, and the EO gaps carry no confidence intervals. Decisions near the cutoff flip in 27.9% of cases when retrained (v1.0: 26.8%).
- **PSI** compares random samples of the same population, so it is close to 0 by construction; GMSC has no dates for a drift test.
- **The mission's thin-filer rule** (2+ missing past-due columns or card history < 12 months) flags 0% of raw GMSC, so a proxy is used (`is_thin_filer_mission` is implemented; see the data report).
- Grade cutoffs, approval rule and recourse costs are team assumptions, not values from a lender.
- German Credit is a separate small model (1,000 rows, no single women); its numbers are not comparable with GMSC.

## Collaboration rules

- **Branches**: keep `main` runnable at all times; work on `feat/<topic>`, `fix/<topic>`, `docs/<topic>` branches.
- **Issue → PR**: larger work can be split into issues (`.github/ISSUE_TEMPLATE`, `closes #<issue>` in the PR body). In this project we wrote the work and its checks in the PR body instead of opening issues.
- **CI**: GitHub Actions runs `pytest` on every PR. Merge into `main` only when it passes.
- **Commit messages**: use the prefixes `feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `chore:`, `build:`.
- **Settings**: ports, paths and thresholds go in `.env` or `configs/*.yaml`, never hard-coded.
- **Documents**: the README and `reports/*.md` exist in Korean and English and carry the disclaimer (`tests/test_docs.py` checks this).

## Development history

Every change went in as feature branch → PR → CI pass → merge into `main`. All 20 PRs are merged (as of 2026-12-07, no open issues).

<details>
<summary>The 20 merged PRs</summary>

| PR | Merged | What |
| --- | --- | --- |
| [#1](https://github.com/20211557/XAI_ACSS/pull/1) | 2026-10-18 | Merge the data, simulator and modeling repo (nextstep-modeling) |
| [#2](https://github.com/20211557/XAI_ACSS/pull/2) | 2026-10-18 | The 7 API endpoints of the spec and a 5-tab dashboard |
| [#3](https://github.com/20211557/XAI_ACSS/pull/3) | 2026-10-20 | API and dashboard on main, fixes from the team handoff check |
| [#4](https://github.com/20211557/XAI_ACSS/pull/4) | 2026-10-20 | GitHub Actions CI (pytest on every PR) |
| [#5](https://github.com/20211557/XAI_ACSS/pull/5) | 2026-10-20 | MLflow Model Registry (alias production / staging) |
| [#6](https://github.com/20211557/XAI_ACSS/pull/6) | 2026-10-20 | Retrained outputs from the Linux dev container (MLflow server, Model Registry) |
| [#7](https://github.com/20211557/XAI_ACSS/pull/7) | 2026-10-30 | Fairness metrics and bias mitigation, ANOVA test 2 fix, global SHAP figures and XAI report |
| [#8](https://github.com/20211557/XAI_ACSS/pull/8) | 2026-11-02 | MLflow snapshot (runs and registered model visible on a fresh clone) |
| [#9](https://github.com/20211557/XAI_ACSS/pull/9) | 2026-11-14 | SHAP waterfall images, dashboard summary plot, real test ROC and PR curves |
| [#10](https://github.com/20211557/XAI_ACSS/pull/10) | 2026-11-16 | Smaller MLflow memory, ports limited to this PC, no MLflow dependency in the API |
| [#11](https://github.com/20211557/XAI_ACSS/pull/11) | 2026-11-23 | DiCE recourse by horizon, bias-mitigation threshold selection fix |
| [#12](https://github.com/20211557/XAI_ACSS/pull/12) | 2026-11-23 | Stage tags on Registry versions, how to read the MLflow UI |
| [#13](https://github.com/20211557/XAI_ACSS/pull/13) | 2026-11-23 | Dashboard bias-mitigation comparison marked as not applied to the shipped model |
| [#14](https://github.com/20211557/XAI_ACSS/pull/14) | 2026-11-25 | DiCE recourse in the API and dashboard (explanations, approval chance) |
| [#15](https://github.com/20211557/XAI_ACSS/pull/15) | 2026-11-29 | Bonus two-way ANOVA (segment × feature set) |
| [#16](https://github.com/20211557/XAI_ACSS/pull/16) | 2026-11-30 | Bias-mitigated model v2.0 (age-band reweighting) |
| [#17](https://github.com/20211557/XAI_ACSS/pull/17) | 2026-12-04 | Model version in the MLflow final run name (v1.0 vs. v2.0) |
| [#18](https://github.com/20211557/XAI_ACSS/pull/18) | 2026-12-06 | Post-approval management (small lines, B-score review, reasons and guidance) |
| [#19](https://github.com/20211557/XAI_ACSS/pull/19) | 2026-12-06 | Post-approval summary API and dashboard tab |
| [#20](https://github.com/20211557/XAI_ACSS/pull/20) | 2026-12-07 | Per-customer post-approval review (month 12) and sidebar menu in the dashboard |

</details>

## Progress

See the checklist in the [Korean README](README.md#진행-현황).

## Data credit

- GMSC: Kaggle "Give Me Some Credit" (main data; not redistributable, so everyone downloads it).
- German Credit: Hofmann, H. (1994). Statlog (German Credit Data) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5NC77 (CC BY 4.0).
- UCI Taiwan (calibration of the post-approval usage simulator): Yeh, I-C. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H (CC BY 4.0).
