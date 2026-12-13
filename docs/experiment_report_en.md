<!--
Experiment report source (English). PDF: docs/experiment_report_en.pdf
Build: see the docstring of notebooks/experiment_report.py. An "include" line pulls in a report
from reports/ as a chapter. Everything before the first "# " heading is the cover page.
-->
<div class="t1">XAI-based Alternative Credit Scoring</div>
<div class="t2">Experiment Report</div>
<div class="meta">
Capstone Design II / Industry Project (CSE4187), Sogang University<br>
Team 4무원: 김원빈 (data, modeling), 채민규 (XAI, fairness, statistics), 윤제진 (MLOps, serving), 이민지 (PM)<br>
December 2026, shipped model v2.0 (<code>models/xgboost_v2.0.joblib</code>)<br>
Code: <a href="https://github.com/20211557/XAI_ACSS">github.com/20211557/XAI_ACSS</a><br>
Wiki: <a href="http://cscp2.sogang.ac.kr/CSE4187/index.php/4%EB%AC%B4%EC%9B%90">cscp2.sogang.ac.kr/CSE4187/index.php/4무원</a>
</div>
<div class="warn"><b>This system was developed for educational purposes only and must not be used for real financial decisions.</b> The alternative-data variables and gender are simulated, not real values.</div>

# 1. Summary

## 1.1 What we built

**Thin-filers**, people with little credit history, are at a disadvantage in traditional credit scoring because there is little to judge them on. This project builds a credit model that adds **alternative data** such as telecom and utility payments, and a system that **explains** each decision (SHAP), **checks fairness** (DI, Equalized Odds) and gives rejected applicants a **realistic path to approval** (DiCE Actionable Recourse). After approval, accounts are re-scored with 12 months of usage records to manage the credit line (B-score).

| Stage | What | Chapter |
|---|---|---|
| Data | Kaggle Give Me Some Credit (GMSC), 150,000 borrowers cleaned; 8 alternative variables and gender simulated (Gaussian copula) | 3 to 5 |
| Model | 3 algorithms × 3 feature sets × 3 imbalance methods; XGBoost with monotonic constraints; age-band reweighting (v2.0) | 6 |
| Score | Probability of default → score 0 to 1000 → grade A to E → approve at 475 or above | 2.5 |
| Explanation | Global and local SHAP, top 5 rejection reasons in plain sentences | 7 |
| Recourse | DiCE: at most 3 changeable variables, reach 495 within a time horizon | 8 |
| Fairness | DI and EO gap by gender and age band, two mitigation methods compared | 9 |
| Statistics | Two one-way ANOVAs with Tukey HSD, one two-way ANOVA | 10 |
| Post-approval | Small lines in the grey zone, B-score re-scoring at month 12, reasons and guidance | 11 |
| Service | FastAPI (15 endpoints), Streamlit dashboard (6 pages), MLflow (tracking, Model Registry), Docker Compose | 14 |

## 1.2 Key results (test set, 22,500 applicants, shipped model v2.0)

| Charter target | Goal | Result | Verdict |
|---|---|---|---|
| AUC | 0.78 or more | **0.946** (95% CI 0.940 to 0.950) | Pass |
| KS | 0.28 or more | **0.745** (0.730 to 0.764) | Pass |
| Thin-filer AUC lift (with alternative data vs. GMSC only) | +0.03 or more | **+0.078** (0.058 to 0.100), 0.930 vs. 0.852 | Pass |
| PSI (train+validation vs. test) | below 0.1 | **0.0003** | Pass |
| AUC loss from monotonic constraints (validation) | 0.01 or less | **0.000** | Pass |
| Fairness DI (lowest ÷ highest approval rate) | 0.8 or more | gender **0.992**, age band **0.912** | Pass |
| Fairness EO gap | 0.10 or less | gender **0.049**, age band **0.025** (v1.0: 0.121) | Pass |
| Recourse coverage (rejected applicants who get a path) | 90% or more | 12 months 87.3%, 18 months **89.98%**, 24 months **90.5%** | Pass at 24 months |
| Path robustness (approval holds on retrained models) | 80% or more | **86.6%** | Pass |
| Tests | at least 10, 80% passing | **238 passed, 2 skipped** (0 failed) | Pass |

- At the 475 cutoff, 86.9% are approved (thin-filers 75.9%). Default rate among approved 1.49%, among declined 41.0%.
- Precision 0.410, recall 0.806, F1 0.544 (positive = default = reject). Brier 0.036.
- The official recourse horizon is a team decision. v1.0 passed at 18 months (91.2%); v2.0, which fixed age-band fairness, is 0.02 points short at 18 months.

## 1.3 What sets it apart: from the application score (A-score) to the behavior score (B-score)

The application score alone cannot separate risk inside the **grey zone just above the cutoff** (475 to 529). There, the A-score AUC is **0.554**, close to chance. So this band is approved with a small line first and re-scored with a B-score from 12 months of usage records. The B-score AUC is **0.735** (+0.181), and real card data (UCI Taiwan) shows a gain in the same direction (+0.192).

| Action at month 12 | Accounts | Later default rate |
|---|---|---|
| Step-up | 808 | 3.0% |
| Keep | 18,247 | 0.95% |
| Decrease | 319 | 14.4% |
| Suspend | 173 | 28.3% |

Each action comes with the reasons (the records that lowered the score most) and guidance for the next review. 94.9% of small-line customers get guidance they can reach within 6 months.

## 1.4 Limits (details in chapter 15)

- The alternative data is **simulated** from the real default outcome, so results that use it are optimistic. The realistic reference is the GMSC-only model (CV AUC 0.864).
- Post-approval usage records are simulated as well (only their structure is fitted to real card data).
- After retraining, 27.9% of decisions near the cutoff (±30 points) change.

# 2. Project overview and experiment design

## 2.1 Background and goal

- Thin-filers have few loans or cards, so their scores are low or cannot be computed. Alternative data (telecom and utility payments, spending patterns) can show how they repay.
- Financial AI must be able to explain its decisions and must not be unfair across protected attributes such as gender and age (Korean Financial Services Commission AI guideline).
- Rejected applicants need more than reasons: they need a path to approval made of **actions they can take**. A path must not ask for changes that are impossible (age, past late payments) or easy to game (app login count).

## 2.2 Data

| Data | Size | Use |
|---|---|---|
| GMSC (`cs-training.csv`, Kaggle) | 150,000 borrowers (149,999 after cleaning), 10 variables, 6.68% default | Main data. Target `SeriousDlqin2yrs` (90+ days late within 2 years) |
| Alternative-data simulator | 5 mission variables + 3 extra variables + gender | The 5 mission variables are calibrated to an observed Pearson r of −0.32 with default |
| German Credit (UCI) | 1,000 applicants, real gender | Secondary fairness check on real gender |
| UCI Taiwan credit card data | 30,000 clients, 6 months of history | Calibration of the post-approval usage simulator |

**Thin-filer definition:** at most 2 open credit lines and loans and no real-estate loans (7.7% of GMSC). The mission rule (2 or more past-due columns missing, or less than 12 months of card history) flags 0% of raw GMSC, so we use this proxy (`is_thin_filer_mission` is implemented).

## 2.3 Split and evaluation rules

| Split | Share | Use |
|---|---|---|
| train | 70% (104,999) | Model comparison: 5-fold CV repeated 5 times (25 folds) |
| validation | 15% (22,500) | Monotonic-constraint loss, cutoff and mitigation tuning |
| test | 15% (22,500) | Evaluated **once** by the shipped model (fit on train + validation). All official figures |

- The split is stratified on default, and `data/processed/split.csv` fixes it for every stage.
- 95% confidence intervals for official figures come from 500 bootstrap samples of the test rows.
- All random steps are seeded, and settings live only in `configs/*.yaml`.

## 2.4 Experiments

| Experiment | Question | Setup | Chapter |
|---|---|---|---|
| Model comparison | Which algorithm, feature set and imbalance method work best | {LR, LightGBM, XGBoost} × {GMSC only, alternative only, both} × {none, class weights, SMOTE}, 27 runs × 25 folds | 6 |
| Monotonic constraints | How much AUC do 13 constraints cost | Constrained vs. unconstrained, validation | 6 |
| Thin-filer lift | Does alternative data help thin-filers | GMSC only vs. both with the same setup, paired bootstrap | 5, 6 |
| SHAP | What does the model rely on, why was this person rejected | TreeExplainer, test set | 7 |
| DiCE recourse | Can rejected applicants reach approval | Horizons 6, 9, 12, 18, 24 months, at most 3 variables, target 495 | 8 |
| Fairness | Do groups differ, and can the gap be reduced | DI, EO gap, threshold adjustment vs. reweighting | 9 |
| ANOVA | Are performance differences significant | By feature set, by algorithm, segment × feature set | 10 |
| B-score | Can post-approval records separate the grey zone | 12-month record simulation, logistic B-score, actions and guidance | 11 |
| Audit | Are recourse, fairness, stability and sensitivity sound | 3 retrains, varied mission r and thin-filer rules | 12 |
| German Credit | Is the model fair on real gender data | Separate small model, out-of-fold predictions | 13 |

## 2.5 Scoring and metrics

**Score:** the probability of default (PD) is turned into log-odds and then a score (`configs/scoring.yaml`). Good-to-bad odds of 50:1 (PD about 2%) map to 600, and each doubling of the odds moves the score by 50 points (PDO 50). The range is 0 to 1000.

| Grade | Score | Rough PD | Decision |
|---|---|---|---|
| A | 600 and above | below 2% | Approve |
| B | 530 to 599 | 2 to 5% | Approve |
| C | 475 to 529 | 5 to 10% | Approve (small-line band in the B-score stage) |
| D | 420 to 474 | 10 to 20% | Reject (path offered) |
| E | below 420 | 20% and above | Reject (path offered) |

The cutoff is 475. The recourse target is 495, a margin that keeps approval after retraining.

| Metric | Meaning |
|---|---|
| AUC | Chance that a random defaulter gets a higher risk score than a random non-defaulter |
| KS | Largest gap between the cumulative score distributions of defaulters and non-defaulters |
| PSI | Shift in the score distribution between training and evaluation data (below 0.1 is stable) |
| Brier | Mean squared error between predicted probability and outcome (calibration) |
| DI (Disparate Impact) | Lowest ÷ highest group approval rate (0.8 or more passes) |
| EO gap (Equalized Odds) | Largest group difference in approval rate among repaid and among defaulted applicants (0.10 or less) |
| Recourse coverage | Share of rejected applicants who get a path to the target score within the horizon |
| η² (eta squared) | Share of variance explained by group differences in ANOVA (effect size) |

## 2.6 How to read this report

- Chapters 3 to 13 are the stage reports written during the project (`reports/*.md`), included as they are. The first quote in each chapter states that stage's premise (for example, that the alternative data is simulated).
- Some chapters were written with model v1.0. They start with a **v2.0** quote that gives the changed figures; the official figures are in the table in 1.2. v2.0 is the v1.0 setup plus age-band reweighting (team meeting, 26 November 2026).
- Figure numbers follow the figure files (`reports/figures/NN_*.png`), so they match mentions such as "Figure 06" in the text. Figures 16 to 19 were drawn for this report from the result files.
- File links point to the GitHub repository.

## 2.7 Team roles

| Name | Role | Work |
|---|---|---|
| 김원빈 | Data, modeling | Data cleaning, alternative-data simulator, thin-filer rule, actionability metadata, model comparison and monotonic training, score conversion |
| 채민규 | XAI, fairness, statistics | SHAP and rejection reasons, DiCE recourse and cost function, fairness checks and mitigation, ANOVA |
| 윤제진 | MLOps, serving | Docker, MLflow server and Model Registry, FastAPI, Streamlit dashboard, post-approval API and screens |
| 이민지 | PM | Reports, presentations, meeting notes, mentor contact |

# 3. Data cleaning

<!-- include reports/data_report_en.md -->

# 4. Exploratory data analysis (EDA)

<!-- include reports/eda_report_en.md -->

# 5. Alternative-data simulator

<!-- include reports/simulator_report_en.md -->

# 6. Model training, comparison and official results

<!-- include reports/model_report_en.md -->

# 7. Explainability: SHAP and rejection reasons

<!-- include reports/xai_report_en.md -->

# 8. Recourse: DiCE Actionable Recourse

<!-- include reports/recourse_report_en.md -->

# 9. Fairness check and bias mitigation

<!-- include reports/fairness_report_en.md -->

# 10. Statistical tests: ANOVA

<!-- include reports/anova_report_en.md -->

# 11. Post-approval management: B-score

<!-- include reports/lifecycle_report_en.md -->

# 12. Model audit

<!-- include reports/audit_report_en.md -->

# 13. Secondary experiment: German Credit

<!-- include reports/german_report_en.md -->

# 14. System implementation

## 14.1 Services

All services run from one Docker Compose file (`docker compose up --build`). The dashboard never loads model files; it asks the API for every prediction and metric, so its image has no ML libraries.

| Service | Address | Role |
|---|---|---|
| `api` (FastAPI) | http://localhost:8000/docs | Loads the shipped model and SHAP explainer at start-up; computes scores, explanations, paths and reviews; serves result files (`reports/`) |
| `dashboard` (Streamlit) | http://localhost:8501 | Credit officer screens; calls only the API |
| `mlflow` | http://localhost:5000 | Run tracking and Model Registry (`xai-credit-scoring@production`); copies the committed snapshot `mlflow_seed/` on first start |
| `dev` (profile) | http://localhost:8888 | Python 3.12 with all libraries for training, reports and tests |

- Ports are open on this PC only by default (`127.0.0.1`, `::1`). Settings are in `.env` (example: `.env.example`); secrets are never committed.
- Library versions are pinned to match the shipped model (scikit-learn 1.9.1, xgboost 3.4.1, MLflow 3.16).

## 14.2 API

| Endpoint | What | Response time |
|---|---|---|
| `POST /predict` | Score 0 to 1000, grade, decision, probability of default, thin-filer flag | about 0.03 s |
| `POST /explain` | Top 5 rejection reasons (value, SHAP contribution, sentence), SHAP per feature | |
| `POST /recourse` | DiCE path: at most 3 variables, target values, months, reasons, approval chance on retrained models | about 0.5 s |
| `POST /lifecycle/review` | First line, B-score review from 12 months of records, action and new line, reasons, guidance | about 0.2 s |
| `GET /lifecycle/presets`, `/lifecycle/summary` | 3 example records, post-approval summary | |
| `GET /fairness`, `/fairness/mitigation` | DI, EO and approval rate per group, before vs. after mitigation | |
| `GET /metrics` | AUC, KS, F1, confusion matrix, ROC and PR curves, grade table | |
| `GET /anova`, `/recourse/summary`, `/explain/global`, `/explain/global/summary-plot`, `/features`, `/health` | Statistical tests, coverage by horizon, global SHAP, input descriptions, status | |

Missing inputs are filled with training medians, and raw inputs get the same cleaning rules as in training (special codes 96/98, missing or zero income, utilization outliers) (`src/models/predictor.py`).

## 14.3 Dashboard

The left sidebar has 6 pages (labels in Korean).

| Page | What |
|---|---|
| Applicant review | Example or typed applicant → score gauge, grade, decision, rejection reasons, approval path (18 months) |
| XAI analysis | SHAP waterfall per applicant, global feature importance, summary plot |
| Post-approval management | First line from the application score → 12 months of records (3 examples or edit the table) → B-score, action, new line, reasons, guidance |
| Fairness | Approval rate by gender and age band (95% CI), DI, EO, before vs. after mitigation |
| Model performance | AUC, KS, confusion matrix, ROC and PR curves, grade table |
| Statistical tests | ANOVA results and Tukey HSD |

## 14.4 Quality control

- **Tests:** 238 pytest tests pass and 2 are skipped (in the dev container; some tests skip when uncommitted data is missing). They check the simulator correlation range, seed reproducibility, monotonic predictions, YAML schemas, target leakage, API responses, and the disclaimer and KO/EN pairs in documents.
- **CI:** GitHub Actions runs pytest on Python 3.12 for every PR and every push to `main`.
- **Collaboration:** feature branch → PR → CI pass → merge. 20 PRs (#1 to #20) were merged before this report.
- **Reproducibility:** fixed seeds, settings only in `configs/*.yaml`, one split file. The MLflow snapshot is committed, so runs and the registered model are visible right after cloning (`tests/test_mlflow_seed.py` checks it against the official results).

## 14.5 MLflow record layout

<!-- include reports/mlflow_schema_en.md demote -->

# 15. Conclusions, limits and future work

## 15.1 Conclusions

1. **Alternative data improved thin-filer scoring.** With the same setup, thin-filer AUC rose from 0.852 to 0.930 (+0.078), and in the ANOVA the feature-set effect is very large (η² 0.98). The gain is larger for thin-filers than for others (two-way ANOVA interaction, p = 0.003). The alternative data is simulated, so the size of the gain is optimistic.
2. **An explainable model still beat the charter targets.** 13 monotonic constraints cost no AUC (0.000), and the test AUC is 0.946 with KS 0.745. Every decision splits exactly into SHAP contributions, so rejection reasons never disagree with the decision.
3. **Fairness was measured and fixed.** v1.0 had an age-band EO gap of 0.121, above the limit. Instead of age-specific cutoffs, which use age directly in the decision, we chose reweighting and cut the gap to 0.025 at a cost of 0.003 AUC.
4. **Rejections come with actionable paths.** 89.98% of rejected applicants get a path to 495 within 18 months using at most 3 variables. Variables that cannot change or are easy to game are left out of paths and shown for reference only.
5. **Approval is a start, not the end.** The grey zone that the application score cannot separate is approved with a small line and re-scored with 12 months of records to adjust the line. This is what sets the project apart.

## 15.2 Limits

- **Simulation bias:** like the mission example, the simulator uses the real default value for every row, test rows included. Results with alternative data are optimistic; the GMSC-only results (CV AUC 0.864) are the realistic reference.
- **Correlation rule:** the 5 mission variables are calibrated to an observed r of −0.32, so each is stronger than any real credit variable. That is why the top two SHAP features (app login frequency, regular payment count) are simulated variables. Both are left out of paths because of gaming risk.
- **Gender is simulated** and independent of default. The real-gender check uses German Credit only (1,000 applicants).
- **Stability:** retraining with the same setup changes 27.9% of decisions within ±30 points of the cutoff. This is why the recourse target is 495.
- **PSI** compares random samples of the same population, so it is near 0 by construction. GMSC has no dates, so drift over time was not tested.
- **Post-approval records** are simulated with the structure of real card data, and the line sizes, interest rates and loss rates are assumptions. The real effect of following the guidance cannot be tested.
- Grade bands, the approval rule and path costs are team assumptions, not values from a lender.

## 15.3 Future work

1. **Real alternative data:** replace the simulation with real telecom and utility payment data (for example, the Korea Credit Information Services CreDB) and measure again.
2. **Validation over time:** test drift (PSI) and the retraining cycle on dated data.
3. **Recourse horizon:** choose the official horizon between 18 months (89.98%) and 24 months (90.5%) and settle the grey-zone policy.
4. **Stability:** reduce decision changes after retraining with model averaging or a hold band around the cutoff.
5. **More realistic paths:** cap how much utilization can drop per month, and center guidance on loan repayment rather than on telecom and utility payments.

# Appendix A. How to reproduce

Run every command from the repository root. Raw data (`data/raw/cs-training.csv`; optional: `german.data`, `taiwan/UCI_Credit_Card.csv`) is not committed; download it as described in `data/README.md`. The trained models and result files are in the repository, so the services run without the data.

```bash
# Services (API :8000, dashboard :8501, MLflow :5000)
docker compose up --build

# Data → simulator → model comparison, constraints, final model (about 15 to 25 min) → Model Registry
docker compose --profile dev run --rm dev python -m src.data
docker compose --profile dev run --rm dev python -m src.data.simulator
docker compose --profile dev run --rm dev python -m src.models.train --stage all
docker compose --profile dev run --rm dev python -m src.models.registry

# Fairness, DiCE recourse, post-approval management, audit
docker compose --profile dev run --rm dev python -m src.fairness
docker compose --profile dev run --rm dev python -m src.fairness.mitigation
docker compose --profile dev run --rm dev python -m src.explainer.recourse
docker compose --profile dev run --rm dev python -m src.lifecycle
docker compose --profile dev run --rm dev python notebooks/audit.py

# Tests
docker compose --profile dev run --rm dev pytest
```

This report (figures 16 to 19 and the HTML; Korean figures need a host font) and its PDF:

```bash
docker compose --profile dev run --rm -v C:/Windows/Fonts/NanumGothic.ttf:/fonts/ko.ttf:ro \
  -e KO_FONT_PATH=/fonts/ko.ttf dev python notebooks/experiment_report.py
chrome --headless --no-pdf-header-footer --generate-pdf-document-outline \
  --print-to-pdf=docs/experiment_report_en.pdf docs/experiment_report_en.html
```

# Appendix B. Data sources and references

- Credit Fusion and Will Cukierski (2011). Give Me Some Credit. Kaggle. https://www.kaggle.com/competitions/GiveMeSomeCredit
- Hofmann, H. (1994). Statlog (German Credit Data). UCI Machine Learning Repository. https://doi.org/10.24432/C5NC77 (CC BY 4.0)
- Yeh, I-C. (2009). Default of Credit Card Clients. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H (CC BY 4.0)
- Lundberg, S. M. and Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. NeurIPS.
- Mothilal, R. K., Sharma, A. and Tan, C. (2020). Explaining Machine Learning Classifiers through Diverse Counterfactual Explanations (DiCE). FAT* 2020.
- Kamiran, F. and Calders, T. (2012). Data Preprocessing Techniques for Classification without Discrimination. Knowledge and Information Systems 33.
- Hardt, M., Price, E. and Srebro, N. (2016). Equality of Opportunity in Supervised Learning. NeurIPS.
- Chen, T. and Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. KDD.
- Financial Services Commission, Korea (2021). AI Guidelines for the Financial Sector.
