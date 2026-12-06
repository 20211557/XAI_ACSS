# Post-approval management (B-score) report: small lines, re-scoring, guidance

> Educational use only. Not for real financial decisions. Post-approval account behavior and the alternative variables are simulated; credit lines, interest rates and recovery rates are illustrative assumptions.

- Basis: shipped model v2.0 (`models/xgboost_v2.0.joblib`, age-band reweighting), test set of 22,500 applicants, 2026-12-06.
- Code: `src/lifecycle/` (`accounts.py`, `behavior.py`, `bscore.py`, `economics.py`, `guidance.py`, `checks.py`, `taiwan.py`). Tests: `tests/test_lifecycle.py`. Settings: `configs/lifecycle.yaml` (every assumption and its evidence).
- Run (dev container): `python -m src.lifecycle` (about 2 minutes), `python -m src.lifecycle.taiwan` (no model needed, seconds).
- Outputs: `reports/lifecycle/stage1_summary.json` (line tiers, break-even rates, simulator structure), `stage2_summary.json` (B-score, actions, profit and loss), `stage3_summary.json` (guidance, fairness, ANOVA), `fold_auc.csv`, `taiwan_reference.json`. Monthly records and per-account guidance are in `data/processed/lifecycle_behavior.csv` and `lifecycle_guidance.csv` (not committed).
- The mission's approval rule (score 475), the API and the dashboard are unchanged. This is an extension on top of them.

## Summary

1. **The A-score cannot rank the grey zone.** In the small-line band just above the cutoff (475-529, 1,731 accounts, 140 defaults) the A-score AUC is 0.554. Defaulters and non-defaulters have almost the same mean predicted PD (7.4% and 7.1%). This uses the real model and the real labels.
2. **A B-score with 12 months of account behavior reaches 0.735 there (+0.181).** The behavior is simulated, but its structure is calibrated to real card data (UCI Taiwan, 30,000 clients), where the same gain is +0.192.
3. **That information manages lines after approval.** Accounts cut at month 12 later defaulted at 14.4% (decrease) and 28.3% (suspend), kept accounts at 0.95%. 808 small-line accounts were stepped up and later defaulted at 3.0%.
4. **Customers get reasons and a path.** 94.9% of small-line customers get a path reachable within 6 months, 99.9% within 12. Paths aim 15 points above the bar, so 80% or more of 20 refit B-scores still pass them.
5. **Declining below 455 has an economic reason.** At a real default rate of 45.8%, no recovery assumption covers the loss within the legal maximum rate of 20%.

## 1. Background and goal

Mentoring feedback: the project lacked a clear goal and differentiator; look at how card issuers and banks run credit risk models.

- A bank loan can rarely be changed before maturity, so banks rely on the application score (A-score) and stay conservative with thin-filers who lack information.
- Card issuers can adjust a line every month, so they start small and raise it as the record builds (behavior score, B-score).

This extension keeps the mission's loan-screening frame and adds the card issuer's management: approve the grey zone with a small line instead of declining, re-score after 12 months of use, and explain the result and how to improve it. With a revolving loan (overdraft line) the product stays within the mission's "loan" scope.

## 2. Design

```
Application - A-score (shipped model v2.0)
  ├─ 530 or more: standard line 10,000,000 KRW (8% a year)
  ├─ 475-529: small line 2,000,000 KRW (15% a year)
  └─ below 475: declined (DiCE approval paths, existing feature)
        ↓ 12 months of use after approval (simulated)
B-score review (month 12)
  ├─ grades A, B (530 or more): small lines step up to 5,000,000 KRW, standard lines kept
  ├─ grade C: kept
  ├─ grade D: line cut by 50% (never below the balance)
  └─ grade E: suspended (line shrinks to the balance)
        ↓
Reasons and guidance (for the review in 6 or 12 months)
```

| Scenario | Small-line band | Approval rate (all / thin-filers) |
|---|---|---|
| `spec` (main, mission rule unchanged) | 475-529 | 86.9% / 75.9% |
| `extended` (comparison) | 455-529 | 88.8% / 78.4% |

The report uses `spec`. The B-score is trained on the 19,980 accounts approved under `extended`, which contains both scenarios.

## 3. Line tiers and break-even rates (real data)

Default rates per band are real GMSC labels. The break-even rate is the lowest annual rate at which interest from non-defaulters covers the loss from defaulters, over 9 assumptions (LGD 0.4, 0.6, 0.8 times line use 30%, 50%, 100%). Funding and operating costs are left out, so a real lender needs more.

| A-score band | Accounts | Real default rate | Break-even rate | Assumptions within 20% |
|---|---|---|---|---|
| Standard (530+) | 17,816 | 0.85% | 0.3-1.5% | 9/9 |
| Small (475-529) | 1,731 | 8.1% | 3.5-15.2% | 9/9 |
| Extension (455-474) | 433 | 13.6% | 6.3-27.3% | 7/9 |
| Below 455 | 2,520 | 45.8% | 33.7-146.2% | 0/9 |

- The small band can be priced, but with little room. That is the reason to start small and manage, not to rely on price alone.
- Below 455 no assumption covers the loss at the legal maximum rate, so a decline can be explained as "risk that no lawful rate can carry".

## 4. Behavior simulator and real-data calibration

### 4.1 Method

GMSC has no post-approval months, so they are simulated. Each account gets a monthly stress built from a liability consistent with its real default label, an account-level difference and a persistent monthly shock. The stress sets the month's days-past-due bucket (0-3; 90+ days happens after the window) and line use. The GMSC label (90+ days past due within 2 years) is assumed to happen after the 12-month window, so the B-score predicts default after the window from the 12 months inside it.

Three alternative variables are simulated monthly as well (telecom bill paid, utility bill paid, spending consistency). Each starts from the account's value at approval and moves with the same monthly stress, so it adds no new default information. Only the variables the customer can act on (ACTIONABLE in `actionability.yaml`) are used.

### 4.2 Calibration to real data

The first settings did not match real data (grey-zone gain +0.32, about 1.7 times the real one). The structure, not the level, was then calibrated to UCI Taiwan card data (30,000 clients, 6 months of payments and bills). Taiwan's 22% default rate comes from a high-risk period and was not copied.

| Structure | Taiwan (real) | Simulator |
|---|---|---|
| Late this month, late next month | 0.762 | 0.757 |
| Mean monthly change in line use | 5.7 pts | 6.4 pts |
| Line use, first vs last month correlation | 0.72 | 0.78 |
| AUC added by line use on top of late history | +0.001 | +0.004 |
| AUC gain in the middle band (application data, then + behavior) | +0.192 (0.547 to 0.739) | +0.181 (0.554 to 0.735) |

Taiwan's label is next-month default, closer than ours, so the target was set at +0.15 to 0.19. The first assumption that line use is the second-strongest signal did not hold in real data and was dropped.

## 5. B-score

- Model: logistic regression (the usual form of a behavior scorecard). Inputs: 6 behavior features, 3 alternative-data features and the A-score log-odds. Same score scale and grades as the A-score (`configs/scoring.yaml`).
- Evaluation: 5-fold out-of-fold predictions within the test set. The shipped model was fit on train+validation, so its A-score there would be overfit.
- Sign rule: every input is oriented so that higher means riskier, and every coefficient must be 0 or more. This is checked on every run, which stops otherwise. `late30_months` (months 30+ days late) overlapped the other late features and got a negative coefficient ("more is safer"), so it was dropped; forcing signs gave the same result (coefficient 0).

| Coefficient (standardized) | Value | | Value |
|---|---|---|---|
| A-score log-odds | 2.28 | Late months in last 3 | 0.13 |
| Missed telecom months | 0.23 | Worst delay bucket | 0.11 |
| Line use, last 3 months | 0.20 | Missed utility months | 0.11 |
| Line use trend | 0.11 | Mean line use | 0.06 |
| Spending inconsistency | 0.05 | Late months | 0.03 |

| AUC | A-score | B-score |
|---|---|---|
| All approved (19,980 accounts, 351 defaults) | 0.873 | 0.905 |
| Small band 475-529 (1,731, 140 defaults) | **0.554** | **0.735** |
| Incl. extension 455-529 (2,164, 199 defaults) | 0.584 | 0.745 |

**What the AUC means.** Take the riskiest-looking 20% (346 accounts) of the small band. Picked by the A-score, it holds 38 of the 140 defaulters (27%), and the default rate is 11.0% in the picked group vs 7.4% in the rest. Picked by the B-score, it holds 70 (50%), with 20.2% vs 5.1%. The model is not better; it has more information. The A-score already spent its information when it formed this band.

## 6. Month-12 management

| Action | Accounts | Later default rate | Small-band thin-filers (accounts / default rate) |
|---|---|---|---|
| Step-up (small line to 5,000,000 KRW) | 808 | 3.0% | 66 / 4.5% |
| Keep | 18,247 | 0.95% | 52 / 7.7% |
| Decrease | 319 | 14.4% | 22 / 13.6% |
| Suspend | 173 | 28.3% | 11 / 36.4% |

- **Why a step-up, not full graduation:** small-line accounts re-scored at 530 or more still default more (3.0%) than accounts given the standard line at approval (0.85%). The B-score catches deterioration well but cannot certify, after 12 months, that an account is as safe as a standard one. After calibration (model v1.0), moving these accounts straight to the standard line and rate raised the loss versus no review (+67.5 million KRW); the 5,000,000 KRW step-up lowered it.
- **Profit and loss (illustration only):** versus no review, the loss goes from 1.064 to 1.049 billion KRW (-1.4%) and the net from 3.449 to 3.529 billion KRW (+2.3%). These multiply assumed lines, rates, recoveries and line use, so the amounts are not evidence. The evidence is the break-even rates (section 3) and the default rates per action above.

## 7. Reasons and guidance

### 7.1 Who and which goal

- Guided: every small-line account (1,731) and standard-line accounts that were decreased or suspended (160).
- The target score comes from the action table and the grade cutoffs: cut lines aim to be restored (475), other small lines aim for a step-up (530).
- Reasons: the two behavior inputs that raise the B-score PD the most (coefficient times the account's value), as sentences. When every behavior input is better than average, the reason shown is "credit assessment at approval" (not actionable, never suggested).

### 7.2 Path calculation

DiCE is not used. B-score inputs are all summaries of the last 12 months and do not move independently, so changing them one by one (as DiCE does) can propose impossible combinations, such as no late month in the last 3 months while the line-use trend stays the same. The record itself is extended instead:

1. Append 6 months (12 if 6 is not enough) to the real 12 months: loan and telecom and utility bills paid on time, spending consistency at its recent level, line use u (5% steps).
2. Rescore the same 12-month window and keep the highest u that reaches the target plus a margin (the easiest path).
3. Old late months are not erased; they leave the window with time. This matches the team rule that late counts cannot decrease.

**Margin of 15 points.** Same reason as the A-score paths aiming 20 points above the cutoff. The B-score is refit 20 times on 80% samples; a path's keep rate is the share of refits that still score it at or above the bar. The margin is the smallest value at which at least 99% of the paths in each group keep a rate of 0.8 or more.

| Margin | Small: reachable in 6 / 12 months | Small: paths kept >= 0.8 | Cut standard: paths kept >= 0.8 |
|---|---|---|---|
| 0 | 99.5% (6 months) | 29.8% | 51.3% |
| 5 | 98.4% / 100% | 87.6% | 79.4% |
| 10 | 97.1% / 100% | 99.8% | 95.0% |
| **15** | **94.9% / 99.9%** | **100%** | **99.4%** |
| 20 | 91.7% / 99.4% | 100% | 100% |

Before the alternative-data inputs the same rule gave 5. Overlapping inputs make refits move more. Some refits flipped the sign of `late_months` and `spending_inconsistency` (both small coefficients); the B-score in use has correct signs.

### 7.3 Results

| Group | Accounts | 6 months | 12 months | Not reachable | Required balance (median; share of the line granted at approval) | 6 months without paying bills on time |
|---|---|---|---|---|---|---|
| Small band | 1,731 | 94.9% | 5.0% | 0.1% | 700,000 KRW (35%) | 77.4% |
| of which thin-filers | 151 | 92.1% | 7.3% | 0.7% | 700,000 KRW (35%) | 75.5% |
| of which kept | 591 | 88.8% | 10.8% | 0.3% | 500,000 KRW (25%) | 58.7% |
| of which suspended | 118 | 91.5% | 8.5% | 0% | 700,000 KRW (35%) | 42.4% |
| Cut standard lines | 160 | 100% | 0% | 0% | 8,500,000 KRW (85%) | 96.9% |

- Within the model, paying telecom and utility bills on time changes reachability a lot in the small band, above all for kept and suspended accounts. The size is not used as evidence (section 11). The last column, reachability without that action, is the conservative reading.
- Most cut standard lines recover with on-time payment alone, because recent late months leave the "last 3 months" input within 6 months.
- 52.6% of small-band customers only need to keep today's line use; 47.3% need to lower the balance.
- Customer messages give amounts only. Line use is measured against the line granted at approval, and some lines changed at month 12 (decrease, suspend, step-up), so a share "of the line" would not match today's line.

**Examples** (customer messages never mention the score or the model; shown in English, the Korean text is in `lifecycle_guidance.csv`)

- Reasons: telecom bill missed in 4 of 12 months; average line use 57% over 12 months.
  Message: pay your loan, telecom and utility bills on time every month for the next 6 months and keep the balance at or below 500,000 KRW; you can then be eligible for a higher line at the review in 6 months.
- Reasons: utility bill missed in 5 of 12 months; telecom bill missed in 3 of 12 months.
  Message: Not within 6 months, but: pay your loan, telecom and utility bills on time every month for the next 12 months and keep the balance at or below today's level (about 90,000 KRW); you can then be eligible for a higher line at the review in 12 months.
- Reasons: late in 3 of the last 3 months; longest delay 30-59 days.
  Message: pay your loan, telecom and utility bills on time every month for the next 6 months and keep the balance at or below 600,000 KRW; you can then be eligible to have the line restored at the review in 6 months.

The guidance guarantees only what the model computes. There are no real records after month 18, so the outcome of customers who follow it cannot be checked.

## 8. Fairness of the post-approval actions

The existing thresholds (`configs/config.yaml`: DI 0.8-1.25, Equalized Odds gap at most 0.10) and functions (`src/fairness/metrics.py`) are reused. Two favorable outcomes: (1) not having the line cut (all approved accounts), (2) a step-up (small band).

**One seed is not enough.** With the default seed the step-up age-band EO gap was 0.042 (pass); over 20 simulation seeds it averages 0.123 and half fail. The report therefore uses the distribution over 20 seeds plus a noise baseline: group labels shuffled within each label value (group sizes and defaulters per group kept, 2,000 runs).

| Outcome | Attribute | Defaulters per group | Real (20 seeds): EO mean / fail share | Noise baseline: EO mean / fail share | Lowest DI |
|---|---|---|---|---|---|
| Not cut | Gender | 127, 165 | 0.055 / 10% | 0.045 / 8% | 0.995 |
| | Age band | 67, 165, 60 | 0.074 / 20% | 0.088 / 35% | 0.984 |
| Step-up | Gender | 51, 89 | 0.072 / 25% | 0.059 / 18% | 0.890 |
| | Age band | 35, 78, 27 | 0.123 / 50% | 0.106 / 48% | 0.852 |

- DI passes everywhere.
- EO gaps come almost entirely from defaulters (FPR); gaps among non-defaulters (TPR) average 0.035 or less.
- Real gaps are close to the noise baseline, and the worst group changes from seed to seed (step-up by age: 20-34 nine times, 55+ eight times, 35-54 three times). Gender is simulated independently of default, so the model has no path to treat genders differently.
- **Decision:** the gaps are explained by sample size, so they were not mitigated. Separate thresholds per group would also use a protected attribute directly in the decision. Fairness cannot be claimed either: with 27-165 defaulters per group there is not enough power to judge EO at 0.10. A real lender should recheck once more defaults accumulate.
- The A-score brought the age-band EO gap from 0.121 (v1.0) to 0.025 (v2.0). This check makes sure the post-approval step does not undo it.

**Fairness of the guidance.** In the small band, the favorable outcome is getting a path reachable within 6 months, checked against the same thresholds (default seed).

| Attribute | Reachable within 6 months, by group | DI | TPR gap | FPR gap |
|---|---|---|---|---|
| Gender | women 95.1%, men 94.7% | 0.996 | 0.005 | 0.039 |
| Age band | 20-34 96.5%, 35-54 95.0%, 55+ 94.2% | 0.976 | 0.019 | 0.120 |
| Thin-filer | thin-filers 92.1%, others 95.2% | 0.967 | 0.028 | 0.056 |

- DI passes everywhere and the gaps among non-defaulters (TPR) are 0.03 or less. The age-band FPR gap (0.120) compares groups of 27-78 defaulters, the same sample problem as above.
- Thin-filers reach a path 3.1 points less often. That is within the threshold, but since the feature exists for thin-filers, it is a figure to watch in operation.

## 9. ANOVA (repeated K-fold AUCs, 5 x 5)

Uses the existing `src/statistics/anova.py`. Fold AUCs share training data, so p-values are approximate.

**Two-way: model x segment (approved accounts)**

| | A-score | B-score | Gain |
|---|---|---|---|
| Thin-filers | 0.833 | 0.876 | +0.044 |
| General | 0.869 | 0.902 | +0.033 |

- Model (F 13.0, p < 0.001, partial eta squared 0.12) and segment (F 8.5, p = 0.004, 0.08) are significant.
- The interaction is not (ANOVA p = 0.62; paired test on the same folds p = 0.084, thin-filer gain larger in 14 of 25 pairs). There is no evidence that the B-score helps thin-filers more; it helps both groups about equally.

**One-way: three models in the small band (Tukey HSD)**

- A-score 0.556, behavior only 0.703, B-score 0.736 (F 121.0, p < 0.001, eta squared 0.77, large).
- All three differ significantly: B-score vs A-score +0.181, behavior only vs A-score +0.147, B-score vs behavior only +0.033 (p = 0.024).

## 10. v1.0 vs v2.0

| Item | v1.0 | v2.0 (before alt. data) | v2.0 (current) |
|---|---|---|---|
| Small-band real default rate | 9.3% | 8.1% | 8.1% |
| Small-band highest break-even rate | 17.8% | 15.2% | 15.2% |
| Extension: assumptions within 20% | 8/9 | 7/9 | 7/9 |
| Small-band AUC (A to B) | 0.538 to 0.719 | 0.554 to 0.727 | 0.554 to 0.735 |
| Step-ups / later default rate | 675 / 4.0% | 739 / 3.7% | 808 / 3.0% |

The conclusion holds across models: the A-score barely ranks the grey zone and behavior fills the gap.

## 11. Limitations

- **Post-approval records are simulated.** Their structure follows real Taiwan data, but they are not GMSC customers' records. The size of the B-score gain comes from the calibration; the real evidence is Taiwan's +0.192.
- **Taiwan is a different population:** 2005 Taiwanese card clients (22% default), next-month label, and no alternative data, so the monthly structure of the alternative variables is assumed (with no new default information, to limit the risk).
- **Amounts are assumptions:** lines, rates, LGD and CCF. Profit and loss amounts are illustrations.
- **The margin was chosen and reported on the same test set.** The A-score's 495 was set the same way. Validation data cannot replace it, because the shipped model was trained on it and its A-scores there are overfit; splitting the test set into a selection half and a reporting half would be stricter.
- **The guidance cannot be validated:** there are no records after month 18.
- **The guidance means "the score rises", not "the risk falls".** This matters most for paying bills on time. Missed telecom months have the largest behavior coefficient (0.23), above the loan delinquency inputs, yet the three alternative inputs add only +0.008 to the small-band AUC (0.727 to 0.735). Monthly missed bills re-measure the payment habit at approval, which makes the coefficient large, and in this project that habit is simulated from the default label. So "paying bills on time changes reachability a lot" (77.4% to 94.9% within 6 months) is a property of the simulated data and the model, not evidence of a real effect. The existing DiCE paths also treat telecom and utility payment rates as actionable, so the action stays in the guidance, and section 7.3 shows reachability without it.
- **The 12-month path's review window overlaps the label period.** The month-24 review looks at months 13-24, the period in which default is assumed to happen. Applying a B-score trained on months 1-12 to later windows also assumes that customer behavior keeps the same structure.
- **Fairness checks lack power** (section 8).
- **Overlapping inputs:** `util_mean` and `util_last3`, and the three alternative inputs, share information. The B-score in use has correct signs, but some refits flipped small coefficients.

## 12. Future work

1. **Gradual reduction of line use:** paths now assume the target use from the next month; a monthly limit on the reduction would be more realistic.
2. **Real data:** Korean credit data (Korea Credit Information Services CreDB, by application) for post-approval records; the Korea Federation of Banks' loan rates by credit score band for the rate assumptions.
3. **Validation:** split the test set so the margin is chosen on one half and reported on the other; reduce overlapping inputs.
4. **Loan-only paths:** since the bill-payment effect has weak support (section 11), paths built only from loan payments and line use could be the default, with on-time bills as an extra.
5. **Spending consistency as an action:** it is actionable, but paths now only assume it stays at its recent level.
6. **API and dashboard:** show the review result, reasons and guidance (윤제진's area).

## Reproduce

```bash
# All in the dev container (needs the shipped model)
docker compose --profile dev run --rm dev python -m src.lifecycle          # stages 1-3, about 2 minutes
docker compose --profile dev run --rm dev python -m src.lifecycle.taiwan   # Taiwan reference (needs data/raw/taiwan/UCI_Credit_Card.csv)
docker compose --profile dev run --rm dev python -m pytest tests/test_lifecycle.py
```

The Taiwan data is the CSV copy of UCI "default of credit card clients" (Hugging Face `scikit-learn/credit-card-clients`), placed in `data/raw/taiwan/` (not committed).
