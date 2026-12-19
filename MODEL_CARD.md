# Model Card — Credit Risk (Bad-Credit) Classifier

**Author:** Oladayo Omotayo (MSc Data Science, University of Aberdeen)
**Selected model:** Random forest (200 trees, class-weighted), chosen by
5-fold cross-validated ROC-AUC on the training set. Logistic regression
and histogram gradient boosting were compared; see README for all results.

## Intended use

- **In scope:** demonstrating an end-to-end credit-risk workflow —
  preprocessing, class-imbalance handling, cost-sensitive thresholding
  and fairness auditing — for portfolio/educational purposes.
- **Out of scope:** any real lending, pricing, or applicant-screening
  decision. The training data is from 1990s Germany and must not be
  used to judge present-day applicants.

## Training data

UCI Statlog (German Credit Data), `german.data`: 1,000 applicants,
20 attributes, 30% labelled bad credit. Donated 1994; original source
Prof. Dr. Hans Hofmann, University of Hamburg; distributed by the UCI
Machine Learning Repository under CC BY 4.0 and downloaded at runtime
(not redistributed here). Stratified 80/20 train/test split (seed 42).

Features are the 17 non-sensitive attributes (checking-account status,
credit history, purpose, savings, employment, housing, job, amounts,
durations, etc.). Personal status/sex, foreign-worker status and age
were **excluded from the features** and used only for auditing.

## Performance (held-out test set, n=200)

| Setting | Accuracy | Precision | Recall | F1 | ROC-AUC | Cost/applicant* |
|---|---|---|---|---|---|---|
| Threshold 0.50 | 0.780 | 0.700 | 0.467 | 0.560 | 0.785 | 0.860 |
| Threshold 0.18 (cost-optimal on out-of-fold train) | 0.515 | 0.369 | 0.867 | 0.517 | 0.785 | 0.645 |
| Approve-everyone baseline | 0.700 | — | 0.000 | — | — | 1.500 |

\* UCI cost matrix: false negative (bad credit approved) = 5,
false positive (good credit flagged) = 1. Cross-validated ROC-AUC on
the training set was 0.786 ± 0.045. Note logistic regression scored
higher on the test set (ROC-AUC 0.804); with n=200, model ranking is
uncertain and the simpler model may be preferable in practice.

## Fairness findings

Audit at threshold 0.18 on the test set (full tables in
`results/fairness_by_sex.csv` and `results/fairness_by_age_group.csv`):

- **Sex (as encoded):** flag rate 0.689 (female, n=61) vs 0.712 (male,
  n=139); FPR near-identical (0.634 vs 0.636); recall lower for female
  applicants (0.800 vs 0.900), based on only 20 vs 40 bad-credit cases.
- **Age:** flag rate highest for ≤24 (0.821, FPR 0.750); precision
  declines with age (0.531 for ≤24 to 0.227 for 50+), so flagged older
  applicants are mostly good credits.
- Subgroup counts are small; all subgroup rates have wide uncertainty
  and should not be quoted as precise disparities.

## Limitations

- Historical, small, single-country data with dated encodings
  (Deutsche Mark amounts; sex conflated with marital status;
  "foreign worker" as an attribute). Base rates and relationships will
  not match modern portfolios.
- "Good/bad" is a coarse historical label, not a fixed-horizon default
  definition; outcomes for rejected applicants are unobserved
  (reject-inference / selection bias).
- No probability calibration, hyperparameter tuning, or uncertainty
  quantification; threshold choice assumes the published 5:1 cost
  ratio, which may not reflect any real lender's costs or obligations.
- Excluding sensitive attributes does not remove proxy discrimination
  through correlated features (job, housing, purpose, savings).

## Ethical considerations

- Credit decisions affect access to housing, transport and financial
  inclusion. A cost function that only counts lender losses (as the 5:1
  matrix does) ignores harm to wrongly flagged applicants; at the
  cost-optimal threshold ~63% of good applicants are flagged.
- Fairness criteria conflict: equal flag rates, equal FPR and equal
  recall generally cannot all hold when base rates differ. Choosing
  which to prioritise is a policy/legal decision, not a modelling one,
  and in many jurisdictions using sex, age or nationality in credit
  decisions is restricted — hence their exclusion here, with auditing
  retained.
- Any real system would need representative current data, documented
  label definitions, calibration and stability monitoring, adverse-
  action explanations for declined applicants, human review routes,
  and ongoing subgroup monitoring before and after deployment.
