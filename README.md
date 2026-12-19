# Credit Risk Modelling

## In plain English

**The problem.** When someone applies for a loan, the lender has to decide
whether they are likely to repay. The two possible mistakes are not equally
costly: lending to someone who turns out to be a bad risk typically costs
far more than turning away a good applicant. A fair lender also needs to
know whether its decisions treat different groups of people even-handedly.

**The data.** 1,000 past loan applicants from a well-known public dataset
(700 recorded as good credit risks and 300 as bad), with details such as
checking-account status, credit history, savings, employment and housing.
The data dates from 1994, so this is a demonstration of method, not a tool
ready to lend with today.

**How it works, step by step:**

1. Look at the 1,000 past applicants and what is known about each of them.
2. Set 200 cases aside, untouched, so the final test is fair.
3. Try three different ways of estimating how risky each applicant is,
   without using sex, age or foreign-worker status to make the prediction.
4. Decide where to draw the line for flagging an applicant, weighing the
   cost of each kind of mistake — in this dataset, missing a bad risk counts
   five times as much as wrongly flagging a good applicant.
5. Check the errors separately for women and men and for different age
   groups, to see who bears the cost of the mistakes.

![Workflow](figures/workflow.svg)

**What was found.** The three approaches performed similarly; the simplest,
most explainable one actually did best on the held-back test cases. Drawing
the line where the costs balance best caught 52 of the 60 bad risks in the
test set, instead of 28 — but it also wrongly flagged 89 good applicants.
The strongest single clue was the status of the applicant's checking
account. Error rates also differed by group: bad risks were missed more
often for female applicants, and flagged older applicants were usually good
credits after all.

**What this means for a client.** Where to draw the line is a business
decision, not just a technical one: flagging someone for a manual review is
very different from rejecting them outright, and the right balance depends
on that. Checking fairness by group matters just as much as overall
accuracy, because a single rule can impose very different burdens on
different people.

---

## Technical detail

Predicting "bad credit" risk from loan-applicant attributes, with
cost-sensitive thresholding and a fairness audit — not just accuracy.

**Author:** Oladayo Omotayo — MSc Data Science, University of Aberdeen.
Part of a portfolio targeting graduate data science roles across
business, finance and tech.

See [MODEL_CARD.md](MODEL_CARD.md) for intended use, limitations and
ethical considerations.

## Problem

A lender deciding whether to approve an applicant faces asymmetric
errors: approving someone who turns out to be a bad credit risk
typically costs far more than wrongly turning away a good applicant.
This project therefore asks three questions:

1. How well can bad-credit risk be predicted from applicant attributes?
2. Where should the decision threshold sit, given that asymmetry?
3. Do error rates differ across demographic groups?

The positive class throughout is **bad credit** (the event to catch).

## Data

[Statlog (German Credit Data)](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data)
from the UCI Machine Learning Repository: 1,000 applicants, 20 attributes
(7 numeric, 13 categorical — checking-account status, credit history,
purpose, savings, employment, housing, job, etc.), labelled good (700)
or bad (300) credit risk. Amounts are in Deutsche Marks, which dates
the data: it was donated in 1994 and describes a very different lending
market from today's. That limits any real-world use (see Limitations).

![Class balance and credit amount by outcome](figures/eda_overview.svg)

**Licence / attribution:** Original source Prof. Dr. Hans Hofmann,
Institut für Statistik und Ökonometrie, Universität Hamburg, via the
UCI Machine Learning Repository (dataset 144, donated 1994), distributed
under CC BY 4.0. The raw data is **not** redistributed in this repo
(`data/raw/` is git-ignored); `src/download_data.py` fetches it from UCI.

## Approach

- **Split:** stratified 80/20 train/test (800/200, seed 42). The test set
  is used only for final evaluation; model and threshold selection use
  the training set only.
- **Preprocessing:** median imputation + standardisation for numeric
  features; most-frequent imputation + one-hot encoding for categoricals,
  in a single scikit-learn `Pipeline` (no leakage from test data).
- **Sensitive attributes excluded from features:** personal status/sex,
  foreign-worker status and age are held back for the fairness audit
  only. This does not eliminate proxy discrimination — see below.
- **Imbalance handling:** 30% bad-credit rate, handled with class
  weights (`balanced` / `balanced_subsample`) rather than resampling,
  plus threshold tuning (below). Accuracy alone would reward approving
  everyone (70% accuracy, 0% recall).
- **Models:** logistic regression, random forest (200 trees) and
  histogram gradient boosting, compared by 5-fold cross-validated
  ROC-AUC on the training set.
- **Cost-sensitive threshold:** UCI publishes a cost matrix for this
  dataset — missing a bad credit costs 5× wrongly flagging a good one.
  The threshold minimising expected cost was chosen on out-of-fold
  training predictions, then applied once to the test set.

## Results

Held-out test set (n=200), threshold 0.50 unless stated. All numbers
are from an actual run of `src/train.py` and are saved in
[`results/metrics.json`](results/metrics.json).

| Model | CV ROC-AUC (train) | Test ROC-AUC | Accuracy | Precision | Recall | F1 | Cost/applicant |
|---|---|---|---|---|---|---|---|
| Logistic regression | 0.763 ± 0.058 | 0.804 | 0.745 | 0.552 | 0.800 | 0.653 | 0.495 |
| **Random forest (selected)** | **0.786 ± 0.045** | 0.785 | 0.780 | 0.700 | 0.467 | 0.560 | 0.860 |
| Hist. gradient boosting | 0.781 ± 0.041 | 0.768 | 0.710 | 0.517 | 0.517 | 0.517 | 0.870 |

The random forest was selected on cross-validated ROC-AUC, but the
honest reading is that the three models are close and their CV
intervals overlap. On the test set, logistic regression actually scored
best (ROC-AUC 0.804, and by far the lowest cost at threshold 0.50,
because its class-weighted probabilities flag more bad credits). With
only 200 test cases that difference may be noise, but in a real lending
setting an interpretable logistic model with this profile would be a
serious contender — model selection on a single metric is not the whole
story.

![ROC curves](figures/roc_curves.svg)

### Cost-sensitive threshold

For the selected random forest, the cost-optimal threshold from
out-of-fold training predictions was **0.18**, far below the default
0.50 — a direct consequence of the 5:1 cost asymmetry.

| Threshold (test set) | Accuracy | Precision | Recall | F1 | Cost/applicant | TP / FP / FN / TN |
|---|---|---|---|---|---|---|
| 0.50 | 0.780 | 0.700 | 0.467 | 0.560 | 0.860 | 28 / 12 / 32 / 128 |
| 0.18 (cost-optimal) | 0.515 | 0.369 | 0.867 | 0.517 | 0.645 | 52 / 89 / 8 / 51 |
| Approve everyone (baseline) | 0.700 | — | 0.000 | — | 1.500 | 0 / 0 / 60 / 140 |

Lowering the threshold cuts expected cost from 0.860 to 0.645 per
applicant and catches 52 of 60 bad credits instead of 28 — but it flags
141 of 200 applicants, 89 of them wrongly. Whether that trade is
acceptable depends on what "flagging" means operationally (manual
review vs outright rejection) and on the true cost ratio, which the 5:1
figure only approximates. The threshold is a business decision, not a
purely statistical one.

![Cost vs threshold](figures/cost_threshold.svg)

### What drives predictions?

Permutation importance (mean test ROC-AUC drop when a feature is
shuffled) is dominated by **checking-account status** (0.119), followed
by savings account (0.019), loan purpose (0.013) and other
debtors/guarantors (0.012). This is associational, not causal.

![Permutation importance](figures/feature_importance.svg)

## Fairness audit

Selected model at threshold 0.18, test set. Sex is derived from the
dataset's "personal status and sex" field, which conflates sex with
marital status (and contains no "female: single" cases in practice) —
a reminder of the dataset's age and encoding biases.

| Group | n | Bad-credit rate | Flag rate | TPR (recall) | FPR | Precision |
|---|---|---|---|---|---|---|
| Female | 61 | 0.328 | 0.689 | 0.800 | 0.634 | 0.381 |
| Male | 139 | 0.288 | 0.712 | 0.900 | 0.636 | 0.364 |
| Age ≤24 | 39 | 0.487 | 0.821 | 0.895 | 0.750 | 0.531 |
| Age 25–34 | 66 | 0.333 | 0.667 | 0.818 | 0.591 | 0.409 |
| Age 35–49 | 63 | 0.206 | 0.683 | 0.923 | 0.620 | 0.279 |
| Age 50+ | 32 | 0.188 | 0.688 | 0.833 | 0.654 | 0.227 |

![Fairness slices](figures/fairness_slices.svg)

Findings, with strong small-sample caveats (e.g. only 20 bad-credit
female and 6 bad-credit 50+ test cases, so a couple of cases swing
these rates):

- **Sex:** flag rates (0.689 vs 0.712) and false-positive rates
  (0.634 vs 0.636) are near-identical, but recall is lower for female
  applicants (0.800 vs 0.900) — bad credits are missed more often.
  Similar FPR with different TPR means no single threshold fixes both.
- **Age:** applicants aged ≤24 are flagged most (0.821) with the
  highest FPR (0.750), partly reflecting their higher observed
  bad-credit rate (0.487). Precision falls sharply with age (0.531 for
  ≤24 vs 0.227 for 50+): older applicants who are flagged are usually
  actually good credits. A single global threshold therefore imposes
  very different error burdens by age.
- At the cost-optimal threshold the FPR is ~0.63 overall: most good
  applicants are flagged. Any deployment would need this weighed
  against exclusion harm, not just lender cost.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/train.py   # downloads data from UCI if needed, trains, writes results/ + figures/
```

Outputs: `results/metrics.json`, `results/model_comparison.csv`,
`results/fairness_by_sex.csv`, `results/fairness_by_age_group.csv`,
`results/threshold_cost_curve_oof.csv`,
`results/permutation_importance.csv`, and figures (PNG + SVG) in
`figures/`.

## Repository structure

```
├── README.md
├── MODEL_CARD.md
├── requirements.txt
├── src/
│   ├── download_data.py   # fetches german.data from UCI into data/raw/
│   ├── train.py           # end-to-end training, thresholding, fairness audit
│   └── make_workflow_diagram.py  # plain-English workflow diagram
├── figures/               # PNG + SVG
└── results/               # metrics and audit tables from the reported run
```

## Limitations

- **Old, small, single-source data:** 1,000 applicants from 1990s
  Germany (amounts in DM). Relationships, base rates and encodings
  (e.g. sex/marital status, "foreign worker") do not transfer to modern
  lending. This is a methods demonstration, not a deployable model.
- **Label definition:** "good/bad" is a coarse historical outcome, not
  a modern default definition with a fixed horizon; rejected applicants
  have no outcome at all (reject-inference bias).
- **Small test set:** n=200, so metric differences of a few points and
  all subgroup rates carry wide uncertainty. No confidence intervals
  are claimed.
- **No calibration or hyperparameter search:** probabilities are used
  as-is for thresholding; calibration (e.g. isotonic/Platt) and tuning
  could change the optimal threshold.
- **Fairness audit is descriptive:** excluding sensitive attributes
  does not prevent proxies (job, housing, purpose) from encoding them,
  and equalising one fairness metric generally unequalises another.

## Author

Oladayo Omotayo — MSc Data Science, University of Aberdeen.
