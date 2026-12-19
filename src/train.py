"""Credit-risk (bad-credit) prediction on the UCI German Credit data.

End-to-end pipeline:
  1. Download the data from UCI if it is not already in data/raw/.
  2. Train three class-weighted models with a shared preprocessing pipeline.
  3. Select the model by 5-fold cross-validated ROC-AUC on the training set.
  4. Choose a decision threshold on out-of-fold training predictions using
     the dataset's published cost matrix (missing a bad credit costs 5x
     wrongly flagging a good one), then evaluate once on the held-out test set.
  5. Audit the selected model by sex (as encoded in the data) and age group.
  6. Save metrics to results/ and figures to figures/.

Sensitive attributes (personal status/sex, foreign-worker status, and age)
are excluded from the model features and retained only for the fairness
audit. Excluding them does not remove proxy discrimination; see MODEL_CARD.md.

Run from the repository root:
    python src/train.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_data import download_data  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = REPO_ROOT / "figures"
RESULTS_DIR = REPO_ROOT / "results"
RANDOM_STATE = 42


def save_figure(fig, name: str) -> None:
    """Save a figure as both PNG (preview) and SVG (embedded in README)."""
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=200)
    fig.savefig(FIGURES_DIR / f"{name}.svg")

# Column order in german.data (20 attributes + class), per german.doc / UCI.
COLUMNS = [
    "checking_account_status",   # A11-A14
    "duration_months",           # numeric
    "credit_history",            # A30-A34
    "purpose",                   # A40-A410
    "credit_amount",             # numeric (Deutsche Marks)
    "savings_account",           # A61-A65
    "employment_since",          # A71-A75
    "installment_rate_pct",      # numeric
    "personal_status_sex",       # A91-A95 (audit only, not a feature)
    "other_debtors",             # A101-A103
    "residence_since",           # numeric
    "property",                  # A121-A124
    "age_years",                 # numeric (audit only, not a feature)
    "other_installment_plans",   # A141-A143
    "housing",                   # A151-A153
    "existing_credits_at_bank",  # numeric
    "job",                       # A171-A174
    "dependents",                # numeric
    "telephone",                 # A191-A192
    "foreign_worker",            # A201-A202 (audit only, not a feature)
    "target_raw",                # 1 = good, 2 = bad
]
NUMERIC_FEATURES = [
    "duration_months",
    "credit_amount",
    "installment_rate_pct",
    "residence_since",
    "existing_credits_at_bank",
    "dependents",
]
CATEGORICAL_FEATURES = [
    "checking_account_status",
    "credit_history",
    "purpose",
    "savings_account",
    "employment_since",
    "other_debtors",
    "property",
    "other_installment_plans",
    "housing",
    "job",
    "telephone",
]
AUDIT_COLUMNS = ["personal_status_sex", "foreign_worker", "age_years"]

# UCI cost matrix: classifying a bad credit as good (false negative,
# if "bad" is the positive class) costs 5; flagging a good credit as
# bad (false positive) costs 1.
COST_FN = 5
COST_FP = 1


def load_data() -> pd.DataFrame:
    path = download_data()
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)
    assert len(df) == 1000, f"Expected 1000 rows, got {len(df)}"
    assert df.isna().sum().sum() == 0, "Unexpected missing values"
    # Positive class = bad credit risk (the event a lender wants to catch).
    df["bad_credit"] = (df["target_raw"] == 2).astype(int)
    return df


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ]
    )


def build_models() -> dict[str, Pipeline]:
    """Three models, each handling the 70/30 class imbalance by weighting."""
    return {
        "Logistic regression": Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
                    ),
                ),
            ]
        ),
        "Random forest": Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=200,
                        class_weight="balanced_subsample",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Hist. gradient boosting": Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        class_weight="balanced", random_state=RANDOM_STATE
                    ),
                ),
            ]
        ),
    }


def metrics_at_threshold(y_true, y_proba, threshold: float) -> dict:
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "brier": float(brier_score_loss(y_true, y_proba)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "total_cost": int(COST_FN * fn + COST_FP * fp),
        "cost_per_applicant": float((COST_FN * fn + COST_FP * fp) / len(y_true)),
    }


def cost_curve(y_true, y_proba, thresholds) -> pd.DataFrame:
    rows = []
    for t in thresholds:
        m = metrics_at_threshold(y_true, y_proba, t)
        rows.append(
            {
                "threshold": t,
                "cost_per_applicant": m["cost_per_applicant"],
                "recall": m["recall"],
                "precision": m["precision"],
                "flag_rate": (m["tp"] + m["fp"]) / len(y_true),
            }
        )
    return pd.DataFrame(rows)


def fairness_slice(df_test: pd.DataFrame, y_true, y_proba, threshold: float,
                   group_col: str) -> pd.DataFrame:
    """Per-group error rates for the selected model at a fixed threshold."""
    frame = df_test[[group_col]].copy()
    frame["y"] = np.asarray(y_true)
    frame["pred"] = (np.asarray(y_proba) >= threshold).astype(int)
    rows = []
    for group, sub in frame.groupby(group_col, observed=True):
        tp = int(((sub.y == 1) & (sub.pred == 1)).sum())
        fn = int(((sub.y == 1) & (sub.pred == 0)).sum())
        fp = int(((sub.y == 0) & (sub.pred == 1)).sum())
        tn = int(((sub.y == 0) & (sub.pred == 0)).sum())
        rows.append(
            {
                "group": str(group),
                "n": len(sub),
                "bad_credit_rate": sub.y.mean(),
                "flag_rate_pred_bad": sub.pred.mean(),
                "tpr_recall": tp / (tp + fn) if tp + fn else np.nan,
                "fpr": fp / (fp + tn) if fp + tn else np.nan,
                "precision": tp / (tp + fp) if tp + fp else np.nan,
                "accuracy": (tp + tn) / len(sub),
                "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    FIGURES_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    df = load_data()
    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X, y = df[features], df["bad_credit"]
    print(f"Rows: {len(df)}  Bad-credit rate: {y.mean():.3f} "
          f"({int(y.sum())} bad / {int((1 - y).sum())} good)")

    X_train, X_test, y_train, y_test, df_train, df_test = train_test_split(
        X, y, df, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Train: {len(X_train)}  Test: {len(X_test)} "
          f"(test bad-credit rate {y_test.mean():.3f})")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = build_models()
    comparison, test_probas, cv_scores = [], {}, {}
    for name, model in models.items():
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
        cv_scores[name] = scores
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        test_probas[name] = proba
        m = metrics_at_threshold(y_test, proba, 0.5)
        comparison.append(
            {
                "model": name,
                "cv_roc_auc_mean": scores.mean(),
                "cv_roc_auc_std": scores.std(),
                "test_accuracy_at_0.5": m["accuracy"],
                "test_precision_at_0.5": m["precision"],
                "test_recall_at_0.5": m["recall"],
                "test_f1_at_0.5": m["f1"],
                "test_roc_auc": m["roc_auc"],
                "test_brier": m["brier"],
                "test_cost_per_applicant_at_0.5": m["cost_per_applicant"],
            }
        )
        print(f"{name}: CV ROC-AUC {scores.mean():.3f} +/- {scores.std():.3f} | "
              f"test ROC-AUC {m['roc_auc']:.3f} | acc {m['accuracy']:.3f} "
              f"P {m['precision']:.3f} R {m['recall']:.3f} F1 {m['f1']:.3f}")

    comparison_df = pd.DataFrame(comparison)
    comparison_df.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    # Model selection on training CV only -- the test set is not used to choose.
    best_name = max(cv_scores, key=lambda k: cv_scores[k].mean())
    best_model = models[best_name]
    print(f"\nSelected by CV ROC-AUC: {best_name}")

    # --- Cost-sensitive threshold, chosen on out-of-fold training predictions
    oof_proba = cross_val_predict(
        build_models()[best_name], X_train, y_train, cv=cv, method="predict_proba"
    )[:, 1]
    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    curve = cost_curve(y_train, oof_proba, thresholds)
    curve.to_csv(RESULTS_DIR / "threshold_cost_curve_oof.csv", index=False)
    best_threshold = float(curve.loc[curve["cost_per_applicant"].idxmin(), "threshold"])
    print(f"Cost-optimal threshold (OOF train, FN:FP = {COST_FN}:{COST_FP}): "
          f"{best_threshold:.2f}")

    test_proba = test_probas[best_name]
    at_half = metrics_at_threshold(y_test, test_proba, 0.5)
    at_best = metrics_at_threshold(y_test, test_proba, best_threshold)
    for label, m in [("threshold 0.50", at_half),
                     (f"threshold {best_threshold:.2f} (cost-optimal)", at_best)]:
        print(f"Test @ {label}: acc {m['accuracy']:.3f} P {m['precision']:.3f} "
              f"R {m['recall']:.3f} F1 {m['f1']:.3f} AUC {m['roc_auc']:.3f} "
              f"cost/applicant {m['cost_per_applicant']:.3f} "
              f"(TP {m['tp']} FP {m['fp']} FN {m['fn']} TN {m['tn']})")

    # Majority-class baseline for context (predict everyone "good").
    baseline_acc = float((y_test == 0).mean())
    baseline_cost = float(COST_FN * y_test.sum() / len(y_test))
    print(f"Baseline (approve everyone): acc {baseline_acc:.3f}, "
          f"cost/applicant {baseline_cost:.3f}, recall 0.000")

    # --- Fairness audit slices (attributes were not model features)
    # Sex as encoded: A91/A93/A94 = male categories, A92/A95 = female.
    # The field conflates sex with marital status; A95 does not occur in data.
    df_test = df_test.copy()
    df_test["sex_encoded"] = np.where(
        df_test["personal_status_sex"].isin(["A92", "A95"]), "female", "male"
    )
    df_test["age_group"] = pd.cut(
        df_test["age_years"], bins=[0, 24, 34, 49, np.inf],
        labels=["<=24", "25-34", "35-49", "50+"],
    )
    fairness = {}
    for col, fname in [("sex_encoded", "fairness_by_sex.csv"),
                       ("age_group", "fairness_by_age_group.csv")]:
        table = fairness_slice(df_test, y_test, test_proba, best_threshold, col)
        table.to_csv(RESULTS_DIR / fname, index=False)
        fairness[col] = table
        print(f"\nFairness slice by {col} @ threshold {best_threshold:.2f}:")
        print(table.round(3).to_string(index=False))

    # --- Figures
    # 1. ROC curves (test set, all models)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for name, proba in test_probas.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y_test, proba):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Chance")
    ax.set_xlabel("False positive rate (good credits flagged)")
    ax.set_ylabel("True positive rate (bad credits caught)")
    ax.set_title("ROC curves on held-out test set (n=200)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    save_figure(fig, "roc_curves")
    plt.close(fig)

    # 2. Cost vs threshold (out-of-fold training predictions)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(curve["threshold"], curve["cost_per_applicant"], color="#1f4e79")
    ax.axvline(best_threshold, color="#c0392b", linestyle="--",
               label=f"Cost-optimal = {best_threshold:.2f}")
    ax.axvline(0.5, color="grey", linestyle=":", label="Default = 0.50")
    ax.set_xlabel("Decision threshold P(bad credit)")
    ax.set_ylabel(f"Expected cost per applicant (FN={COST_FN}, FP={COST_FP})")
    ax.set_title(f"{best_name}: cost vs threshold (out-of-fold train, n=800)")
    ax.legend()
    fig.tight_layout()
    save_figure(fig, "cost_threshold")
    plt.close(fig)

    # 3. Fairness slices
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, (col, title) in zip(
        axes, [("sex_encoded", "By sex (as encoded)"), ("age_group", "By age group")]
    ):
        table = fairness[col].set_index("group")
        plot_df = table[["flag_rate_pred_bad", "tpr_recall", "fpr"]].rename(
            columns={"flag_rate_pred_bad": "Flag rate",
                     "tpr_recall": "TPR (recall)", "fpr": "FPR"}
        )
        plot_df.plot(kind="bar", ax=ax, ylim=(0, 1.05))
        ax.set_title(title)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=0)
        for i, n in enumerate(table["n"]):
            ax.text(i, 1.01, f"n={int(n)}", ha="center", fontsize=9)
    axes[0].set_ylabel("Rate")
    fig.suptitle(
        f"{best_name} @ threshold {best_threshold:.2f} — test-set slices "
        "(small groups: interpret with care)"
    )
    fig.tight_layout()
    save_figure(fig, "fairness_slices")
    plt.close(fig)

    # 4. Permutation importance (model-agnostic, test set, ROC-AUC drop)
    perm = permutation_importance(
        best_model, X_test, y_test, n_repeats=5,
        random_state=RANDOM_STATE, scoring="roc_auc",
    )
    importance = (
        pd.Series(perm.importances_mean, index=features)
        .sort_values(ascending=False)
        .head(12)
    )
    importance.to_csv(RESULTS_DIR / "permutation_importance.csv",
                      header=["mean_roc_auc_drop"])
    fig, ax = plt.subplots(figsize=(8, 5.5))
    importance.iloc[::-1].plot(kind="barh", ax=ax, color="#1f4e79")
    ax.set_xlabel("Mean ROC-AUC drop when feature is shuffled (test set)")
    ax.set_title(f"Permutation importance — {best_name}")
    fig.tight_layout()
    save_figure(fig, "feature_importance")
    plt.close(fig)

    # 5. EDA: outcome balance and credit amount by outcome
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    counts = df["bad_credit"].value_counts().sort_index()
    axes[0].bar(["Good (1)", "Bad (2)"], counts.values, color=["#2e7d6b", "#c0392b"])
    axes[0].set_ylabel("Applicants")
    axes[0].set_title(f"Class balance (bad = {y.mean():.1%})")
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 15, str(v), ha="center")
    axes[1].boxplot(
        [df.loc[df.bad_credit == 0, "credit_amount"],
         df.loc[df.bad_credit == 1, "credit_amount"]],
        tick_labels=["Good", "Bad"], patch_artist=True,
    )
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Credit amount (DM)")
    axes[1].set_title("Credit amount by outcome")
    fig.tight_layout()
    save_figure(fig, "eda_overview")
    plt.close(fig)

    # --- Machine-readable summary (README numbers come from this run)
    summary = {
        "dataset": "UCI Statlog (German Credit Data), german.data",
        "n_rows": int(len(df)),
        "bad_credit_rate": float(y.mean()),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "excluded_from_features": AUDIT_COLUMNS,
        "model_comparison": comparison,
        "selected_model": best_name,
        "selected_cv_roc_auc_mean": float(cv_scores[best_name].mean()),
        "selected_cv_roc_auc_std": float(cv_scores[best_name].std()),
        "cost_matrix": {"false_negative": COST_FN, "false_positive": COST_FP},
        "cost_optimal_threshold_from_oof_train": best_threshold,
        "test_metrics_at_0.5": at_half,
        "test_metrics_at_cost_optimal_threshold": at_best,
        "baseline_approve_everyone": {
            "accuracy": baseline_acc,
            "cost_per_applicant": baseline_cost,
            "recall": 0.0,
        },
        "fairness_by_sex": fairness["sex_encoded"].round(4).to_dict("records"),
        "fairness_by_age_group": fairness["age_group"].round(4).to_dict("records"),
        "top_permutation_importance": importance.round(4).to_dict(),
    }
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {RESULTS_DIR / 'metrics.json'} and figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
