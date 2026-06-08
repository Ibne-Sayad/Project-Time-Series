# === d2_02_classification_models_5clf.py ===
"""
Deliverable 2 - Step 2: Train 5 baseline classifiers and save confusion matrices

Classifiers:
    1. Random Forest
    2. Logistic Regression
    3. SVM (linear kernel)
    4. SVM (RBF kernel)
    5. XGBoost

Data:
    - results/02_ml_tables/d2_left_features.csv
    - results/02_ml_tables/d2_right_features.csv
    - results/02_ml_tables/d2_both_features.csv

For each side (left/right/both):
    1) Load data
    2) Split into train/test (stratified)
    3) Impute NaNs + Standardize features
    4) GridSearchCV with StratifiedKFold(5)
    5) Evaluate best model on held-out test set
    6) Save best models, metrics CSV, predictions CSV, and confusion matrices
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# =========================
# Config
# =========================
RESULTS_ROOT = Path("results")
ML_TABLE_RESULTS = RESULTS_ROOT / "02_ml_tables"
RESULTS = RESULTS_ROOT / "03_holdout_classification"
RESULTS.mkdir(parents=True, exist_ok=True)

SIDES = {
    "left": ML_TABLE_RESULTS / "d2_left_features.csv",
    "right": ML_TABLE_RESULTS / "d2_right_features.csv",
    "both": ML_TABLE_RESULTS / "d2_both_features.csv",
}

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Adjust if your positive class is named differently
# The code auto-detects a positive label from common names if possible.
POSITIVE_CANDIDATES = ["patient", "parkinson", "pd", "disease", "1", 1]


# =========================
# Helpers
# =========================
def detect_positive_label(classes_):
    """
    Detect the positive class label from known common names.
    Falls back to the second sorted label if no match is found.
    """
    classes_lower = [str(c).strip().lower() for c in classes_]

    for cand in POSITIVE_CANDIDATES:
        cand_str = str(cand).strip().lower()
        if cand_str in classes_lower:
            idx = classes_lower.index(cand_str)
            return classes_[idx]

    # fallback: use second class if binary
    if len(classes_) == 2:
        return sorted(classes_)[1]

    raise ValueError(
        f"Expected binary labels, got classes={classes_}. "
        "Please set the positive class manually."
    )


def load_side(side: str):
    """
    Load one of d2_left/right/both CSVs and return:
        X, y_raw, feature_cols, df

    Assumes:
        - 'label' column is the target
        - 'age', 'weight_kg' are not used as classification features
    """
    path = SIDES[side]
    if not path.exists():
        raise FileNotFoundError(f"File not found for side='{side}': {path}")

    df = pd.read_csv(path)

    if "label" not in df.columns:
        raise ValueError(f"No 'label' column found in {path}")

    y_raw = df["label"].astype(str).str.strip().str.lower()

    drop_cols = {"subject_id", "label", "age", "weight_kg", "foot"}
    feature_cols = [c for c in df.columns if c not in drop_cols]

    if len(feature_cols) == 0:
        raise ValueError(f"No usable feature columns found in {path}")

    X = df[feature_cols].copy()
    X = X.apply(pd.to_numeric, errors="coerce")

    return X, y_raw, feature_cols, df


def make_pipeline(clf):
    """
    Shared preprocessing + classifier pipeline.
    """
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", clf),
    ])


def build_models():
    """
    Define pipelines and parameter grids for 5 classifiers.
    Returns a dict: {model_name: (pipeline, param_grid)}
    """
    models = {}

    # 1) Random Forest
    rf_pipe = make_pipeline(
        RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    )
    rf_param_grid = {
        "clf__n_estimators": [100, 200],
        "clf__max_depth": [None, 5, 10],
        "clf__min_samples_split": [2, 5],
    }
    models["rf"] = (rf_pipe, rf_param_grid)

    # 2) Logistic Regression
    logreg_pipe = make_pipeline(
        LogisticRegression(
            random_state=RANDOM_STATE,
            max_iter=3000,
            solver="liblinear"
        )
    )
    logreg_param_grid = {
        "clf__C": [0.01, 0.1, 1, 10],
        "clf__penalty": ["l1", "l2"],
    }
    models["logreg"] = (logreg_pipe, logreg_param_grid)

    # 3) SVM (linear)
    svm_linear_pipe = make_pipeline(
        SVC(
            kernel="linear",
            probability=True,
            random_state=RANDOM_STATE
        )
    )
    svm_linear_param_grid = {
        "clf__C": [0.01, 0.1, 1, 10],
    }
    models["svm_linear"] = (svm_linear_pipe, svm_linear_param_grid)

    # 4) SVM (RBF)
    svm_rbf_pipe = make_pipeline(
        SVC(
            kernel="rbf",
            probability=True,
            random_state=RANDOM_STATE
        )
    )
    svm_rbf_param_grid = {
        "clf__C": [0.1, 1, 10],
        "clf__gamma": ["scale", 0.01, 0.001],
    }
    models["svm_rbf"] = (svm_rbf_pipe, svm_rbf_param_grid)

    # 5) XGBoost
    xgb_pipe = make_pipeline(
        XGBClassifier(
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            n_estimators=100,
            n_jobs=-1
        )
    )
    xgb_param_grid = {
        "clf__n_estimators": [100, 200],
        "clf__max_depth": [3, 5, 7],
        "clf__learning_rate": [0.01, 0.1],
        "clf__subsample": [0.8, 1.0],
        "clf__colsample_bytree": [0.8, 1.0],
    }
    models["xgboost"] = (xgb_pipe, xgb_param_grid)

    return models


def compute_binary_metrics(y_true_bin, y_pred_bin, y_prob_pos):
    """
    Compute accuracy, sensitivity, specificity, auc and confusion matrix.
    Positive class must be encoded as 1.
    """
    acc = accuracy_score(y_true_bin, y_pred_bin)
    sensitivity = recall_score(y_true_bin, y_pred_bin, pos_label=1)

    cm = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan

    try:
        auc = roc_auc_score(y_true_bin, y_prob_pos)
    except Exception:
        auc = np.nan

    return {
        "accuracy": acc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "auc": auc,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "confusion_matrix": cm,
    }


def save_confusion_matrix_plot(cm, labels, out_path, title):
    """
    Save confusion matrix plot as PNG.
    """
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def train_for_side(side: str):
    print(f"\n{'='*70}")
    print(f"Training classifiers for side: {side.upper()}")
    print(f"{'='*70}")

    X_df, y_raw, feature_cols, df = load_side(side)

    # Encode labels consistently
    label_encoder = LabelEncoder()
    y_enc = label_encoder.fit_transform(y_raw)
    classes_ = label_encoder.classes_

    if len(classes_) != 2:
        raise ValueError(
            f"Expected binary classification, got classes={list(classes_)} "
            f"for side={side}"
        )

    positive_label = detect_positive_label(classes_)
    positive_index = list(classes_).index(positive_label)

    # If positive_index != 1, remap so positive becomes 1
    # current mapping from LabelEncoder is class order based
    if positive_index != 1:
        y_bin = np.where(y_enc == positive_index, 1, 0)
    else:
        y_bin = y_enc.copy()

    negative_label = [c for c in classes_ if c != positive_label][0]
    display_labels = [str(negative_label), str(positive_label)]

    X_train, X_test, y_train, y_test = train_test_split(
        X_df,
        y_bin,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_bin,
    )

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    models = build_models()
    summary_rows = []

    side_pred_dir = RESULTS / f"d2_predictions_{side}"
    side_pred_dir.mkdir(exist_ok=True)

    side_cm_dir = RESULTS / f"d2_confusion_matrices_{side}"
    side_cm_dir.mkdir(exist_ok=True)

    for model_name, (pipe, param_grid) in models.items():
        print(f"\n--> Model: {model_name}")

        gs = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            cv=cv,
            scoring="accuracy",
            n_jobs=-1,
            verbose=1,
        )
        gs.fit(X_train, y_train)

        best_model = gs.best_estimator_
        print(f"    Best CV accuracy: {gs.best_score_:.4f}")
        print(f"    Best params: {gs.best_params_}")

        # Predictions
        y_pred = best_model.predict(X_test)

        # Probability / score for AUC
        if hasattr(best_model, "predict_proba"):
            y_prob_pos = best_model.predict_proba(X_test)[:, 1]
        elif hasattr(best_model, "decision_function"):
            scores = best_model.decision_function(X_test)
            # Convert scores to a monotonic [0,1] range for convenience
            scores_min = np.min(scores)
            scores_max = np.max(scores)
            if scores_max > scores_min:
                y_prob_pos = (scores - scores_min) / (scores_max - scores_min)
            else:
                y_prob_pos = np.zeros_like(scores, dtype=float)
        else:
            y_prob_pos = y_pred.astype(float)

        metrics = compute_binary_metrics(y_test, y_pred, y_prob_pos)

        print(f"    Test Accuracy    : {metrics['accuracy']:.4f}")
        print(f"    Test Sensitivity : {metrics['sensitivity']:.4f}")
        print(f"    Test Specificity : {metrics['specificity']:.4f}")
        print(f"    Test AUC         : {metrics['auc']:.4f}")

        # Save model
        model_path = RESULTS / f"d2_best_{side}_{model_name}.joblib"
        joblib.dump(best_model, model_path)

        # Save predictions
        pred_df = pd.DataFrame({
            "y_true": y_test,
            "y_pred": y_pred,
            "y_prob_pos": y_prob_pos,
        })
        pred_path = side_pred_dir / f"d2_preds_{side}_{model_name}.csv"
        pred_df.to_csv(pred_path, index=False)

        # Save confusion matrix image
        cm_path = side_cm_dir / f"d2_cm_{side}_{model_name}.png"
        save_confusion_matrix_plot(
            cm=metrics["confusion_matrix"],
            labels=display_labels,
            out_path=cm_path,
            title=f"Confusion Matrix - {side.upper()} - {model_name}"
        )

        # Save summary row
        summary_rows.append({
            "side": side,
            "model": model_name,
            "best_cv_accuracy": gs.best_score_,
            "test_accuracy": metrics["accuracy"],
            "test_sensitivity": metrics["sensitivity"],
            "test_specificity": metrics["specificity"],
            "test_auc": metrics["auc"],
            "tn": metrics["tn"],
            "fp": metrics["fp"],
            "fn": metrics["fn"],
            "tp": metrics["tp"],
            "best_params": str(gs.best_params_),
            "model_path": str(model_path),
            "predictions_path": str(pred_path),
            "confusion_matrix_path": str(cm_path),
            "positive_label": str(positive_label),
            "negative_label": str(negative_label),
        })

    # Save side summary
    summary_df = pd.DataFrame(summary_rows)
    side_summary_path = RESULTS / f"d2_cls_metrics_summary_{side}.csv"
    summary_df.to_csv(side_summary_path, index=False)
    print(f"\nSaved side summary to: {side_summary_path}")

    # Save best-model-only row for convenience
    best_idx = summary_df["test_accuracy"].idxmax()
    best_row = summary_df.loc[[best_idx]]
    best_row_path = RESULTS / f"d2_best_model_summary_{side}.csv"
    best_row.to_csv(best_row_path, index=False)
    print(f"Saved best-model summary to: {best_row_path}")

    return summary_df


def main():
    print("== Deliverable 2: Train 5 classifiers + save confusion matrices ==")

    all_summaries = []
    for side in ["left", "right", "both"]:
        side_summary = train_for_side(side)
        all_summaries.append(side_summary)

    full_summary = pd.concat(all_summaries, ignore_index=True)
    full_summary_path = RESULTS / "d2_cls_metrics_summary_all_sides.csv"
    full_summary.to_csv(full_summary_path, index=False)

    print("\n" + "="*70)
    print("Done.")
    print(f"Saved overall summary to: {full_summary_path}")
    print("Confusion matrices saved under:")
    print(f"  {RESULTS / 'd2_confusion_matrices_left'}")
    print(f"  {RESULTS / 'd2_confusion_matrices_right'}")
    print(f"  {RESULTS / 'd2_confusion_matrices_both'}")
    print("="*70)


if __name__ == "__main__":
    main()
