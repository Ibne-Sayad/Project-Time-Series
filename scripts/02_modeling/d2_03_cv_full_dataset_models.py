# === d2_03_cv_full_dataset_models_fs.py ===
"""
Full-dataset 5-fold CV evaluation for 5 classifiers
with confusion matrices over ALL samples and optional feature selection.

Models:
    - Random Forest
    - Logistic Regression
    - SVM (linear)
    - SVM (RBF)
    - XGBoost

Data:
    - results/02_ml_tables/d2_left_features.csv
    - results/02_ml_tables/d2_right_features.csv
    - results/02_ml_tables/d2_both_features.csv

Outputs:
    - results/04_full_cv/cv_full_metrics_summary_<side>.csv
    - results/04_full_cv/cv_full_metrics_summary_all_sides.csv
    - results/04_full_cv/cv_full_confusion_matrices_<side>/*.png
    - results/04_full_cv/cv_full_predictions_<side>/*.csv
    - results/04_full_cv/cv_full_best_<side>_<model>.joblib
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # important for Windows / no GUI backend
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_classif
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

# =========================================================
# Config
# =========================================================
RESULTS_ROOT = Path("results")
ML_TABLE_RESULTS = RESULTS_ROOT / "02_ml_tables"
RESULTS = RESULTS_ROOT / "04_full_cv"
RESULTS.mkdir(parents=True, exist_ok=True)

SIDES = {
    "left": ML_TABLE_RESULTS / "d2_left_features.csv",
    "right": ML_TABLE_RESULTS / "d2_right_features.csv",
    "both": ML_TABLE_RESULTS / "d2_both_features.csv",
}

RANDOM_STATE = 42
CV_FOLDS = 5

# safer on Windows
GRID_N_JOBS = -1
PREDICT_N_JOBS = 1
XGB_N_JOBS = 1

# =========================================================
# Helpers
# =========================================================
def load_side(side: str):
    path = SIDES[side]
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    df = pd.read_csv(path)

    if "label" not in df.columns:
        raise ValueError(f"'label' column missing in {path}")

    y_raw = df["label"].astype(str).str.strip().str.lower()

    drop_cols = {"subject_id", "label", "age", "weight_kg", "foot"}
    feature_cols = [c for c in df.columns if c not in drop_cols]

    if len(feature_cols) == 0:
        raise ValueError(f"No feature columns found in {path}")

    X = df[feature_cols].copy()
    X = X.apply(pd.to_numeric, errors="coerce")

    return X, y_raw, df, feature_cols


def encode_labels(y_raw):
    le = LabelEncoder()
    y_enc = le.fit_transform(y_raw)
    classes_ = list(le.classes_)

    if len(classes_) != 2:
        raise ValueError(f"Expected binary labels, got {classes_}")

    # Prefer 'patient' as positive if present
    if "patient" in classes_:
        pos_idx = classes_.index("patient")
    else:
        pos_idx = 1

    if pos_idx != 1:
        y_bin = np.where(y_enc == pos_idx, 1, 0)
        pos_label = classes_[pos_idx]
        neg_label = [c for c in classes_ if c != pos_label][0]
    else:
        y_bin = y_enc
        neg_label = classes_[0]
        pos_label = classes_[1]

    return y_bin, neg_label, pos_label


def make_pipeline(clf):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("selector", SelectKBest(score_func=f_classif, k="all")),
        ("clf", clf),
    ])


def valid_k_values(n_features: int):
    base = [10, 15, 20, 25, 30, 40, 50, "all"]
    vals = []
    for k in base:
        if k == "all":
            vals.append(k)
        elif isinstance(k, int) and k < n_features:
            vals.append(k)
    if "all" not in vals:
        vals.append("all")
    # remove duplicates preserving order
    out = []
    seen = set()
    for v in vals:
        if str(v) not in seen:
            out.append(v)
            seen.add(str(v))
    return out


def build_models(n_features: int):
    k_values = valid_k_values(n_features)
    models = {}

    # 1) Random Forest
    rf_pipe = make_pipeline(
        RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=1,
            class_weight="balanced"
        )
    )
    rf_grid = {
        "selector__k": k_values,
        "clf__n_estimators": [100, 200],
        "clf__max_depth": [None, 5, 10, 15],
        "clf__min_samples_split": [2, 5],
        "clf__min_samples_leaf": [1, 2, 4],
    }
    models["rf"] = (rf_pipe, rf_grid)

    # 2) Logistic Regression
    logreg_pipe = make_pipeline(
        LogisticRegression(
            random_state=RANDOM_STATE,
            max_iter=5000,
            solver="liblinear",
            class_weight="balanced"
        )
    )
    logreg_grid = {
        "selector__k": k_values,
        "clf__C": [0.001, 0.01, 0.1, 1, 10, 100],
        "clf__penalty": ["l1", "l2"],
    }
    models["logreg"] = (logreg_pipe, logreg_grid)

    # 3) SVM Linear
    svm_linear_pipe = make_pipeline(
        SVC(
            kernel="linear",
            probability=True,
            random_state=RANDOM_STATE,
            class_weight="balanced"
        )
    )
    svm_linear_grid = {
        "selector__k": k_values,
        "clf__C": [0.001, 0.01, 0.1, 1, 10, 100],
    }
    models["svm_linear"] = (svm_linear_pipe, svm_linear_grid)

    # 4) SVM RBF
    svm_rbf_pipe = make_pipeline(
        SVC(
            kernel="rbf",
            probability=True,
            random_state=RANDOM_STATE,
            class_weight="balanced"
        )
    )
    svm_rbf_grid = {
        "selector__k": k_values,
        "clf__C": [0.1, 1, 10, 100],
        "clf__gamma": ["scale", 1, 0.1, 0.01, 0.001],
    }
    models["svm_rbf"] = (svm_rbf_pipe, svm_rbf_grid)

    # 5) XGBoost
    xgb_pipe = make_pipeline(
        XGBClassifier(
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            n_jobs=XGB_N_JOBS
        )
    )
    xgb_grid = {
        "selector__k": k_values,
        "clf__n_estimators": [100, 200],
        "clf__max_depth": [3, 5, 7],
        "clf__learning_rate": [0.01, 0.05, 0.1],
        "clf__subsample": [0.8, 1.0],
        "clf__colsample_bytree": [0.8, 1.0],
        "clf__min_child_weight": [1, 3, 5],
    }
    models["xgboost"] = (xgb_pipe, xgb_grid)

    return models


def compute_metrics(y_true, y_pred, y_prob):
    acc = accuracy_score(y_true, y_pred)
    sensitivity = recall_score(y_true, y_pred, pos_label=1)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan

    try:
        auc = roc_auc_score(y_true, y_prob)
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
        "cm": cm,
    }


def save_cm(cm, labels, out_path, title):
    """
    Save confusion matrix with:
    rows = predicted
    columns = actual
    """
    cm_swapped = cm.T   # swap rows/columns

    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_swapped, display_labels=labels)
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(title)

    # Change axis labels to match supervisor's preference
    ax.set_xlabel("Actual label")
    ax.set_ylabel("Predicted label")

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def evaluate_side(side: str):
    print(f"\n{'='*70}")
    print(f"FULL-DATASET CV EVALUATION FOR: {side.upper()}")
    print(f"{'='*70}")

    X, y_raw, df, feature_cols = load_side(side)
    y, neg_label, pos_label = encode_labels(y_raw)

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    models = build_models(n_features=X.shape[1])

    summary_rows = []

    cm_dir = RESULTS / f"cv_full_confusion_matrices_{side}"
    cm_dir.mkdir(exist_ok=True)

    pred_dir = RESULTS / f"cv_full_predictions_{side}"
    pred_dir.mkdir(exist_ok=True)

    for model_name, (pipe, param_grid) in models.items():
        print(f"\n--> Tuning model: {model_name}")

        gs = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            cv=cv,
            scoring="accuracy",
            n_jobs=GRID_N_JOBS,
            verbose=1,
        )
        gs.fit(X, y)

        best_model = gs.best_estimator_

        print(f"    Best CV score: {gs.best_score_:.4f}")
        print(f"    Best params  : {gs.best_params_}")

        # Out-of-fold predictions over ALL samples
        y_pred = cross_val_predict(
            best_model, X, y, cv=cv, method="predict", n_jobs=PREDICT_N_JOBS
        )

        if hasattr(best_model, "predict_proba"):
            y_prob = cross_val_predict(
                best_model, X, y, cv=cv, method="predict_proba", n_jobs=PREDICT_N_JOBS
            )[:, 1]
        elif hasattr(best_model, "decision_function"):
            scores = cross_val_predict(
                best_model, X, y, cv=cv, method="decision_function", n_jobs=PREDICT_N_JOBS
            )
            smin, smax = np.min(scores), np.max(scores)
            if smax > smin:
                y_prob = (scores - smin) / (smax - smin)
            else:
                y_prob = np.zeros_like(scores, dtype=float)
        else:
            y_prob = y_pred.astype(float)

        metrics = compute_metrics(y, y_pred, y_prob)

        print(f"    Full-data CV Accuracy    : {metrics['accuracy']:.4f}")
        print(f"    Full-data CV Sensitivity : {metrics['sensitivity']:.4f}")
        print(f"    Full-data CV Specificity : {metrics['specificity']:.4f}")
        print(f"    Full-data CV AUC         : {metrics['auc']:.4f}")
        print(f"    CM total samples         : {metrics['cm'].sum()}")

        # Save final model fitted on full dataset
        best_model.fit(X, y)
        model_path = RESULTS / f"cv_full_best_{side}_{model_name}.joblib"
        joblib.dump(best_model, model_path)

        pred_df = pd.DataFrame({
            "y_true": y,
            "y_pred": y_pred,
            "y_prob": y_prob,
        })
        pred_path = pred_dir / f"cv_full_preds_{side}_{model_name}.csv"
        pred_df.to_csv(pred_path, index=False)

        cm_path = cm_dir / f"cv_full_cm_{side}_{model_name}.png"
        save_cm(
            metrics["cm"],
            [neg_label, pos_label],
            cm_path,
            f"CV Confusion Matrix (Predicted x Actual) - {side.upper()} - {model_name}"
        )

        summary_rows.append({
            "side": side,
            "model": model_name,
            "cv_best_accuracy": gs.best_score_,
            "full_cv_accuracy": metrics["accuracy"],
            "full_cv_sensitivity": metrics["sensitivity"],
            "full_cv_specificity": metrics["specificity"],
            "full_cv_auc": metrics["auc"],
            "tn": metrics["tn"],
            "fp": metrics["fp"],
            "fn": metrics["fn"],
            "tp": metrics["tp"],
            "cm_total": int(metrics["cm"].sum()),
            "best_params": str(gs.best_params_),
            "model_path": str(model_path),
            "prediction_path": str(pred_path),
            "cm_path": str(cm_path),
        })

    summary_df = pd.DataFrame(summary_rows)
    out_csv = RESULTS / f"cv_full_metrics_summary_{side}.csv"
    summary_df.to_csv(out_csv, index=False)
    print(f"\nSaved: {out_csv}")
    return summary_df


def main():
    all_summaries = []
    for side in ["left", "right", "both"]:
        all_summaries.append(evaluate_side(side))

    final_df = pd.concat(all_summaries, ignore_index=True)
    final_path = RESULTS / "cv_full_metrics_summary_all_sides.csv"
    final_df.to_csv(final_path, index=False)
    print(f"\nSaved combined summary: {final_path}")


if __name__ == "__main__":
    main()
