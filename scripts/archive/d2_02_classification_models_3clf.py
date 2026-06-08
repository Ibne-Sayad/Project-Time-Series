# === d2_02_classification_models.py ===
"""
Deliverable 2 - Step 2: Train baseline classifiers

Classifiers:
    - Random Forest
    - SVM (linear kernel)
    - SVM (RBF kernel)

Data:
    - results/d2_left_features.csv
    - results/d2_right_features.csv
    - results/d2_both_features.csv

For each side (left/right/both):
    1) Load data
    2) Split into train/test (stratified)
    3) Impute NaNs + Standardize features
    4) GridSearchCV with StratifiedKFold(5)
    5) Save best models and a small CSV with CV scores
"""

from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.impute import SimpleImputer

import joblib

RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)

SIDES = {
    "left": RESULTS / "d2_left_features.csv",
    "right": RESULTS / "d2_right_features.csv",
    "both": RESULTS / "d2_both_features.csv",
}

RANDOM_STATE = 42


def load_side(side: str):
    """
    Load one of d2_left/right/both CSVs and return (X, y, df).

    Assumes:
        - 'label' column is the target (control/patient)
        - 'age', 'weight_kg' are not used as features here
    """
    path = SIDES[side]
    if not path.exists():
        raise FileNotFoundError(f"❌ File not found for side='{side}': {path}")

    df = pd.read_csv(path)

    if "label" not in df.columns:
        raise ValueError(f"❌ No 'label' column found in {path}")

    # target
    y = df["label"].astype(str).str.strip().str.lower().values

    # feature columns: everything except these
    drop_cols = {"subject_id", "label", "age", "weight_kg", "foot"}
    feature_cols = [c for c in df.columns if c not in drop_cols]

    X = df[feature_cols].values
    return X, y, df


def build_models():
    """
    Define pipelines and parameter grids for the 3 classifiers.
    Returns a dict: {model_name: (pipeline, param_grid)}
    """

    # Shared preprocessing: Imputer + StandardScaler
    def make_preproc_clf(clf):
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", clf),
        ])

    models = {}

    # 1) Random Forest
    rf_pipe = make_preproc_clf(
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
    )
    rf_param_grid = {
        "clf__n_estimators": [100, 200],
        "clf__max_depth": [None, 5, 10],
        "clf__min_samples_split": [2, 5],
    }
    models["rf"] = (rf_pipe, rf_param_grid)

    # 2) Linear SVM
    svm_lin_pipe = make_preproc_clf(
        SVC(kernel="linear", probability=True, random_state=RANDOM_STATE)
    )
    svm_lin_param_grid = {
        "clf__C": [0.01, 0.1, 1, 10],
    }
    models["svm_linear"] = (svm_lin_pipe, svm_lin_param_grid)

    # 3) RBF SVM
    svm_rbf_pipe = make_preproc_clf(
        SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE)
    )
    svm_rbf_param_grid = {
        "clf__C": [0.1, 1, 10],
        "clf__gamma": ["scale", 0.01, 0.001],
    }
    models["svm_rbf"] = (svm_rbf_pipe, svm_rbf_param_grid)

    return models


def train_for_side(side: str):
    """
    Train all classifiers for one side (left/right/both).
    Saves best models and prints simple test accuracy.
    """
    print(f"\n=== Training classifiers for side: {side.upper()} ===")
    X, y, df = load_side(side)

    # Train/test split (stratified by label)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    models = build_models()

    # For summary CSV
    summary_rows = []

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    for name, (pipe, param_grid) in models.items():
        print(f"\n--> Model: {name} (side={side})")
        gs = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            cv=cv,
            scoring="accuracy",
            n_jobs=-1,
            verbose=1,
        )
        gs.fit(X_train, y_train)

        print(f"    Best CV accuracy: {gs.best_score_:.4f}")
        print(f"    Best params: {gs.best_params_}")

        # Evaluate on held-out test set
        best_model = gs.best_estimator_
        y_pred = best_model.predict(X_test)
        test_acc = accuracy_score(y_test, y_pred)
        print(f"    Test accuracy (20% held-out): {test_acc:.4f}")

        # Save the best model
        model_path = RESULTS / f"d2_best_{side}_{name}.joblib"
        joblib.dump(best_model, model_path)
        print(f"    💾 Saved best model to: {model_path}")

        # Collect summary for this model+side
        summary_rows.append({
            "side": side,
            "model": name,
            "best_cv_accuracy": gs.best_score_,
            "test_accuracy": test_acc,
            "best_params": gs.best_params_,
        })

    # Save summary CSV for this side
    summary_df = pd.DataFrame(summary_rows)
    out_path = RESULTS / f"d2_cls_cv_summary_{side}.csv"
    summary_df.to_csv(out_path, index=False)
    print(f"\n✅ Saved CV summary for side={side} to: {out_path}")


def main():
    print("== D2 Step 2: Training baseline classifiers ==")
    for side in ["left", "right", "both"]:
        train_for_side(side)
    print("\n✅ All classifiers trained. Models and summaries are in 'results/'.")


if __name__ == "__main__":
    main()
