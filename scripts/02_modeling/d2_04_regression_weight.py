# === d2_04_regression_weight.py ===
"""
Deliverable 2 - Regression (Linear-SVR)

Task:
- Predict WEIGHT (kg) of subjects using Linear-SVR.
- Train separate regressors for LEFT and RIGHT foot features.
- Report MAE, MSE, Pearson's correlation coefficient.
- Create Predicted vs Target WEIGHT scatter plots.

Inputs:
    results/02_ml_tables/d2_left_features.csv
    results/02_ml_tables/d2_right_features.csv

Outputs:
    results/05_regression/d2_best_weight_svr_left.joblib
    results/05_regression/d2_best_weight_svr_right.joblib
    results/05_regression/d2_reg_weight_scatter_left.png
    results/05_regression/d2_reg_weight_scatter_right.png
    results/05_regression/d2_regression_weight_metrics.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.svm import LinearSVR
from sklearn.model_selection import train_test_split, KFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.impute import SimpleImputer
import joblib

RESULTS_ROOT = Path("results")
ML_TABLE_RESULTS = RESULTS_ROOT / "02_ml_tables"
RESULTS = RESULTS_ROOT / "05_regression"
RESULTS.mkdir(parents=True, exist_ok=True)

FEATURE_FILES = {
    "left": ML_TABLE_RESULTS / "d2_left_features.csv",
    "right": ML_TABLE_RESULTS / "d2_right_features.csv",
}

RANDOM_STATE = 42


def load_features_for_regression(side: str):
    """
    Load feature table for given side ('left' or 'right') and
    return (X, y, df, feature_cols).

    Target: weight_kg
    Features: all numeric columns except:
        subject_id, label, age, weight_kg, foot
    """
    path = FEATURE_FILES[side]
    if not path.exists():
        raise FileNotFoundError(f"[ERROR] Features file for side='{side}' not found: {path}")

    df = pd.read_csv(path)

    if "weight_kg" not in df.columns:
        raise ValueError(f"âŒ 'weight_kg' column not found in {path} â€” cannot run regression.")

    # Drop rows with missing weights
    df = df[~df["weight_kg"].isna()].reset_index(drop=True)

    if df.empty:
        raise ValueError(f"âŒ No valid rows with weight for side='{side}'.")

    y = df["weight_kg"].values.astype(float)

    drop_cols = {"subject_id", "label", "age", "weight_kg", "foot"}
    feature_cols = [c for c in df.columns if c not in drop_cols]

    X_df = df[feature_cols].copy()

    # Drop columns that are completely NaN (no information)
    all_nan_cols = X_df.columns[X_df.isna().all()].tolist()
    if all_nan_cols:
        print(f"âš ï¸ Side={side}: dropping all-NaN columns: {all_nan_cols}")
        X_df = X_df.drop(columns=all_nan_cols)
        feature_cols = [c for c in feature_cols if c not in all_nan_cols]

    # Convert to numpy (NaNs inside will be handled by the imputer in the pipeline)
    X = X_df.values.astype(float)

    return X, y, df, feature_cols


def build_svr_pipeline():
    """Create Linear-SVR pipeline and hyperparameter grid, with imputation."""
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),   # handle NaNs
        ("scaler", StandardScaler()),
        ("svr", LinearSVR(random_state=RANDOM_STATE, max_iter=10000)),
    ])

    param_grid = {
        "svr__C": [0.01, 0.1, 1.0, 10.0],
        "svr__epsilon": [0.0, 0.1, 0.5],
    }

    return pipe, param_grid


def train_and_eval(side: str):
    """Train SVR for left or right foot and generate evaluation."""
    print(f"\n=== Regression (WEIGHT) for side: {side.upper()} ===")

    X, y, df, feature_cols = load_features_for_regression(side)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=RANDOM_STATE,
    )

    pipe, param_grid = build_svr_pipeline()

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    gs = GridSearchCV(
        pipe,
        param_grid,
        cv=cv,
        scoring="neg_mean_squared_error",
        verbose=1,
        n_jobs=-1,
    )

    gs.fit(X_train, y_train)

    print(f"   Best params: {gs.best_params_}")
    print(f"   Best CV MSE: {-gs.best_score_:.4f}")

    best_model = gs.best_estimator_

    # Test set predictions
    y_pred = best_model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r = np.corrcoef(y_test, y_pred)[0, 1] if len(y_test) > 1 else np.nan

    print(f"   Test MAE: {mae:.3f}")
    print(f"   Test MSE: {mse:.3f}")
    print(f"   Pearson r: {r:.3f}")

    # Save model
    model_path = RESULTS / f"d2_best_weight_svr_{side}.joblib"
    joblib.dump(best_model, model_path)
    print(f"   ðŸ’¾ Saved model to: {model_path}")

    # Scatter plot Predicted vs Target
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, y_pred, alpha=0.7, edgecolor="k")
    mn = min(y_test.min(), y_pred.min())
    mx = max(y_test.max(), y_pred.max())
    plt.plot([mn, mx], [mn, mx], "r--")
    plt.xlabel("Target Weight (kg)")
    plt.ylabel("Predicted Weight (kg)")
    plt.title(f"Predicted vs Target Weight â€” {side.capitalize()} Foot")
    plt.grid(alpha=0.3)
    plot_path = RESULTS / f"d2_reg_weight_scatter_{side}.png"
    plt.tight_layout()
    plt.savefig(plot_path, dpi=200)
    plt.close()
    print(f"   ðŸ“Š Saved scatter plot: {plot_path}")

    return {
        "side": side,
        "n_samples": len(df),
        "n_features_used": len(feature_cols),
        "best_params": gs.best_params_,
        "test_mae": mae,
        "test_mse": mse,
        "test_pearson_r": r,
    }


def main():
    print("== D2 Step 4: Weight Regression (Linear-SVR) ==")

    metrics = []

    for side in ["left", "right"]:
        m = train_and_eval(side)
        metrics.append(m)

    df_metrics = pd.DataFrame(metrics)
    out = RESULTS / "d2_regression_weight_metrics.csv"
    df_metrics.to_csv(out, index=False)
    print(f"\nâœ… Saved regression metrics: {out}")
    print("âœ… Step 4 complete!")


if __name__ == "__main__":
    main()

