# === d2_03_evaluate_and_plots.py ===
"""
Deliverable 2 - Step 3:
Evaluate best models (left, right, both) and generate metrics + confusion matrices.

Metrics:
    - Accuracy
    - Sensitivity (Recall for 'patient')
    - Specificity (Recall for 'control')
    - AUC

Also saves:
    - confusion matrices as PNGs
    - metrics summary CSV
"""

from pathlib import Path
import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import (
    accuracy_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt

RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)

SIDES = {
    "left":  RESULTS / "d2_left_features.csv",
    "right": RESULTS / "d2_right_features.csv",
    "both":  RESULTS / "d2_both_features.csv",
}

MODEL_PATHS = {
    "left":  ["d2_best_left_rf.joblib",
              "d2_best_left_svm_linear.joblib",
              "d2_best_left_svm_rbf.joblib"],

    "right": ["d2_best_right_rf.joblib",
              "d2_best_right_svm_linear.joblib",
              "d2_best_right_svm_rbf.joblib"],

    "both":  ["d2_best_both_rf.joblib",
              "d2_best_both_svm_linear.joblib",
              "d2_best_both_svm_rbf.joblib"],
}


def load_features(path):
    df = pd.read_csv(path)
    y = df["label"].astype(str).str.lower().values

    drop_cols = {"subject_id", "label", "age", "weight_kg", "foot"}
    feature_cols = [c for c in df.columns if c not in drop_cols]

    X = df[feature_cols].values
    return X, y, df


def evaluate_model(model, X, y):
    y_pred = model.predict(X)

    # Some models can output predict_proba; others only decision_function
    try:
        y_prob = model.predict_proba(X)[:, 1]
    except:
        # fallback
        try:
            y_prob = model.decision_function(X)
        except:
            y_prob = y_pred  # worst-case fallback

    # Convert labels to binary
    y_bin = np.array([1 if v == "patient" else 0 for v in y])
    y_pred_bin = np.array([1 if v == "patient" else 0 for v in y_pred])

    acc = accuracy_score(y_bin, y_pred_bin)
    sens = recall_score(y_bin, y_pred_bin, pos_label=1)   # patient
    spec = recall_score(y_bin, y_pred_bin, pos_label=0)   # control
    auc = roc_auc_score(y_bin, y_prob)

    return acc, sens, spec, auc, y_bin, y_pred_bin


def plot_conf_matrix(y_true, y_pred, side):
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["control", "patient"]
    )

    plt.figure(figsize=(4,4))
    disp.plot(cmap="Blues", values_format="d")
    plt.title(f"Confusion Matrix — {side.capitalize()}")
    plt.tight_layout()

    out = RESULTS / f"d2_cm_{side}.png"
    plt.savefig(out, dpi=200)
    plt.close()
    print(f"   📊 Saved confusion matrix: {out}")


def pick_best_model(side):
    """Choose best model from Step 2 summary file"""
    sum_path = RESULTS / f"d2_cls_cv_summary_{side}.csv"
    df = pd.read_csv(sum_path)

    # pick model with highest test accuracy
    best = df.sort_values("test_accuracy", ascending=False).iloc[0]
    model_name = best["model"]

    return model_name


def main():
    print("== D2 Step 3: Evaluating Best Models ==")

    summary_rows = []

    for side in ["left", "right", "both"]:
        print(f"\n=== Evaluating side: {side.upper()} ===")

        # 1. Load features
        X, y, df = load_features(SIDES[side])

        # 2. Determine best model
        best_model_name = pick_best_model(side)
        print(f"   ▶ Best model: {best_model_name}")

        # 3. Load model
        model_file = RESULTS / f"d2_best_{side}_{best_model_name}.joblib"
        model = joblib.load(model_file)

        # 4. Evaluate
        acc, sens, spec, auc, y_true, y_pred = evaluate_model(model, X, y)

        print(f"   Accuracy:    {acc:.4f}")
        print(f"   Sensitivity: {sens:.4f}")
        print(f"   Specificity: {spec:.4f}")
        print(f"   AUC:         {auc:.4f}")

        # 5. Save confusion matrix
        plot_conf_matrix(y_true, y_pred, side)

        # 6. Add to summary
        summary_rows.append({
            "side": side,
            "model": best_model_name,
            "accuracy": acc,
            "sensitivity": sens,
            "specificity": spec,
            "auc": auc
        })

    # Save metrics summary
    summary_df = pd.DataFrame(summary_rows)
    out_csv = RESULTS / "d2_metrics_summary.csv"
    summary_df.to_csv(out_csv, index=False)
    print(f"\n✅ Saved: {out_csv}")
    print("✅ Step 3 complete. All plots and metrics available in 'results/'.")


if __name__ == "__main__":
    main()
