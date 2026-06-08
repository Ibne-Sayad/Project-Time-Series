# === step2.1_feature_visualizations.py ===
# Purpose:
#   Generate demographic-style and feature-distribution visualizations
#   using outputs from step2_features_pca_tsne.py:
#     1) results/01_features/features_windows.csv
#     2) results/01_features/features_subject_agg.csv
#
# Outputs (saved to results/06_visualizations/):
#   - feat_box_<feature>.png                # Boxplots comparing patients vs controls
#   - feat_violin_<feature>.png             # Violin plots for same
#   - feature_corr_heatmap.png              # Correlation heatmap across features
#   - feature_pairplot.png                  # Pairwise scatter matrix (colored by label)
#   - feature_importances.png               # Random Forest top features (optional)
#   - window_feature_density_<feature>.png  # Per-window distributions
#
# Run:
#   python step3_feature_visualizations.py
#
# Requirements:
#   pip install pandas matplotlib seaborn scikit-learn

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier

RESULTS_ROOT = Path("results")
FEATURE_RESULTS = RESULTS_ROOT / "01_features"
RESULTS = RESULTS_ROOT / "06_visualizations"
RESULTS.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# Load CSVs
# ------------------------------------------------------------
win_path = FEATURE_RESULTS / "features_windows.csv"
subj_path = FEATURE_RESULTS / "features_subject_agg.csv"

if not win_path.exists() or not subj_path.exists():
    raise FileNotFoundError("❌ Missing CSVs — please run step2_features_pca_tsne.py first!")

print("✅ Loading feature CSVs...")
win_df = pd.read_csv(win_path)
subj_df = pd.read_csv(subj_path)

print(f"Window-level rows: {len(win_df):,}, Subject-level rows: {len(subj_df):,}")

# ------------------------------------------------------------
# 1️⃣ Subject-level boxplots & violin plots by group
# ------------------------------------------------------------
num_cols = [c for c in subj_df.columns if c not in {"subject_id","label"}]
sns.set(style="whitegrid")

for feature in num_cols:
    plt.figure(figsize=(6,4))
    sns.boxplot(data=subj_df, x="label", y=feature, palette="Set2")
    plt.title(f"{feature} by Group")
    plt.tight_layout()
    plt.savefig(RESULTS / f"feat_box_{feature}.png", dpi=200)
    plt.close()

    plt.figure(figsize=(6,4))
    sns.violinplot(data=subj_df, x="label", y=feature, palette="Set3", inner="box")
    plt.title(f"{feature} by Group (Violin)")
    plt.tight_layout()
    plt.savefig(RESULTS / f"feat_violin_{feature}.png", dpi=200)
    plt.close()

print("✅ Saved boxplots and violin plots for each feature.")

# ------------------------------------------------------------
# 2️⃣ Correlation heatmap (subject-level)
# ------------------------------------------------------------
corr = subj_df[num_cols].corr()
plt.figure(figsize=(8,6))
sns.heatmap(corr, cmap="coolwarm", center=0, square=True)
plt.title("Correlation Heatmap of Aggregated Gait Features")
plt.tight_layout()
plt.savefig(RESULTS / "feature_corr_heatmap.png", dpi=250)
plt.close()
print("✅ Saved feature correlation heatmap.")

# ------------------------------------------------------------
# 3️⃣ Pairwise scatter (pairplot)
# ------------------------------------------------------------
few_cols = num_cols[:5] if len(num_cols) > 5 else num_cols
sns.pairplot(subj_df, vars=few_cols, hue="label", corner=True, plot_kws={"alpha":0.7, "s":40})
plt.suptitle("Pairwise Feature Relationships by Label", y=1.02)
plt.savefig(RESULTS / "feature_pairplot.png", dpi=250)
plt.close()
print("✅ Saved pairwise feature scatterplot (pairplot).")

# ------------------------------------------------------------
# 4️⃣ Feature importance (optional classifier)
# ------------------------------------------------------------
try:
    X = subj_df[num_cols].copy()
    y = subj_df["label"].map({"control":0,"patient":1})
    clf = RandomForestClassifier(n_estimators=300, random_state=42)
    clf.fit(X, y)
    importances = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=True)
    plt.figure(figsize=(7,6))
    importances.tail(15).plot(kind="barh", color="teal")
    plt.title("Top 15 Most Discriminative Gait Features (RandomForest)")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(RESULTS / "feature_importances.png", dpi=250)
    plt.close()
    print("✅ Saved RandomForest feature importances.")
except Exception as e:
    print(f"⚠️ Skipping feature importance: {e}")

# ------------------------------------------------------------
# 5️⃣ Window-level feature density comparisons (optional, heavier)
# ------------------------------------------------------------
win_cols = [c for c in ["mean","standard_deviation","skewness","kurtosis"] if c in win_df.columns]
for feature in win_cols:
    plt.figure(figsize=(7,5))
    for lab in ["control","patient"]:
        data = win_df.loc[win_df["label"]==lab, feature]
        if len(data):
            sns.kdeplot(data, label=lab, fill=True, alpha=0.3)
    plt.title(f"{feature} Distribution (Per-Window)")
    plt.xlabel(feature); plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / f"window_feature_density_{feature}.png", dpi=250)
    plt.close()

print("✅ Saved per-window feature density plots.")

print("\nAll visualizations saved under 'results/06_visualizations/' folder.")
