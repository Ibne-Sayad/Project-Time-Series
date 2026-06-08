from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


INPUT_CSV = Path("results/02_ml_tables/d2_both_features.csv")
OUTPUT_IMG = Path("results/06_visualizations/feature_distribution_comparison_allcols.png")
OUTPUT_IMG.parent.mkdir(parents=True, exist_ok=True)
LABEL_COL = "label"


def clean_labels(series):
    s = series.astype(str).str.strip().str.lower()
    mapping = {
        "control": "Healthy Control",
        "healthy": "Healthy Control",
        "healthy control": "Healthy Control",
        "patient": "PD Patient",
        "pd": "PD Patient",
        "parkinson": "PD Patient",
        "pd patient": "PD Patient",
    }
    return s.map(lambda x: mapping.get(x, x.title()))


def cols_with_prefix(df, prefix):
    return [c for c in df.columns if c.lower().startswith(prefix.lower() + "_")]


def flatten_group_values(df, label_col, class_name, feature_cols):
    subset = df.loc[df[label_col] == class_name, feature_cols].copy()
    subset = subset.apply(pd.to_numeric, errors="coerce")
    subset = subset.replace([np.inf, -np.inf], np.nan)
    values = subset.to_numpy().ravel()
    values = values[~np.isnan(values)]
    return values


def print_column_debug(df, cols, group_name):
    print(f"\n--- Debug for {group_name} columns ---")
    for col in cols:
        s = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        total = len(s)
        valid = s.notna().sum()
        print(f"{col}: total={total}, valid={valid}, min={s.min()}, max={s.max()}")


if not INPUT_CSV.exists():
    raise FileNotFoundError(f"Input file not found: {INPUT_CSV}")

df = pd.read_csv(INPUT_CSV)

if LABEL_COL not in df.columns:
    raise ValueError(f"'{LABEL_COL}' column not found in {INPUT_CSV}")

df[LABEL_COL] = clean_labels(df[LABEL_COL])

mean_cols = cols_with_prefix(df, "mean")
std_cols = cols_with_prefix(df, "standard_deviation")
skew_cols = cols_with_prefix(df, "skewness")
kurt_cols = cols_with_prefix(df, "kurtosis")

print("Detected columns:")
print("Mean:", len(mean_cols), mean_cols)
print("Std :", len(std_cols), std_cols)
print("Skew:", len(skew_cols), skew_cols)
print("Kurt:", len(kurt_cols), kurt_cols)

print_column_debug(df, kurt_cols, "Kurtosis")

groups = {
    "Mean Distribution": (mean_cols, "Mean Values"),
    "Standard Deviation Distribution": (std_cols, "Std Deviation"),
    "Skewness Distribution": (skew_cols, "Skewness"),
    "Kurtosis Distribution": (kurt_cols, "Kurtosis"),
}

label_order = ["Healthy Control", "PD Patient"]
available_labels = df[LABEL_COL].dropna().unique().tolist()
label_order = [lab for lab in label_order if lab in available_labels]

colors = {
    "Healthy Control": "#5DADE2",
    "PD Patient": "#EC7063",
}

fig, axes = plt.subplots(2, 2, figsize=(14, 8))
axes = axes.flatten()

for ax, (title, (feature_cols, ylabel)) in zip(axes, groups.items()):
    if len(feature_cols) == 0:
        ax.set_title(title, fontsize=12)
        ax.text(0.5, 0.5, "No matching columns found", ha="center", va="center", fontsize=12)
        ax.axis("off")
        continue

    data_to_plot = []
    labels_for_plot = []

    for lab in label_order:
        vals = flatten_group_values(df, LABEL_COL, lab, feature_cols)
        print(f"{title} | {lab}: {len(vals)} valid values")

        if len(vals) > 0:
            data_to_plot.append(vals)
            labels_for_plot.append(lab)

    if len(data_to_plot) == 0:
        ax.set_title(title, fontsize=12)
        ax.text(0.5, 0.5, "No valid data", ha="center", va="center", fontsize=12)
        ax.axis("off")
        continue

    bp = ax.boxplot(
        data_to_plot,
        patch_artist=True,
        tick_labels=labels_for_plot,
        widths=0.6,
        showfliers=True
    )

    for patch, label in zip(bp["boxes"], labels_for_plot):
        patch.set_facecolor(colors.get(label, "lightgray"))
        patch.set_alpha(0.65)
        patch.set_edgecolor(colors.get(label, "black"))
        patch.set_linewidth(1.4)

    for median in bp["medians"]:
        median.set_color("black")
        median.set_linewidth(1.5)

    for whisker in bp["whiskers"]:
        whisker.set_linewidth(1.2)

    for cap in bp["caps"]:
        cap.set_linewidth(1.2)

    for flier in bp["fliers"]:
        flier.set(marker="o", markersize=3, alpha=0.6)

    ax.set_title(title, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.tick_params(axis="x", labelsize=10)
    ax.tick_params(axis="y", labelsize=9)

fig.suptitle("Feature Distribution Comparison", fontsize=20, fontweight="bold", y=1.02)
plt.tight_layout()
OUTPUT_IMG.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUTPUT_IMG, dpi=300, bbox_inches="tight")
plt.close()

print(f"\nSaved combined plot to: {OUTPUT_IMG}")
