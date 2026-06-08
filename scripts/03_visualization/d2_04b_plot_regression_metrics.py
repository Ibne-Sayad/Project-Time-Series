import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load regression summary
df = pd.read_csv("results/05_regression/d2_regression_weight_metrics.csv")

# Metrics to visualize
metrics = ["test_mae", "test_mse", "test_pearson_r"]
titles = {
    "test_mae": "MAE (kg)",
    "test_mse": "MSE (kg²)",
    "test_pearson_r": "Pearson r"
}

plt.figure(figsize=(12, 5))

x = np.arange(len(df["side"]))  # left, right
width = 0.25

for i, metric in enumerate(metrics):
    plt.subplot(1, 3, i+1)

    values = df[metric].values
    bars = plt.bar(x, values, width, color="#4C72B0")

    # Add numeric labels
    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height + (height * 0.05 if height != 0 else 0.02),
            f"{height:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    plt.xticks(x, df["side"].str.capitalize())
    plt.title(titles[metric])
    plt.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig("results/05_regression/d2_reg_weight_metrics_plot.png", dpi=300)
plt.show()

print("Saved figure to: results/05_regression/d2_reg_weight_metrics_plot.png")
