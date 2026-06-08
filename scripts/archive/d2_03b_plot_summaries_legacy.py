import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load summary
df = pd.read_csv("results/d2_metrics_summary.csv")

# Metrics you want to plot
metrics = ["accuracy", "sensitivity", "specificity", "auc"]

# Plot
plt.figure(figsize=(12, 6))

x = np.arange(len(df["side"]))  # left, right, both
width = 0.2

for i, metric in enumerate(metrics):
    values = df[metric].values
    bars = plt.bar(x + i * width, values, width, label=metric.capitalize())

    # 🔥 Add value labels on top of each bar
    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.01,
            f"{height:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold"
        )

plt.xticks(x + width * 1.5, df["side"].str.capitalize())
plt.ylim(0, 1.10)
plt.ylabel("Score")
plt.title("Model Performance per Side (D2 Metrics Summary)")
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.4)

# Save
plt.tight_layout()
plt.savefig("results/d2_metrics_summary_plot.png", dpi=300)
plt.show()
