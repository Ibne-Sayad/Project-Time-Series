# === step4_3d_pca_tsne_1s_500ms_full.py ===
# Generate 3D PCA & t-SNE plots for all window-level samples (no subsampling)
# Weight used as Z-axis, colors = control (blue), patient (red), unknown (gray)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from pathlib import Path
from mpl_toolkits.mplot3d import Axes3D  # noqa

RESULTS = Path("results_longwin")
RESULTS.mkdir(exist_ok=True)

# ---------------- Load & Normalize ----------------
feat_path = RESULTS / "features_windows_1s_500ms.csv"
df = pd.read_csv(feat_path)
print(f"✅ Loaded {len(df):,} rows with columns: {list(df.columns)}")

# Fix and normalize labels
df["label"] = df["label"].astype(str).str.strip().str.lower()
df.loc[df["label"].isin(["nan","none","unknown",""]), "label"] = np.nan
df["label"] = df.apply(
    lambda r: "patient" if "pt" in str(r["subject_id"]).lower() else
              "control" if "co" in str(r["subject_id"]).lower() else
              r["label"], axis=1
)
print("Label counts after repair:\n", df["label"].value_counts())

# Attach weight (if available)
agg_path = RESULTS / "features_subject_agg_1s_500ms.csv"
weight_map = {}
if agg_path.exists():
    agg = pd.read_csv(agg_path)
    if "weight_kg" in agg.columns:
        weight_map = agg.set_index("subject_id")["weight_kg"].to_dict()
df["weight_kg"] = df["subject_id"].map(weight_map).fillna(df.get("weight_kg", np.nan))

# ---------------- Plot Function ----------------
def plot_3d(Z, w, y, title, fname):
    fig = plt.figure(figsize=(8,6))
    ax = fig.add_subplot(111, projection='3d')
    colors = {"control":"blue","patient":"red","unknown":"gray"}
    for lab in sorted(pd.Series(y).unique()):
        mask = (y == lab)
        if np.sum(mask) == 0: continue
        ax.scatter(Z[mask,0], Z[mask,1], w[mask],
                   color=colors.get(lab,"gray"), label=lab, s=20, alpha=0.75)
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.set_zlabel("Weight (kg)")
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / fname, dpi=250)
    plt.close()
    print(f"✅ Saved: {fname}")

def run_embedding(df_sub, name):
    X = df_sub.select_dtypes(include=[np.number]).drop(columns=["weight_kg"], errors="ignore")
    if X.empty:
        print(f"⚠️ No numeric features for {name}")
        return
    y = df_sub["label"].fillna("unknown").values
    w = df_sub["weight_kg"].fillna(0).values

    # z-score normalize
    Xz = StandardScaler().fit_transform(X)

    # --- PCA ---
    pca = PCA(n_components=2, random_state=42)
    Zp = pca.fit_transform(Xz)
    plot_3d(Zp, w, y, f"3D PCA — {name} (Z = Weight)", f"3D_PCA_{name}_1s_500ms_full.png")

    # --- t-SNE (full dataset, may take long) ---
    print(f"🚀 Running full t-SNE for {name} on {len(Xz):,} samples. This may take several minutes...")
    tsne = TSNE(n_components=2, perplexity=30, learning_rate='auto', init='pca', random_state=42)
    Zt = tsne.fit_transform(Xz)
    plot_3d(Zt, w, y, f"3D t-SNE — {name} (Z = Weight)", f"3D_tSNE_{name}_1s_500ms_full.png")

# ---------------- Run for all feet ----------------
print("== Generating full 3D PCA/t-SNE plots (1s/500ms) ==")
run_embedding(df, "Combined_Foot")

for foot in ["left","right"]:
    df_sub = df[df["foot"].str.lower() == foot]
    if not df_sub.empty:
        run_embedding(df_sub, foot.capitalize()+"_Foot")
    else:
        print(f"⚠️ No data found for {foot} foot")

print("\n🎉 All full 3D PCA/t-SNE plots saved in results_longwin/")
