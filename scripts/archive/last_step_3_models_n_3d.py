# === step3_pca_tsne_3d.py ===
# Makes 3D PCA & t-SNE plots for Right, Left, and Combined features
# Uses: results/features_windows.csv  +  data/demographics.xls

import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

RESULTS = Path("results"); RESULTS.mkdir(exist_ok=True)

# ------------------ helpers ------------------
def find_demographics():
    candidates = [
        Path("data/demographics.xls"),
        Path("data/demographics.xlsx"),
        Path("data/metadata/demographics.xls"),
        Path("data/metadata/demographics.xlsx"),
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError("❌ demographics file not found (looked in data/ and data/metadata/).")

def load_demographics():
    demo_path = find_demographics()
    print(f"✅ Using demographics: {demo_path}")
    if demo_path.suffix == ".xlsx":
        df = pd.read_excel(demo_path, engine="openpyxl")
    else:
        df = pd.read_excel(demo_path)
    df.columns = df.columns.str.strip()

    # Normalize columns to get: subject_id, label, weight_kg
    def _norm_study(s):
        s = str(s).strip().lower()
        if s.startswith("ga"): return "Ga"
        if s.startswith("ju"): return "Ju"
        if s.startswith("si"): return "Si"
        return s[:2].title()

    def _group_token_label(g):
        g = str(g).strip().lower()
        if g in {"co","control","controls","healthy","hc"}: return "Co","control"
        if g in {"pt","patient","patients","parkinson","pd"}: return "Pt","patient"
        if g.startswith("co"): return "Co","control"
        if g.startswith("pa"): return "Pt","patient"
        return "", np.nan

    cols = {c.lower(): c for c in df.columns}
    study   = cols.get("study","Study")
    group   = cols.get("group","Group")
    subjnum = cols.get("subjnum","Subjnum")
    weight  = cols.get("weight (kg)", "Weight (kg)")

    d = pd.DataFrame({
        "study":   df[study].map(_norm_study),
        "subjnum": df[subjnum].astype(str).str.extract(r"(\d+)", expand=False).fillna("0").astype(int).map(lambda x: f"{x:02d}"),
        "weight":  pd.to_numeric(df[weight], errors="coerce")
    })
    token_label = df[group].apply(_group_token_label)
    d["group_token"] = [t for (t, _) in token_label]
    d["label"]       = [l for (_, l) in token_label]
    d["subject_id"]  = d["study"] + d["group_token"] + d["subjnum"]
    d = d[["subject_id","label","weight"]].dropna(subset=["subject_id"])
    return d.drop_duplicates("subject_id")

def aggregate_windows_per_foot(win_df: pd.DataFrame, foot: str) -> pd.DataFrame:
    foot_df = win_df[win_df["foot"].str.lower() == foot.lower()]
    if foot_df.empty:
        return pd.DataFrame(columns=["subject_id"])
    # keep only numeric feature columns; some may be entirely NaN (e.g., kurtosis); drop all-NaN cols
    num_cols = ["mean","standard_deviation","skewness","kurtosis"]
    exist = [c for c in num_cols if c in foot_df.columns]
    drop_all_nan = [c for c in exist if foot_df[c].isna().all()]
    exist = [c for c in exist if c not in drop_all_nan]
    agg = (
        foot_df.groupby("subject_id")[exist]
        .mean(numeric_only=True)   # mean across windows
        .reset_index()
    )
    return agg

def build_combined(left_df: pd.DataFrame, right_df: pd.DataFrame) -> pd.DataFrame:
    L = left_df.add_suffix("_L");  L = L.rename(columns={"subject_id_L":"subject_id"})
    R = right_df.add_suffix("_R"); R = R.rename(columns={"subject_id_R":"subject_id"})
    combo = pd.merge(L, R, on="subject_id", how="inner")
    return combo

def fit_embed_and_plot(df, label_series, weight_series, prefix):
    # Prepare X
    feature_cols = [c for c in df.columns if c not in {"subject_id"}]
    X = df[feature_cols].copy()

    # If there are any remaining NaNs, impute with column medians to keep subjects
    for c in feature_cols:
        if X[c].isna().any():
            X[c] = X[c].fillna(X[c].median())

    # Z-score
    Xz = StandardScaler().fit_transform(X.values)

    # Handle tiny sample sizes
    n = X.shape[0]
    if n < 2:
        print(f"ℹ️ Not enough subjects for embeddings in {prefix} (n={n}).")
        return

    # --- PCA (2D) ---
    pca = PCA(n_components=min(2, Xz.shape[1]))
    Zp = pca.fit_transform(Xz)

    # --- t-SNE (2D) ---
    perp = max(5, min(30, n - 1))
    tsne = TSNE(n_components=2, learning_rate='auto', perplexity=perp, init="pca", random_state=42)
    Zt = tsne.fit_transform(Xz)

    # plotting helper
    def plot3d(XY, title, fname):
        fig = plt.figure(figsize=(8,6))
        ax = fig.add_subplot(111, projection='3d')
        labs = np.array(label_series)
        weights = np.array(weight_series)
        palette = {"patient":"red", "control":"blue"}
        for lab in np.unique(labs):
            idx = np.where(labs == lab)[0]
            ax.scatter(XY[idx,0], XY[idx,1], weights[idx],
                       s=60, alpha=0.8, c=palette.get(lab,"gray"), label=str(lab))
        ax.set_xlabel("Component 1")
        ax.set_ylabel("Component 2")
        ax.set_zlabel("Weight (kg)")
        ax.set_title(title)
        ax.legend()
        plt.tight_layout()
        plt.savefig(RESULTS / fname, dpi=300)
        plt.close()

    plot3d(Zp,  f"3D PCA — {prefix} (Z = Weight)",   f"{prefix}_3D_PCA.png")
    plot3d(Zt,  f"3D t-SNE — {prefix} (Z = Weight)", f"{prefix}_3D_tSNE.png")
    print(f"✅ Saved: {prefix}_3D_PCA.png, {prefix}_3D_tSNE.png")

# ------------------ main ------------------
def main():
    # 1) Load window-level features
    win_path = RESULTS / "features_windows.csv"
    if not win_path.exists():
        raise FileNotFoundError("❌ results/features_windows.csv not found. Run step2 first.")
    win = pd.read_csv(win_path)
    win.columns = win.columns.str.lower()

    # 2) Load demographics -> weight & (robust) label
    demo = load_demographics()  # subject_id, label, weight

    # 3) Aggregate per foot
    left  = aggregate_windows_per_foot(win, "left")
    right = aggregate_windows_per_foot(win, "right")

    # 4) Attach label & weight to left/right
    left  = left.merge(demo,  on="subject_id", how="left")
    right = right.merge(demo, on="subject_id", how="left")

    # 5) Combined = concatenate feature sets (left+right) per subject
    combined = build_combined(left.drop(columns=["label","weight"]),
                              right.drop(columns=["label","weight"]))
    combined = combined.merge(demo, on="subject_id", how="left")

    # 6) Embeddings & 3D plots (Z = weight)
    # Left
    if not left.empty:
        fit_embed_and_plot(
            df=left.drop(columns=["label","weight"], errors="ignore"),
            label_series=left["label"].fillna("unknown"),
            weight_series=left["weight"],
            prefix="Left_Foot"
        )
    else:
        print("ℹ️ Left-foot dataset is empty — skipping.")

    # Right
    if not right.empty:
        fit_embed_and_plot(
            df=right.drop(columns=["label","weight"], errors="ignore"),
            label_series=right["label"].fillna("unknown"),
            weight_series=right["weight"],
            prefix="Right_Foot"
        )
    else:
        print("ℹ️ Right-foot dataset is empty — skipping.")

    # Combined
    if not combined.empty:
        fit_embed_and_plot(
            df=combined.drop(columns=["label","weight"], errors="ignore"),
            label_series=combined["label"].fillna("unknown"),
            weight_series=combined["weight"],
            prefix="Combined_Features"
        )
    else:
        print("ℹ️ Combined dataset is empty — skipping.")

    print("🎯 All plots saved in 'results/'.")

if __name__ == "__main__":
    main()
