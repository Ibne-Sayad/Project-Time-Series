# === d2_01_prepare_ml_tables.py ===
"""
Prepare ML-ready tables for Deliverable 2 (classification + regression).

Inputs:
    - data/demographics.xls
    - results/01_features/features_windows.csv

features_windows.csv has columns:
    win_id, subject_id, foot, label, mean, standard_deviation, skewness, kurtosis

We will:
    1) Aggregate window-level features per (subject_id, foot)
    2) Merge with demographics (label, age, weight_kg)
    3) Save three tables:
        - results/02_ml_tables/d2_left_features.csv
        - results/02_ml_tables/d2_right_features.csv
        - results/02_ml_tables/d2_both_features.csv
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd

RESULTS_ROOT = Path("results")
FEATURE_RESULTS = RESULTS_ROOT / "01_features"
ML_TABLE_RESULTS = RESULTS_ROOT / "02_ml_tables"
ML_TABLE_RESULTS.mkdir(parents=True, exist_ok=True)

WINDOWS_CSV = FEATURE_RESULTS / "features_windows.csv"

# ---------- Demographics loader (same as step1, trimmed) ----------

SUBJ_RE = re.compile(r"^(Ga|Ju|Si)(Co|Pt)(\d{2})$", re.IGNORECASE)

def _normalize_study(s: str) -> str:
    s = str(s).strip().lower()
    if s.startswith("ga"): return "Ga"
    if s.startswith("ju"): return "Ju"
    if s.startswith("si"): return "Si"
    return s[:2].title()

def _group_to_token_and_label(g: str):
    g = str(g).strip().lower()
    if g in {"co","control","controls","healthy","hc"}: return "Co","control"
    if g in {"pt","patient","patients","parkinson","pd"}: return "Pt","patient"
    if g.startswith("co"): return "Co","control"
    if g.startswith("pa"): return "Pt","patient"
    return None, None

def read_demographics() -> pd.DataFrame:
    demo_path = Path("data/demographics.xls")
    if not demo_path.exists():
        raise FileNotFoundError("[ERROR] demographics.xls not found at data/demographics.xls")

    df = pd.read_excel(demo_path)
    df.columns = df.columns.str.strip()

    rename = {
        "ID":"id", "Study":"study", "Group":"group", "Subjnum":"subjnum",
        "Gender":"sex", "Age":"age", "Weight (kg)":"weight_kg"
    }
    low_map = {c.lower(): c for c in df.columns}
    norm = {}
    for k, v in rename.items():
        col = low_map.get(k.lower())
        if col:
            norm[col] = v
    df = df.rename(columns=norm)

    if "subjnum" in df:
        df["subjnum"] = (
            df["subjnum"].astype(str).str.extract(r"(\d+)", expand=False)
            .fillna("0").astype(int).map(lambda x: f"{x:02d}")
        )
    if "study" in df:
        df["study"] = df["study"].apply(_normalize_study)
    if "sex" in df:
        df["sex"] = (
            df["sex"].astype(str).str.strip().str.lower()
            .replace({"m": "male", "f": "female"})
        )
    for c in ["age", "weight_kg"]:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    tok_lab = df["group"].apply(_group_to_token_and_label)
    df["group_token"] = [t for (t, _) in tok_lab]
    df["label"]       = [l for (_, l) in tok_lab]

    df["group_token"] = df["group_token"].fillna("")
    df["subject_id"] = (
        df["study"].fillna("").astype(str)
        + df["group_token"].astype(str)
        + df["subjnum"].fillna("")
    )

    def _label_from_sid(s):
        m = SUBJ_RE.match(str(s))
        if not m:
            return np.nan
        return "control" if m.group(2).title() == "Co" else "patient"

    df.loc[df["label"].isna(), "label"] = (
        df.loc[df["label"].isna(), "subject_id"].apply(_label_from_sid)
    )

    keep = ["subject_id", "label", "sex", "age", "weight_kg"]
    meta = df[keep].drop_duplicates("subject_id")
    return meta

# ---------- Build subject-foot features from features_windows.csv ----------

def load_and_aggregate_windows() -> pd.DataFrame:
    """Load features_windows.csv and aggregate per (subject_id, foot)."""
    if not WINDOWS_CSV.exists():
        raise FileNotFoundError(f"[ERROR] features_windows.csv not found at {WINDOWS_CSV}")

    df = pd.read_csv(WINDOWS_CSV)

    needed = {"subject_id", "foot", "mean", "standard_deviation", "skewness", "kurtosis"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(
            f"[ERROR] features_windows.csv is missing required columns: {missing}\n"
            "It must contain at least: subject_id, foot, mean, standard_deviation, skewness, kurtosis."
        )

    # Ignore 'label' here; we trust demographics for label
    if "label" in df.columns:
        df = df.drop(columns=["label"])

    base_feats = ["mean", "standard_deviation", "skewness", "kurtosis"]

    # Aggregate with ['mean', 'std', 'skew'] only (no 'kurt' to avoid AttributeError)
    grouped = (
        df.groupby(["subject_id", "foot"])[base_feats]
        .agg(["mean", "std", "skew"])
        .reset_index()
    )

    # Manually set column names so 'subject_id' really is 'subject_id'
    columns = ["subject_id", "foot"]
    for feat in base_feats:
        for stat in ["mean", "std", "skew"]:
            columns.append(f"{feat}_{stat}")
    grouped.columns = columns

    return grouped

def merge_with_demographics(feat: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    meta_small = meta[["subject_id", "label", "age", "weight_kg"]].drop_duplicates("subject_id")
    merged = feat.merge(meta_small, on="subject_id", how="inner")
    merged = merged.dropna(subset=["label", "age"])
    merged["label"] = merged["label"].astype(str).str.strip().str.lower()
    return merged

def make_left_right_both_tables(df: pd.DataFrame):
    """
    Split into left/right/both tables and save them.
    Assumes df has columns:
        subject_id, foot, label, age, weight_kg, <aggregated feature columns...>
    """

    left = df[df["foot"].astype(str).str.lower() == "left"].copy()
    right = df[df["foot"].astype(str).str.lower() == "right"].copy()

    feature_cols = [
        c for c in df.columns
        if c not in ["subject_id", "foot", "label", "age", "weight_kg"]
    ]

    # Left table
    left_ren = left[["subject_id", "label", "age", "weight_kg"] + feature_cols].copy()
    left_ren = left_ren.rename(columns={c: f"{c}_L" for c in feature_cols})

    # Right table
    right_ren = right[["subject_id", "label", "age", "weight_kg"] + feature_cols].copy()
    right_ren = right_ren.rename(columns={c: f"{c}_R" for c in feature_cols})

    # Combined: subjects that have both left and right
    both = pd.merge(
        left_ren,
        right_ren.drop(columns=["label", "age", "weight_kg"]),
        on="subject_id",
        how="inner",
    )

    left.to_csv(ML_TABLE_RESULTS / "d2_left_features.csv", index=False)
    right.to_csv(ML_TABLE_RESULTS / "d2_right_features.csv", index=False)
    both.to_csv(ML_TABLE_RESULTS / "d2_both_features.csv", index=False)

    print(f"[OK] Saved: {ML_TABLE_RESULTS / 'd2_left_features.csv'}  (n={len(left)})")
    print(f"[OK] Saved: {ML_TABLE_RESULTS / 'd2_right_features.csv'} (n={len(right)})")
    print(f"[OK] Saved: {ML_TABLE_RESULTS / 'd2_both_features.csv'}  (n={len(both)})")

def main():
    print("== D2 Step 1: Preparing ML tables ==")
    meta = read_demographics()
    print(f"[OK] Loaded demographics for {meta['subject_id'].nunique()} subjects.")

    feat = load_and_aggregate_windows()
    print(f"[OK] Aggregated window features to subject-foot level: {feat.shape[0]} rows, {feat.shape[1]} columns.")

    merged = merge_with_demographics(feat, meta)
    print(f"[OK] After merging & cleaning: {merged.shape[0]} rows.")

    make_left_right_both_tables(merged)
    print("[OK] Done. ML tables ready in 'results/02_ml_tables/'.")

if __name__ == "__main__":
    main()

