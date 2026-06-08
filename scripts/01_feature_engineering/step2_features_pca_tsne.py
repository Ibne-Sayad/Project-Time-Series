# === step2_features_pca_tsne.py ===
# Goal:
#   - Window signals every 30 ms with 15 ms step (default, configurable)
#   - Compute TSFresh features (mean, standard_deviation, skewness, kurtosis) for each window
#   - Aggregate window-level features per subject (mean/std/skew/kurt over windows), average across feet
#   - Z-score normalize subject-level feature matrix
#   - Plot PCA and t-SNE to inspect clusters (colored by patient/control)
#
# Inputs (same as step1):
#   data/demographics.xls with columns: ID, Study, Group, Subjnum, Gender, Age, Weight (kg), ...
#   data/*.txt 19 columns: time, L1..L8, R1..R8, total_left(col18), total_right(col19)
#   Filenames: GaCo01_02.txt / JuPt03_06.txt / SiCo12_01.txt (study, group, subjnum, walk)
#
# Outputs (to results/01_features/):
#   features_windows.csv
#   features_subject_agg.csv
#   subject_pca_scatter.png
#   subject_tsne_scatter.png
#
# Notes:
#   - Defaults assume ~100 Hz sampling. Adjust --fs if needed.
#   - Falls back to a NumPy/Pandas feature calculator if tsfresh is unavailable.

import re, glob, os, warnings
from pathlib import Path
from typing import Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Optional tsfresh
_HAVE_TSFRESH = True
try:
    from tsfresh.feature_extraction import extract_features
except Exception:
    _HAVE_TSFRESH = False

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

warnings.filterwarnings("ignore", category=UserWarning)

RESULTS = Path("results") / "01_features"
RESULTS.mkdir(parents=True, exist_ok=True)

# ------------------ Filename patterns (same as step1) ------------------
FNAME_RE = re.compile(r"^(Ga|Ju|Si)(Co|Pt)(\d{2})_(\d{2})\.txt$", re.IGNORECASE)
SUBJ_RE  = re.compile(r"^(Ga|Ju|Si)(Co|Pt)(\d{2})$", re.IGNORECASE)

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

# ------------------ Demographics (reused logic) ------------------
def read_demographics() -> pd.DataFrame:
    demo_path = Path("data/demographics.xls")
    if not demo_path.exists():
        raise FileNotFoundError("❌ demographics.xls not found at data/demographics.xls")

    df = pd.read_excel(demo_path)
    df.columns = df.columns.str.strip()

    rename = {
        "ID":"id", "Study":"study", "Group":"group", "Subjnum":"subjnum",
        "Gender":"sex", "Age":"age", "Weight (kg)":"weight_kg"
    }
    low_map = {c.lower(): c for c in df.columns}
    norm = {}
    for k,v in rename.items():
        col = low_map.get(k.lower())
        if col: norm[col] = v
    df = df.rename(columns=norm)

    if "subjnum" in df:
        df["subjnum"] = (
            df["subjnum"].astype(str).str.extract(r"(\d+)", expand=False)
            .fillna("0").astype(int).map(lambda x: f"{x:02d}")
        )
    if "study" in df:
        df["study"] = df["study"].apply(_normalize_study)
    if "sex" in df:
        df["sex"] = df["sex"].astype(str).str.strip().str.lower().replace({"m":"male","f":"female"})
    for c in ["age","weight_kg"]:
        if c in df: df[c] = pd.to_numeric(df[c], errors="coerce")

    tok_lab = df["group"].apply(_group_to_token_and_label)
    df["group_token"] = [t for (t, _) in tok_lab]
    df["label"]       = [l for (_, l) in tok_lab]
    df["group_token"] = df["group_token"].fillna("")
    df["subject_id"]  = df["study"].fillna("").astype(str) + df["group_token"].astype(str) + df["subjnum"].fillna("")

    def _label_from_sid(s):
        m = SUBJ_RE.match(str(s))
        if not m: return np.nan
        return "control" if m.group(2).title()=="Co" else "patient"
    df.loc[df["label"].isna(), "label"] = df.loc[df["label"].isna(), "subject_id"].apply(_label_from_sid)

    keep = ["subject_id","label","sex","age","weight_kg"]
    meta = df[keep].drop_duplicates("subject_id")
    if meta.empty:
        raise RuntimeError("❌ Empty demographics after normalization.")
    return meta

# ------------------ Signal loading (reused logic) ------------------
def parse_signal_txt(path: str) -> pd.DataFrame:
    name = Path(path).name
    m = FNAME_RE.match(name)
    if not m:
        return pd.DataFrame()
    study, group_tok, subjnum, walk = m.groups()
    subject_id = f"{study.title()}{group_tok.title()}{subjnum}"
    label = "control" if group_tok.lower()=="co" else "patient"

    raw = pd.read_csv(path, sep=r"\s+", header=None, engine="python", comment="#")
    if raw.shape[1] < 19:
        raise ValueError(f"{name}: expected 19 columns, got {raw.shape[1]}")

    time = pd.to_numeric(raw.iloc[:,0], errors="coerce")
    total_left  = pd.to_numeric(raw.iloc[:,17], errors="coerce")  # col 18
    total_right = pd.to_numeric(raw.iloc[:,18], errors="coerce")  # col 19

    left_df  = pd.DataFrame({"subject_id":subject_id,"time":time,"foot":"left","value":total_left,"label":label})
    right_df = pd.DataFrame({"subject_id":subject_id,"time":time,"foot":"right","value":total_right,"label":label})
    return pd.concat([left_df,right_df], ignore_index=True).dropna(subset=["time","value"])

def load_all_signals() -> pd.DataFrame:
    files = sorted(set(glob.glob("data/*.txt") + glob.glob("data/**/*.txt", recursive=True)))
    if not files:
        raise FileNotFoundError("❌ No TXT files found under data/ or data/**/")
    dfs = []
    for f in files:
        try:
            df = parse_signal_txt(f)
            if not df.empty: dfs.append(df)
        except Exception as e:
            print(f"⚠️ Skipping {Path(f).name}: {e}")
    if not dfs:
        raise FileNotFoundError("❌ Parsed zero usable TXT files. Check filename pattern or column count.")
    return pd.concat(dfs, ignore_index=True)

# ------------------ Resample and window ------------------
def resample_uniform(t: np.ndarray, y: np.ndarray, fs: float) -> Tuple[np.ndarray, np.ndarray]:
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    mask = np.isfinite(t) & np.isfinite(y)
    t, y = t[mask], y[mask]
    if t.size == 0:
        return np.array([]), np.array([])
    t = t - t.min()
    if len(t) < 2:
        return np.array([]), np.array([])
    T = t.max()
    step = 1.0 / fs
    grid = np.arange(0.0, T + 1e-9, step)
    yi = np.interp(grid, t, y)
    return grid, yi

def make_windows(y: np.ndarray, win_len: int, step_len: int) -> np.ndarray:
    """Return 2D array (n_windows, win_len) using a simple rolling loop (safe for moderate sizes)."""
    n = len(y)
    if n < win_len:
        return np.empty((0, win_len))
    starts = np.arange(0, n - win_len + 1, step_len, dtype=int)
    out = np.empty((len(starts), win_len), dtype=float)
    for i, s in enumerate(starts):
        out[i] = y[s:s+win_len]
    return out

# ------------------ Window-level feature extraction ------------------
def compute_window_features_numpy(wmat: np.ndarray) -> pd.DataFrame:
    """Fast fallback if tsfresh is not available: mean, std, skewness, kurtosis per window."""
    if wmat.size == 0:
        return pd.DataFrame(columns=["mean","standard_deviation","skewness","kurtosis"])
    x = wmat
    mean = x.mean(axis=1)
    std  = x.std(axis=1, ddof=1)
    xc = x - mean[:, None]
    m2 = (xc**2).mean(axis=1)
    m3 = (xc**3).mean(axis=1)
    m4 = (xc**4).mean(axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        skew = m3 / np.where(m2 <= 0, np.nan, (m2 ** 1.5))
        kurt = m4 / np.where(m2 <= 0, np.nan, (m2 ** 2)) - 3.0  # excess kurtosis
    return pd.DataFrame({
        "mean": mean,
        "standard_deviation": std,
        "skewness": skew,
        "kurtosis": kurt
    })

def compute_window_features_tsfresh(long_df: pd.DataFrame) -> pd.DataFrame:
    # Restrict to the four required feature calculators
    fc = {
        "value": {
            "mean": None,
            "standard_deviation": None,
            "skewness": None,
            "kurtosis": None,
        }
    }
    feats = extract_features(
        long_df,
        column_id="win_id",
        column_sort="t",
        kind_to_fc_parameters=fc,
        disable_progressbar=False,
        n_jobs=max(1, (os.cpu_count() or 2) - 1),
    )
    feats = feats.rename(columns={
        "value__mean": "mean",
        "value__standard_deviation": "standard_deviation",
        "value__skewness": "skewness",
        "value__kurtosis": "kurtosis",
    })
    return feats

# ------------------ Embeddings (PCA/t-SNE) ------------------
def plot_embeddings(features: pd.DataFrame, labels: pd.Series, prefix: str):
    # Z-score
    scaler = StandardScaler()
    X = features.values
    Xz = scaler.fit_transform(X)

    # PCA
    pca = PCA(n_components=2, random_state=42)
    Zp = pca.fit_transform(Xz)
    plt.figure(figsize=(7,6))
    for lab, mk in [("control","o"), ("patient","^")]:
        m = (labels == lab).values
        if m.any():
            plt.scatter(Zp[m,0], Zp[m,1], label=lab, marker=mk, s=40, alpha=0.8)
    plt.title("PCA (z-scored subject features)")
    plt.xlabel("PC1"); plt.ylabel("PC2"); plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / f"{prefix}_pca_scatter.png", dpi=220)
    plt.close()

    # t-SNE (only if enough samples)
    n = len(features)
    if n >= 5:
        perp = max(5, min(30, n - 1))
        tsne = TSNE(n_components=2, learning_rate='auto', perplexity=perp, init="pca", random_state=42)
        Zt = tsne.fit_transform(Xz)
        plt.figure(figsize=(7,6))
        for lab, mk in [("control","o"), ("patient","^")]:
            m = (labels == lab).values
            if m.any():
                plt.scatter(Zt[m,0], Zt[m,1], label=lab, marker=mk, s=40, alpha=0.8)
        plt.title(f"t-SNE (perplexity={perp}, z-scored subject features)")
        plt.xlabel("Dim 1"); plt.ylabel("Dim 2"); plt.legend()
        plt.tight_layout()
        plt.savefig(RESULTS / f"{prefix}_tsne_scatter.png", dpi=220)
        plt.close()
    else:
        print("ℹ️ Skipping t-SNE (need ≥5 subjects).")

# ------------------ Main pipeline ------------------
def run(fs=100.0, window_ms=30.0, step_ms=15.0, max_seconds=None):
    """
    fs: target resampling rate in Hz
    window_ms: window length in milliseconds
    step_ms: step size in milliseconds
    max_seconds: optionally cap each subject/foot to this many seconds after resampling (None = full)
    """
    meta    = read_demographics()
    signals = load_all_signals()

    subj_to_label = meta.set_index("subject_id")["label"].to_dict()

    win_records = []          # for tsfresh long format: [ (win_id, t, value) ... ]
    win_meta = []             # map window -> subject_id, foot, label
    win_features_all = []     # for numpy fallback

    win_len  = int(round(fs * (window_ms / 1000.0)))
    step_len = int(round(fs * (step_ms   / 1000.0)))
    assert win_len >= 2 and step_len >= 1, "Window/step too small for chosen fs."

    # Iterate by subject/foot
    for (sid, foot), sub in signals.groupby(["subject_id","foot"], sort=False):
        sub = sub.sort_values("time")
        t = sub["time"].to_numpy(float)
        y = sub["value"].to_numpy(float)
        t, y = resample_uniform(t, y, fs=fs)
        if t.size == 0: 
            continue
        if max_seconds is not None:
            last = np.searchsorted(t, max_seconds, side="right")
            t, y = t[:last], y[:last]
        # Windowing
        wmat = make_windows(y, win_len, step_len)
        if wmat.size == 0:
            continue

        # For TSFresh, prepare long form per window
        if _HAVE_TSFRESH:
            times = np.arange(win_len) / fs  # local time within window
            for i in range(wmat.shape[0]):
                wid = f"{sid}__{foot}__{i:06d}"
                block = pd.DataFrame({"win_id": wid, "t": times, "value": wmat[i]})
                win_records.append(block)
                win_meta.append((wid, sid, foot, subj_to_label.get(sid, "unknown")))
        else:
            # Store numpy-based features directly (fallback)
            feats_np = compute_window_features_numpy(wmat)
            feats_np["win_id"] = [f"{sid}__{foot}__{i:06d}" for i in range(len(feats_np))]
            feats_np["subject_id"] = sid
            feats_np["foot"] = foot
            feats_np["label"] = subj_to_label.get(sid, "unknown")
            win_features_all.append(feats_np)

    # ---- Compute window-level features ----
    if _HAVE_TSFRESH:
        if not win_records:
            raise RuntimeError("❌ No windows prepared for TSFresh; check data or parameters.")
        long_df = pd.concat(win_records, ignore_index=True)
        feats = compute_window_features_tsfresh(long_df)
        feats.index.name = "win_id"
        feats.reset_index(inplace=True)
        meta_df = pd.DataFrame(win_meta, columns=["win_id","subject_id","foot","label"])
        feats = meta_df.merge(feats, on="win_id", how="left")
    else:
        if not win_features_all:
            raise RuntimeError("❌ No windows available for fallback features; check data or parameters.")
        feats = pd.concat(win_features_all, ignore_index=True)

    # Save window-level features
    feats.to_csv(RESULTS/"features_windows.csv", index=False)
    print(f"Saved window-level features: results/01_features/features_windows.csv  (rows={len(feats)})")

    # ---- Subject-level aggregation over windows ----
    # We have window-level columns: ["mean","standard_deviation","skewness","kurtosis"].
    # For EACH subject/foot, compute mean/std/skew/kurt OVER WINDOWS for each column,
    # then average across feet to get one vector per subject.

    numeric_cols = ["mean","standard_deviation","skewness","kurtosis"]

    # (1) aggregate per (subject_id, foot) across windows -> flatten columns
    agg1 = (
        feats
        .groupby(["subject_id","foot"])[numeric_cols]
        .agg(["mean", "std", pd.Series.skew, pd.Series.kurt])
        .reset_index()
    )

    # Flatten MultiIndex columns: e.g. ("mean","mean") -> "mean_mean"
    agg1.columns = (
        ["subject_id","foot"]
        + [f"{col}_{stat}" for (col, stat) in agg1.columns.tolist()[2:]]
    )

    # (2) average the two feet to get one row per subject
    agg2 = (
        agg1
        .groupby("subject_id", as_index=False)
        .mean(numeric_only=True)
    )

    # attach label
    label_map = meta.set_index("subject_id")["label"].to_dict()
    agg2["label"] = agg2["subject_id"].map(label_map)

    # reorder columns
    cols = ["subject_id","label"] + [c for c in agg2.columns if c not in {"subject_id","label"}]
    agg2 = agg2[cols]

    # ---- FIX: safely drop columns that are all-NaN (avoid boolean mask mismatch) ----
    num_cols = [c for c in agg2.columns if c not in {"subject_id","label"}]
    if num_cols:
        all_nan_mask = agg2[num_cols].isna().all()
        drop_cols = [c for c, is_nan in all_nan_mask.items() if is_nan]
        if drop_cols:
            agg2.drop(columns=drop_cols, inplace=True)

    # save subject-level features
    agg2.to_csv(RESULTS/"features_subject_agg.csv", index=False)
    print(f"Saved subject-level features: results/01_features/features_subject_agg.csv  (rows={len(agg2)})")

    # ---- Embeddings (PCA/t-SNE) on subject-level feature matrix ----
    X = agg2.drop(columns=["subject_id","label"])
    y = agg2["label"].fillna("unknown")
    if X.shape[0] >= 2 and X.shape[1] >= 2:
        plot_embeddings(X, y, prefix="subject")
        print("Saved PCA and t-SNE plots under results/01_features/")
    else:
        print("ℹ️ Skipping embeddings (not enough subjects or features).")

def main():
    import argparse
    p = argparse.ArgumentParser(description="TSFresh windowed features + PCA/t-SNE clustering")
    p.add_argument("--fs", type=float, default=100.0, help="Target resample frequency in Hz (default: 100)")
    p.add_argument("--window_ms", type=float, default=30.0, help="Window length in ms (default: 30)")
    p.add_argument("--step_ms", type=float, default=15.0, help="Step size in ms (default: 15)")
    p.add_argument("--max_seconds", type=float, default=None, help="Optional cap per subject/foot after resampling")
    args = p.parse_args()

    print(f"== Windowing & Features ==\n• fs={args.fs} Hz  • window={args.window_ms} ms  • step={args.step_ms} ms  • cap={args.max_seconds}")
    if not _HAVE_TSFRESH:
        print("⚠️ tsfresh not found — using fast NumPy/Pandas fallback (same 4 features).")
    run(fs=args.fs, window_ms=args.window_ms, step_ms=args.step_ms, max_seconds=args.max_seconds)
    print("Done. See 'results/01_features/' folder.")

if __name__ == "__main__":
    main()
