# === step1_gait_summary_fixed_v2.py ===
# Step 1 ONLY:
#   (1) Clean demographics summary (patients/controls, age, males/females, weight) -> results/summary.txt
#   (2) Graphical summaries (bars/hists/boxes + weight KDEs by sex)
#   (3) Example VGRF signals (left/right) for one control & one patient
#   (4) NEW: Direct comparison plots (patient vs control) per foot (raw and BW-normalized if weight available)
#
# Assumes:
#   data/demographics.xls  with columns:
#       ID, Study, Group, Subjnum, Gender, Age, Height (meters), Weight (kg), ...
#   data/*.txt  with 19 columns (1=time, 2–9 left sensors, 10–17 right sensors, 18 total L, 19 total R)
#   Filenames like GaCo01_02.txt, JuPt03_06.txt, SiCo12_01.txt
#
# Outputs (to results/):
#   summary.txt
#   counts_label_bar.png, counts_sex_bar.png, label_sex_grouped_bar.png
#   age_hist_by_label.png, age_box_by_label.png, weight_box_by_label.png
#   weight_kde_male.png, weight_kde_female.png
#   example_signal_<label>_<subject>_<foot>.png
#   compare_signal_left_raw.png / compare_signal_right_raw.png
#   compare_signal_left_bw_norm.png / compare_signal_right_bw_norm.png (if weight available)

import re, glob
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    import seaborn as sns
    _HAVE_SNS = True
except Exception:
    _HAVE_SNS = False

RESULTS = Path("results"); RESULTS.mkdir(exist_ok=True)

# TXT filenames: GaCo01_02.txt etc.
FNAME_RE = re.compile(r"^(Ga|Ju|Si)(Co|Pt)(\d{2})_(\d{2})\.txt$", re.IGNORECASE)
SUBJ_RE  = re.compile(r"^(Ga|Ju|Si)(Co|Pt)(\d{2})$", re.IGNORECASE)

# ------------------ Demographics ------------------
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
    df["subject_id"] = df["study"].fillna("").astype(str) + df["group_token"].astype(str) + df["subjnum"].fillna("")

    def _label_from_sid(s):
        m = SUBJ_RE.match(str(s))
        if not m: return np.nan
        return "control" if m.group(2).title()=="Co" else "patient"
    df.loc[df["label"].isna(), "label"] = df.loc[df["label"].isna(), "subject_id"].apply(_label_from_sid)

    keep = ["subject_id","label","sex","age","weight_kg"]
    meta = df[keep].drop_duplicates("subject_id")
    return meta

# ------------------ Signals ------------------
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

# ------------------ Reporting ------------------
def write_summary_txt(meta: pd.DataFrame):
    total   = int(meta["subject_id"].nunique())
    n_pat   = int((meta["label"]=="patient").sum())
    n_con   = int((meta["label"]=="control").sum())
    n_male  = int((meta["sex"]=="male").sum())
    n_fem   = int((meta["sex"]=="female").sum())
    age_m   = meta["age"].mean()
    age_s   = meta["age"].std(ddof=1)
    w = meta["weight_kg"].dropna()
    lines = [
        f"Subjects: {total}",
        f"Patients: {n_pat}",
        f"Controls: {n_con}",
        f"Males: {n_male}, Females: {n_fem}",
        f"Average age: {age_m:.2f} ± {age_s:.2f}",
        f"Weight (Kg): mean={w.mean():.2f}, sd={w.std(ddof=1):.2f}, min={w.min():.1f}, max={w.max():.1f}, n={len(w)}",
        "",
        "Counts by label:",
        meta["label"].value_counts().to_string(),
        "",
        "Counts by sex:",
        meta["sex"].value_counts().to_string(),
        "",
        "Label x Sex:",
        pd.crosstab(meta["label"], meta["sex"]).to_string()
    ]
    (RESULTS/"summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("✅ Saved: results/summary.txt")

def plot_graphical_summaries(meta: pd.DataFrame):
    counts_label = meta["label"].value_counts().reindex(["control","patient"]).fillna(0).astype(int)
    plt.figure(figsize=(5,4))
    plt.bar(counts_label.index, counts_label.values)
    plt.ylabel("count"); plt.title("Subjects by label")
    plt.tight_layout(); plt.savefig(RESULTS/"counts_label_bar.png", dpi=200); plt.close()

    counts_sex = meta["sex"].value_counts().reindex(["male","female"]).fillna(0).astype(int)
    plt.figure(figsize=(5,4))
    plt.bar(counts_sex.index, counts_sex.values)
    plt.ylabel("count"); plt.title("Subjects by sex")
    plt.tight_layout(); plt.savefig(RESULTS/"counts_sex_bar.png", dpi=200); plt.close()

    cross = pd.crosstab(meta["label"], meta["sex"]).reindex(index=["control","patient"], columns=["male","female"]).fillna(0)
    ax = cross.plot(kind="bar", figsize=(6,4))
    ax.set_ylabel("count"); ax.set_title("Subjects by label × sex")
    plt.tight_layout(); plt.savefig(RESULTS/"label_sex_grouped_bar.png", dpi=200); plt.close()

    plt.figure(figsize=(6,4))
    for lab in ["control","patient"]:
        s = meta.loc[meta["label"]==lab, "age"].dropna()
        if len(s): plt.hist(s, bins=20, alpha=0.5, density=True, label=lab)
    plt.xlabel("age (years)"); plt.ylabel("density"); plt.title("Age distribution by label")
    plt.legend(); plt.tight_layout(); plt.savefig(RESULTS/"age_hist_by_label.png", dpi=200); plt.close()

    groups = [meta.loc[meta["label"]==lab, "age"].dropna().values for lab in ["control","patient"]]
    plt.figure(figsize=(5,4)); plt.boxplot(groups, labels=["control","patient"], showmeans=True)
    plt.ylabel("age (years)"); plt.title("Age by label (boxplot)")
    plt.tight_layout(); plt.savefig(RESULTS/"age_box_by_label.png", dpi=200); plt.close()

    groups = [meta.loc[meta["label"]==lab, "weight_kg"].dropna().values for lab in ["control","patient"]]
    plt.figure(figsize=(5,4)); plt.boxplot(groups, labels=["control","patient"], showmeans=True)
    plt.ylabel("weight (kg)"); plt.title("Weight by label (boxplot)")
    plt.tight_layout(); plt.savefig(RESULTS/"weight_box_by_label.png", dpi=200); plt.close()

    print("✅ Saved graphical summaries (bar/hist/box).")

def plot_weight_kdes(meta: pd.DataFrame):
    if not {"weight_kg","sex","label"}.issubset(meta.columns):
        print("⚠️ Skipping weight KDEs; need weight_kg, sex, label."); return
    for sex in ["male","female"]:
        sub = meta[(meta["sex"]==sex) & meta["weight_kg"].notna()]
        if sub.empty: continue
        plt.figure(figsize=(6,4))
        if _HAVE_SNS:
            for lab in ["patient","control"]:
                s = sub.loc[sub["label"]==lab,"weight_kg"]
                if len(s): sns.kdeplot(s, label=lab, linewidth=2, fill=True, alpha=0.25)
            plt.legend(title=sex.capitalize())
        else:
            for lab in ["patient","control"]:
                s = sub.loc[sub["label"]==lab,"weight_kg"]
                if len(s): plt.hist(s, bins=20, density=True, alpha=0.4, label=lab)
            plt.legend(title=sex.capitalize())
        plt.xlabel("weight (kg)"); plt.ylabel("density"); plt.title(f"Weight — {sex.capitalize()}")
        plt.tight_layout(); plt.savefig(RESULTS/f"weight_kde_{sex}.png", dpi=200); plt.close()
    print("✅ Saved weight KDEs.")

def plot_example_signals(signals: pd.DataFrame, meta: pd.DataFrame, n_per_label=1):
    lab_map = meta.set_index("subject_id")["label"].to_dict()
    sig = signals.copy()
    sig["label"] = sig["subject_id"].map(lab_map).fillna(sig["label"]).str.lower()

    examples = []
    for lab in ["control","patient"]:
        subs = sig.loc[sig["label"]==lab, "subject_id"].unique().tolist()
        for sid in subs[:n_per_label]:
            examples.append((lab, sid))

    for lab, sid in examples:
        for foot in ["left","right"]:
            sub = sig[(sig["subject_id"]==sid) & (sig["foot"]==foot)].sort_values("time")
            if sub.empty: continue
            plt.figure(figsize=(10,4))
            plt.plot(sub["time"], sub["value"], linewidth=1.1)
            plt.title(f"{sid} — {foot.capitalize()} Foot ({lab})")
            plt.xlabel("Time (s)"); plt.ylabel("VGRF Total (N)")
            plt.tight_layout()
            out = RESULTS/f"example_signal_{lab}_{sid}_{foot}.png"
            plt.savefig(out, dpi=200); plt.close()
    print("✅ Saved example signal plots.")

# ---------- NEW: Patient vs Control direct comparison ----------
def _get_series(signals: pd.DataFrame, sid: str, foot: str):
    sub = signals[(signals["subject_id"]==sid) & (signals["foot"]==foot)].sort_values("time")
    if sub.empty: return None, None
    t = sub["time"].to_numpy()
    y = sub["value"].to_numpy()
    # rebase time to 0
    t = t - t[0]
    return t, y

def _resample_pair(t1, y1, t2, y2, fs=100.0, duration=None):
    # common duration
    max_dur = min(t1[-1], t2[-1])
    T = min(max_dur, duration) if duration is not None else max_dur
    grid = np.arange(0.0, T, 1.0/fs)
    y1i = np.interp(grid, t1, y1)
    y2i = np.interp(grid, t2, y2)
    return grid, y1i, y2i

def plot_patient_control_comparison(signals: pd.DataFrame, meta: pd.DataFrame, fs=100.0, duration=10.0):
    """Overlay patient vs control for each foot; also save BW-normalized version if weights exist."""
    # pick one control and one patient that both exist in signals
    avail = signals["subject_id"].unique().tolist()
    ctrl_sid = next((sid for sid in meta.loc[meta["label"]=="control","subject_id"] if sid in avail), None)
    pat_sid  = next((sid for sid in meta.loc[meta["label"]=="patient","subject_id"] if sid in avail), None)
    if not ctrl_sid or not pat_sid:
        print("⚠️ Skipping comparison: missing patient/control with signals.")
        return

    # weights (for normalization)
    weight_map = meta.set_index("subject_id")["weight_kg"].to_dict()
    ctrl_w = weight_map.get(ctrl_sid, np.nan)
    pat_w  = weight_map.get(pat_sid,  np.nan)
    have_bw = np.isfinite(ctrl_w) and np.isfinite(pat_w)

    for foot in ["left","right"]:
        t1, y1 = _get_series(signals, ctrl_sid, foot)
        t2, y2 = _get_series(signals, pat_sid,  foot)
        if t1 is None or t2 is None: 
            print(f"⚠️ Skipping comparison for {foot}: missing data."); 
            continue

        grid, y1i, y2i = _resample_pair(t1, y1, t2, y2, fs=fs, duration=duration)

        # RAW overlay
        plt.figure(figsize=(10,4))
        plt.plot(grid, y1i, label=f"Control {ctrl_sid}")
        plt.plot(grid, y2i, label=f"Patient {pat_sid}")
        plt.xlabel("Time (s)"); plt.ylabel("VGRF Total (N)")
        plt.title(f"Patient vs Control — {foot.capitalize()} (first {duration:g}s)")
        plt.legend(); plt.tight_layout()
        out = RESULTS/f"compare_signal_{foot}_raw.png"
        plt.savefig(out, dpi=200); plt.close()
        print(f"✅ Saved: {out}")

        # BW-normalized overlay (multiples of body weight)
        if have_bw:
            g = 9.81
            y1n = y1i / (ctrl_w * g)
            y2n = y2i / (pat_w  * g)
            plt.figure(figsize=(10,4))
            plt.plot(grid, y1n, label=f"Control {ctrl_sid}")
            plt.plot(grid, y2n, label=f"Patient {pat_sid}")
            plt.xlabel("Time (s)"); plt.ylabel("VGRF / Body Weight (×BW)")
            plt.title(f"Patient vs Control — {foot.capitalize()} (BW-normalized, first {duration:g}s)")
            plt.legend(); plt.tight_layout()
            out = RESULTS/f"compare_signal_{foot}_bw_norm.png"
            plt.savefig(out, dpi=200); plt.close()
            print(f"✅ Saved: {out}")
        else:
            print("ℹ️ Skipping BW-normalized comparison (missing weight for one/both subjects).")

# ------------------ Main ------------------
def main():
    meta = read_demographics()
    signals = load_all_signals()
    print(f"✅ Loaded {signals['subject_id'].nunique()} subjects, {len(signals):,} signal rows.")

    write_summary_txt(meta)
    plot_graphical_summaries(meta)
    plot_weight_kdes(meta)
    plot_example_signals(signals, meta, n_per_label=1)
    # NEW: direct comparison overlays (10 seconds window, adjustable)
    plot_patient_control_comparison(signals, meta, fs=100.0, duration=10.0)

    print("✅ Done. See the 'results/' folder.")

if __name__ == "__main__":
    main()
