# scripts/02_plot_examples.py
import os
from pathlib import Path
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# -------------------------
# Config & paths
# -------------------------
RESULTS_DIR = Path("results/examples")
RAW_DIR_CANDIDATES = [Path("data/raw"), Path("data")]
DEMOGRAPHICS_CANDIDATES = [
    Path("data/metadata/demographics.xlsx"),
    Path("data/metadata/demographics.xls"),
    Path("data/demographics.xlsx"),
    Path("data/demographics.xls"),
]

FS = 100.0  # Hz (GaitPDB sampling rate)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# -------------------------
# Helpers
# -------------------------
def find_demographics_path():
    for p in DEMOGRAPHICS_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError(
        "demographics file not found. Expected one of:\n" +
        "\n".join(str(p) for p in DEMOGRAPHICS_CANDIDATES)
    )

def load_demographics():
    p = find_demographics_path()
    print(f"✅ Using demographics at: {p}")
    if p.suffix == ".xlsx":
        df = pd.read_excel(p, engine="openpyxl")
    else:
        df = pd.read_excel(p)  # .xls via xlrd
    # normalize headers
    df.columns = df.columns.str.strip().str.lower()
    # detect columns
    subj_col = next((c for c in df.columns if "subject" in c or c == "id"), None)
    label_col = next((c for c in df.columns if c in ("label", "group", "status")), None)
    sex_col = next((c for c in df.columns if c in ("sex", "gender")), None)
    age_col = next((c for c in df.columns if "age" in c), None)

    # minimal requirement: label + some subject handle
    if subj_col is None:
        # fallback to row index as subject_id
        df["subject_id"] = df.index.astype(str)
    else:
        df = df.rename(columns={subj_col: "subject_id"})
    if label_col:
        df = df.rename(columns={label_col: "label"})
    else:
        raise KeyError("No label/group/status column found in demographics.")

    # keep consistent subset
    keep = ["subject_id", "label"]
    if sex_col: df = df.rename(columns={sex_col: "sex"}); keep.append("sex")
    if age_col: df = df.rename(columns={age_col: "age"}); keep.append("age")
    df = df[keep].copy()

    # Normalize labels to 'PD' and 'CO'
    df["label"] = df["label"].astype(str).str.strip().str.upper().replace({
        "PATIENT": "PD", "P": "PD", "PD": "PD",
        "CONTROL": "CO", "C": "CO", "CO": "CO"
    })

    # Make a filename-friendly subject string for matching
    df["subject_str"] = df["subject_id"].astype(str).str.lower()
    return df

def find_all_signal_files():
    files = []
    for base in RAW_DIR_CANDIDATES:
        if base.exists():
            files.extend([p for p in base.rglob("*.txt") if p.is_file()])
    if not files:
        raise FileNotFoundError(
            "No .txt VGRF files found. Place raw gait .txt files under data/raw/ or data/."
        )
    return files

def extract_subject_token(name: str) -> str:
    """
    Try to extract a subject-identifying token from a filename.
    Strategy: keep alphanumerics plus dashes/underscores; also return any numeric chunk.
    """
    stem = Path(name).stem.lower()
    # common: try longest numeric sequence as an identifier
    nums = re.findall(r"\d+", stem)
    if nums:
        return max(nums, key=len)
    # fallback: return stem itself
    return stem

def subject_matches_filename(subject_str: str, filename: str) -> bool:
    """
    Decide if a demographics subject string matches a given filename.
    Match if subject_str is a substring of the filename OR the numeric token matches.
    """
    fname = Path(filename).name.lower()
    if subject_str and subject_str in fname:
        return True
    subj_token = extract_subject_token(subject_str)
    file_token = extract_subject_token(fname)
    return subj_token and file_token and (subj_token == file_token)

def group_files_by_subject(files, demo_df: pd.DataFrame):
    """
    Map available files to subjects present in demographics.
    Returns dict: subject_id -> [files...]
    """
    mapping = {}
    for _, row in demo_df.iterrows():
        sid = row["subject_id"]
        sstr = str(row["subject_str"])
        matched = [f for f in files if subject_matches_filename(sstr, f.name)]
        if matched:
            mapping[sid] = matched
    return mapping

def pick_example_subjects(demo_df, files_by_subject):
    """Pick one PD and one CO subject that both have files."""
    pd_ids = [sid for sid, row in demo_df.set_index("subject_id").iterrows() if row["label"] == "PD"]
    co_ids = [sid for sid, row in demo_df.set_index("subject_id").iterrows() if row["label"] == "CO"]

    pd_example = next((sid for sid in pd_ids if sid in files_by_subject), None)
    co_example = next((sid for sid in co_ids if sid in files_by_subject), None)

    if pd_example is None or co_example is None:
        raise RuntimeError("Could not find both PD and CO subjects with available files.")
    return pd_example, co_example

def load_vgrf_sum_channels(txt_path: Path):
    """
    Load a VGRF file. Assumes whitespace-separated numbers.
    If no header, we read as numeric and take the last two columns as Left/Right total sums.
    Returns time(s), left, right
    """
    arr = np.loadtxt(txt_path)  # robust for pure numeric whitespace files
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)

    if arr.shape[1] < 2:
        raise ValueError(f"File {txt_path} does not contain at least two columns.")

    # Last two columns are total sums per foot (per PhysioNet description)
    # We don't know which is left vs right; we will name by order.
    left = arr[:, -2]
    right = arr[:, -1]

    n = len(left)
    t = np.arange(n) / FS
    return t, left, right

def plot_subject_examples(subject_id, label, files, n_files=1):
    """
    Plot first n_files for given subject_id. For each file:
    - Left and Right foot total sums vs time
    - Save figures
    Returns list of saved paths.
    """
    saved = []
    # sort files for consistency
    files = sorted(files)[:n_files]

    for i, f in enumerate(files, start=1):
        t, lft, rgt = load_vgrf_sum_channels(f)

        # 1) Left
        plt.figure(figsize=(10, 4))
        plt.plot(t, lft)
        plt.title(f"Subject {subject_id} — LEFT foot ({label})\n{f.name}")
        plt.xlabel("Time (s)")
        plt.ylabel("VGRF (N)")
        plt.tight_layout()
        out_left = RESULTS_DIR / f"{subject_id}_{label}_LEFT_{i}.png"
        plt.savefig(out_left, dpi=150)
        plt.close()
        saved.append(out_left)

        # 2) Right
        plt.figure(figsize=(10, 4))
        plt.plot(t, rgt)
        plt.title(f"Subject {subject_id} — RIGHT foot ({label})\n{f.name}")
        plt.xlabel("Time (s)")
        plt.ylabel("VGRF (N)")
        plt.tight_layout()
        out_right = RESULTS_DIR / f"{subject_id}_{label}_RIGHT_{i}.png"
        plt.savefig(out_right, dpi=150)
        plt.close()
        saved.append(out_right)

        # 3) Overlay Left vs Right for quick symmetry view
        plt.figure(figsize=(10, 4))
        plt.plot(t, lft, label="Left")
        plt.plot(t, rgt, label="Right")
        plt.title(f"Subject {subject_id} — Left vs Right ({label})\n{f.name}")
        plt.xlabel("Time (s)")
        plt.ylabel("VGRF (N)")
        plt.legend()
        plt.tight_layout()
        out_overlay = RESULTS_DIR / f"{subject_id}_{label}_LvsR_{i}.png"
        plt.savefig(out_overlay, dpi=150)
        plt.close()
        saved.append(out_overlay)

    return saved

def plot_pd_vs_co_comparison(pd_file: Path, co_file: Path):
    """
    Make a single figure comparing a PD subject vs a CO subject (Left & Right in two rows).
    """
    t_pd, l_pd, r_pd = load_vgrf_sum_channels(pd_file)
    t_co, l_co, r_co = load_vgrf_sum_channels(co_file)

    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=False)
    axes[0].plot(t_co, l_co, label="CO Left")
    axes[0].plot(t_co, r_co, label="CO Right")
    axes[0].set_title(f"Control example: {co_file.name}")
    axes[0].set_ylabel("VGRF (N)")
    axes[0].legend()

    axes[1].plot(t_pd, l_pd, label="PD Left")
    axes[1].plot(t_pd, r_pd, label="PD Right")
    axes[1].set_title(f"Patient (PD) example: {pd_file.name}")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("VGRF (N)")
    axes[1].legend()

    plt.tight_layout()
    out = RESULTS_DIR / f"PD_vs_CO_comparison.png"
    plt.savefig(out, dpi=150)
    plt.close()
    return out

# -------------------------
# Main
# -------------------------
def main():
    demo = load_demographics()
    all_files = find_all_signal_files()
    files_by_subject = group_files_by_subject(all_files, demo)
    pd_id, co_id = pick_example_subjects(demo, files_by_subject)

    pd_files = files_by_subject[pd_id]
    co_files = files_by_subject[co_id]

    print(f"✅ Selected PD subject: {pd_id} (files: {len(pd_files)})")
    print(f"✅ Selected CO subject: {co_id} (files: {len(co_files)})")

    # Plot per-subject examples (1 file each by default)
    saved_pd = plot_subject_examples(pd_id, "PD", pd_files, n_files=1)
    saved_co = plot_subject_examples(co_id, "CO", co_files, n_files=1)

    # Combined PD vs CO comparison figure (use first file from each)
    comp_path = plot_pd_vs_co_comparison(pd_files[0], co_files[0])

    print("\n📁 Saved example figures:")
    for p in saved_pd + saved_co + [comp_path]:
        print(" -", p)

if __name__ == "__main__":
    main()
