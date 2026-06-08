import os
import glob
import re
import pandas as pd

DATA_DIR = "data"

def load_demographics(data_dir=DATA_DIR):
    """
    Loads demographics from demographics.xls or demographics.txt.
    Normalizes columns to: subject_id, Age, Sex, label
    Prints what it found so you can verify.
    """
    xls_path = os.path.join(data_dir, "demographics.xls")
    txt_path = os.path.join(data_dir, "demographics.txt")

    if os.path.exists(xls_path):
        meta = pd.read_excel(xls_path)
    elif os.path.exists(txt_path):
        # Most PhysioNet text tables are tab separated
        meta = pd.read_csv(txt_path, sep=r"\t", engine="python")
    else:
        raise FileNotFoundError("Neither demographics.xls nor demographics.txt found in 'data'.")

    # Lowercase + strip column names
    meta.columns = [c.strip().lower() for c in meta.columns]

    # Try to identify the subject column
    # Common names: "subject", "id", "code", "name"
    subject_col = None
    for cand in ["subject", "subject_id", "id", "code", "name"]:
        if cand in meta.columns:
            subject_col = cand
            break
    if subject_col is None:
        raise KeyError(f"Could not find a subject column in demographics. Columns: {meta.columns.tolist()}")

    # Try to identify sex and age
    sex_col = None
    for cand in ["sex", "gender"]:
        if cand in meta.columns:
            sex_col = cand
            break

    age_col = None
    for cand in ["age", "years", "age_years"]:
        if cand in meta.columns:
            age_col = cand
            break

    # Try to identify group/label column (control/patient)
    label_col = None
    for cand in ["group", "label", "diagnosis", "status", "cohort"]:
        if cand in meta.columns:
            label_col = cand
            break

    # Build normalized dataframe
    out = pd.DataFrame()
    out["subject_id"] = meta[subject_col].astype(str).str.strip()

    if age_col:
        out["Age"] = pd.to_numeric(meta[age_col], errors="coerce")
    else:
        out["Age"] = pd.NA

    if sex_col:
        out["Sex"] = meta[sex_col].astype(str).str.strip()
    else:
        out["Sex"] = pd.NA

    if label_col:
        lab = meta[label_col].astype(str).str.lower().str.strip()
        # Normalize to {"control","patient"}
        lab = lab.replace({
            "co": "control", "control": "control", "ctrl": "control",
            "pt": "patient", "patient": "patient", "parkinson": "patient", "pd": "patient"
        })
        out["label_meta"] = lab
    else:
        out["label_meta"] = pd.NA

    print("\n[DEBUG] Demographics columns normalized to: ", out.columns.tolist())
    print("[DEBUG] First 5 rows of demographics:")
    print(out.head())

    return out

def parse_label_from_filename(subject_id: str) -> str:
    """Infer label from subject_id pattern, e.g., GaCo01 -> control, GaPa02 -> patient"""
    sid = subject_id.lower()
    if "co" in sid:
        return "control"
    if "pt" in sid or "pa" in sid:
        return "patient"
    return pd.NA

def main():
    # Gather all gait txt files (Ga*.txt covers GaCo.., GaPa..)
    files = glob.glob(os.path.join(DATA_DIR, "Ga*.txt"))
    if not files:
        raise FileNotFoundError("No Ga*.txt files found in 'data'. Make sure you put the txt files there.")

    records = []
    for f in sorted(files):
        name = os.path.basename(f)[:-4]  # drop .txt
        # Example: GaCo03_01 -> subject_id="GaCo03", trial="01"
        m = re.match(r"(?P<sid>^[A-Za-z]{2}[A-Za-z]{2}\d{2})_(?P<trial>\d{2})$", name)
        if m:
            subject_id = m.group("sid")
            trial = m.group("trial")
        else:
            # Fallback: split on last underscore
            parts = name.split("_")
            subject_id = parts[0]
            trial = parts[1] if len(parts) > 1 else ""
        label_guess = parse_label_from_filename(subject_id)

        # Read the 19-column format
        df = pd.read_csv(f, sep=r"\t", header=None, engine="python", comment="#")
        # Assign names exactly as per format.txt
        df.columns = [
            "Time",
            "L1","L2","L3","L4","L5","L6","L7","L8",
            "R1","R2","R3","R4","R5","R6","R7","R8",
            "Total_Left","Total_Right"
        ]

        # Build long-form rows for left/right total force
        for foot, col in (("left", "Total_Left"), ("right", "Total_Right")):
            rec = pd.DataFrame({
                "subject_id": subject_id,
                "trial": trial,
                "time": df["Time"],
                "value": df[col],
                "foot": foot,
                "label_file": label_guess,  # from filename
            })
            records.append(rec)

    df_all = pd.concat(records, ignore_index=True)

    # Load demographics and merge
    demo = load_demographics(DATA_DIR)
    merged = df_all.merge(demo, how="left", on="subject_id")

    # Final label preference: demographics label if available, else filename label
    merged["label"] = merged["label_meta"].fillna(merged["label_file"])
    merged.drop(columns=["label_meta", "label_file"], inplace=True)

    # Keep tidy column order
    merged = merged[["subject_id", "trial", "time", "value", "foot", "label", "Age", "Sex"]]

    # Report unmatched subjects (if any)
    missing = merged["Age"].isna() & merged["Sex"].isna()
    if missing.any():
        print("\n[WARN] Some subjects didn’t match demographics (showing up to 10):")
        print(merged.loc[missing, "subject_id"].drop_duplicates().head(10).tolist())

    out_path = os.path.join(DATA_DIR, "gait_dataset.csv")
    merged.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")
    print("Shape:", merged.shape)

if __name__ == "__main__":
    main()
