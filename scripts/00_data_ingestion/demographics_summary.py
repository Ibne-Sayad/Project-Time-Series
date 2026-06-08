# === demographics_summary_fixed.py (visual report enabled) ===
import pandas as pd
import os
from pathlib import Path
import matplotlib.pyplot as plt
from datetime import datetime
import html

# -----------------------------
# Locate demographics file
# -----------------------------
possible_paths = [
    Path("data/demographics.xls"),
    Path("data/demographics.xlsx"),
    Path("data/metadata/demographics.xls"),
    Path("data/metadata/demographics.xlsx"),
]

demo_path = next((p for p in possible_paths if p.exists()), None)
if demo_path is None:
    raise FileNotFoundError("❌ demographics file not found in data/ or data/metadata/. Please check the file path.")

print(f"✅ Found demographics file at: {demo_path}")

# -----------------------------
# Read demographics file
# -----------------------------
if demo_path.suffix in [".xls", ".xlsx"]:
    df = pd.read_excel(demo_path, engine="openpyxl" if demo_path.suffix == ".xlsx" else None)
else:
    df = pd.read_csv(demo_path, sep=None, engine="python")

# -----------------------------
# Normalize / detect columns
# -----------------------------
df.columns = df.columns.str.strip().str.lower()

# Try to detect likely column names
subject_col = None
for c in df.columns:
    if "subject" in c or c == "id" or "subj" in c:
        subject_col = c
        break

label_col = None
for c in df.columns:
    if "group" in c or "status" in c or "label" in c:
        label_col = c
        break

age_col = None
for c in df.columns:
    if "age" in c:
        age_col = c
        break

sex_col = None
for c in df.columns:
    if "sex" in c or "gender" in c:
        sex_col = c
        break

# --- Handle missing columns gracefully ---
if subject_col is None:
    print("⚠️ No subject ID column found — using row index instead.")
    df["subject_id"] = df.index.astype(str)
else:
    df = df.rename(columns={subject_col: "subject_id"})

if label_col:
    df = df.rename(columns={label_col: "label"})
else:
    raise KeyError("❌ Could not find a label/group/status column in demographics file.")

if age_col:
    df = df.rename(columns={age_col: "age"})
else:
    print("⚠️ No 'age' column found — skipping age plots/stats.")

if sex_col:
    df = df.rename(columns={sex_col: "sex"})
else:
    print("⚠️ No 'sex/gender' column found — skipping gender plots/stats.")

# Keep only existing relevant columns
keep_cols = [c for c in ["subject_id", "label", "age", "sex"] if c in df.columns]
df = df[keep_cols].drop_duplicates(subset=["subject_id"])

# Normalize labels to canonical PD / CO (also accept patient/control)
df["label"] = (
    df["label"]
    .astype(str)
    .str.strip()
    .str.upper()
    .replace({
        "PATIENT": "PD", "P": "PD", "PD": "PD",
        "CONTROL": "CO", "C": "CO", "CO": "CO"
    })
)

# Normalize sex to M/F where possible
if "sex" in df.columns:
    df["sex"] = df["sex"].astype(str).str.strip().str.upper().map(
        lambda x: "M" if x.startswith("M") else ("F" if x.startswith("F") else x)
    )

# -----------------------------
# Compute statistics
# -----------------------------
n_subjects = len(df)
label_counts = df["label"].value_counts()

# Patients/Controls in either coding
patients_n = int(label_counts.get("PD", 0) + label_counts.get("PATIENT", 0))
controls_n = int(label_counts.get("CO", 0) + label_counts.get("CONTROL", 0))

if "age" in df.columns:
    # ensure numeric age
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    mean_age = round(df["age"].mean(), 2)
    std_age = round(df["age"].std(ddof=1), 2)
else:
    mean_age = std_age = None

if "sex" in df.columns:
    male_count = int((df["sex"] == "M").sum())
    female_count = int((df["sex"] == "F").sum())
else:
    male_count = female_count = None

# -----------------------------
# Print summary to console
# -----------------------------
print("\n=== Demographics Summary ===")
print(f"Total subjects: {n_subjects}")
print("Label counts:\n", label_counts)

if mean_age is not None:
    print(f"Average age: {mean_age} ± {std_age}")
if male_count is not None:
    print(f"Males: {male_count}, Females: {female_count}")

# -----------------------------
# Save CSV summary
# -----------------------------
os.makedirs("results", exist_ok=True)
summary = {
    "Total Subjects": n_subjects,
    "Patients (PD)": patients_n,
    "Controls (CO)": controls_n,
}
if mean_age is not None:
    summary.update({"Mean Age": mean_age, "Age Std": std_age})
if male_count is not None:
    summary.update({"Males": male_count, "Females": female_count})

summary_df = pd.DataFrame([summary])
csv_path = Path("results/demographics_summary.csv")
summary_df.to_csv(csv_path, index=False)
print(f"\n📁 Saved summary → {csv_path}")

# -----------------------------
# Visualizations
# -----------------------------
fig_paths = []

# Label counts bar
plt.figure(figsize=(6,4))
label_counts.sort_index().plot(kind="bar")
plt.title("Subjects by Label (PD vs CO)")
plt.ylabel("Count")
plt.tight_layout()
p1 = Path("results/fig_label_counts.png")
plt.savefig(p1, dpi=150)
plt.close()
fig_paths.append(p1)

# Gender counts bar (if available)
if male_count is not None:
    plt.figure(figsize=(6,4))
    (
        pd.Series({"Male": male_count, "Female": female_count})
        .sort_index()
        .plot(kind="bar")
    )
    plt.title("Subjects by Gender")
    plt.ylabel("Count")
    plt.tight_layout()
    p2 = Path("results/fig_gender_counts.png")
    plt.savefig(p2, dpi=150)
    plt.close()
    fig_paths.append(p2)

# Age hist by label (if available)
if mean_age is not None:
    plt.figure(figsize=(8,4))
    for k, sub in df.dropna(subset=["age"]).groupby("label"):
        plt.hist(sub["age"], bins=15, alpha=0.6, label=str(k))
    plt.title("Age Distribution by Label")
    plt.xlabel("Age (years)")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    p3 = Path("results/fig_age_hist_by_label.png")
    plt.savefig(p3, dpi=150)
    plt.close()
    fig_paths.append(p3)

    # Boxplot age by label
    plt.figure(figsize=(6,4))
    # prepare data in label order
    groups = [g["age"].dropna().values for _, g in df.groupby("label")]
    labels = [str(k) for k in df["label"].dropna().unique()]
    plt.boxplot(groups, labels=labels, vert=True)
    plt.title("Age by Label")
    plt.ylabel("Age (years)")
    plt.tight_layout()
    p4 = Path("results/fig_age_box_by_label.png")
    plt.savefig(p4, dpi=150)
    plt.close()
    fig_paths.append(p4)

# -----------------------------
# Build a simple HTML report
# -----------------------------
report_path = Path("results/demographics_report.html")

# Convert summary_df to HTML
summary_html = summary_df.to_html(index=False, border=0)

# Escape source path for display
src_file = html.escape(str(demo_path))

imgs_html = "\n".join(
    f'<figure style="margin:0 0 16px;"><img src="{html.escape(str(p))}" '
    f'style="max-width:100%;height:auto;border:1px solid #ddd;border-radius:8px;">'
    f'<figcaption style="font:12px/1.4 sans-serif;color:#555;">{p.name}</figcaption></figure>'
    for p in fig_paths
)

template = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Demographics Report</title>
<style>
  body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; margin: 24px; color: #111; }}
  h1 {{ margin: 0 0 12px; }}
  .meta {{ color:#555; margin-bottom: 16px; }}
  table {{ border-collapse: collapse; margin: 12px 0; }}
  th, td {{ border: 1px solid #eee; padding: 8px 10px; }}
  th {{ background: #f9f9f9; }}
  .section-title {{ margin-top: 24px; }}
</style>
</head>
<body>
  <h1>Demographics Summary</h1>
  <div class="meta">
    Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}<br>
    Source file: {src_file}
  </div>

  <h2 class="section-title">Key Numbers</h2>
  {summary_html}

  <h2 class="section-title">Charts</h2>
  {imgs_html}

  <p style="color:#777;margin-top:24px;">
    Tip: Share this HTML alongside the <code>results/</code> folder so the images resolve.
  </p>
</body>
</html>
"""

report_path.write_text(template, encoding="utf-8")
print(f"📄 HTML report saved → {report_path}")

print("\n✅ Done. Open this in your browser:")
print(f"   {report_path.resolve()}")
