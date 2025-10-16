import pandas as pd
import re

# Load your dataset
df = pd.read_csv("data/tcga_brca_clinical_with_nlp.csv")

# Helper functions
def normalize_status(value):
    if pd.isna(value):
        return None
    value = str(value).strip().lower()
    # Normalize variants
    if "pos" in value:
        return "positive"
    elif "neg" in value:
        return "negative"
    elif "unk" in value or "not" in value or "equivocal" in value:
        return None
    return value

def normalize_stage(value):
    if pd.isna(value):
        return None
    # Extract stage part (like IIA, IIIB, etc.)
    match = re.search(r"(stage\s*)?([ivx]+[abc]*)", str(value), re.I)
    if match:
        return match.group(2).upper()
    return None

# Clean structured and extracted data
df["er_struct"] = df["er_status"].apply(normalize_status)
df["pr_struct"] = df["pr_status"].apply(normalize_status)
df["her2_struct"] = df["her2_status"].apply(normalize_status)
df["stage_struct"] = df["ajcc_stage"].apply(normalize_stage)

df["er_nlp"] = df["extracted_er"].apply(normalize_status)
df["pr_nlp"] = df["extracted_pr"].apply(normalize_status)
df["her2_nlp"] = df["extracted_her2"].apply(normalize_status)
df["stage_nlp"] = df["extracted_stage"].apply(normalize_stage)

# Detect meaningful anomalies
anomalies = []
for _, row in df.iterrows():
    notes = []

    # Compare only if both sides are valid
    if row["er_struct"] and row["er_nlp"] and row["er_struct"] != row["er_nlp"]:
        notes.append(f"ER mismatch ({row['er_struct']} vs {row['er_nlp']})")

    if row["pr_struct"] and row["pr_nlp"] and row["pr_struct"] != row["pr_nlp"]:
        notes.append(f"PR mismatch ({row['pr_struct']} vs {row['pr_nlp']})")

    if row["her2_struct"] and row["her2_nlp"] and row["her2_struct"] != row["her2_nlp"]:
        notes.append(f"HER2 mismatch ({row['her2_struct']} vs {row['her2_nlp']})")

    if row["stage_struct"] and row["stage_nlp"] and row["stage_struct"] != row["stage_nlp"]:
        notes.append(f"Stage mismatch ({row['stage_struct']} vs {row['stage_nlp']})")

    anomalies.append({
        "patient_id": row["patient_id"],
        "anomaly_count": len(notes),
        "anomaly_notes": "; ".join(notes) if notes else "None"
    })

anom_df = pd.DataFrame(anomalies)
merged = pd.merge(df, anom_df, on="patient_id", how="left")

# Save results
merged.to_csv("data/tcga_brca_with_anomalies_refined.csv", index=False)

print("✅ Refined anomaly detection completed!")
print(f"Total patients processed: {len(merged)}")
print(f"Patients with anomalies: {sum(merged['anomaly_count'] > 0)}")
print("Results saved to data/tcga_brca_with_anomalies_refined.csv")
