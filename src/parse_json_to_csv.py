import json
import pandas as pd
import random
from pathlib import Path

# ---------------------------
# 1️⃣ Load TCGA-BRCA JSON file
# ---------------------------
json_path = Path("data/clinical.project-tcga-brca.2025-10-16.json")
with open(json_path, "r") as f:
    data = json.load(f)

records = []
for case in data:
    patient_id = case.get("submitter_id")
    diag = case.get("diagnoses", [{}])[0]
    demo = case.get("demographic", {})
    followups = case.get("follow_ups", [])

    # Extract receptor statuses if available
    er, pr, her2 = None, None, None
    for fup in followups:
        for mt in fup.get("molecular_tests", []):
            gene = mt.get("gene_symbol", "").upper()
            result = mt.get("test_result", "").capitalize()
            if "ESR1" in gene or gene == "ER":
                er = result
            elif "PGR" in gene or "PR" in gene:
                pr = result
            elif "ERBB2" in gene or "HER2" in gene:
                her2 = result

    record = {
        "patient_id": patient_id,
        "age_years": round(diag.get("age_at_diagnosis", 0)/365.25, 1) if diag.get("age_at_diagnosis") else None,
        "ajcc_stage": diag.get("ajcc_pathologic_stage"),
        "ajcc_T": diag.get("ajcc_pathologic_t"),
        "ajcc_N": diag.get("ajcc_pathologic_n"),
        "ajcc_M": diag.get("ajcc_pathologic_m"),
        "primary_diagnosis": diag.get("primary_diagnosis"),
        "lymph_nodes_positive": diag.get("lymph_nodes_positive"),
        "er_status": er,
        "pr_status": pr,
        "her2_status": her2,
        "vital_status": demo.get("vital_status"),
        "race": demo.get("race"),
        "gender": demo.get("gender"),
    }
    records.append(record)

df = pd.DataFrame(records)

# ---------------------------
# 2️⃣ Controlled Noise Injection (Option B)
# ---------------------------
def simulate_report(row):
    """Generate pathology-style report with small random mismatches (~5%)"""

    def maybe_flip(status):
        """Flip receptor status 5% of the time"""
        if pd.isna(status) or status is None:
            return "Unknown"
        if random.random() < 0.05:  # 5% chance to flip
            return "Negative" if str(status).lower().startswith("pos") else "Positive"
        return status

    er_sim = maybe_flip(row["er_status"])
    pr_sim = maybe_flip(row["pr_status"])
    her2_sim = maybe_flip(row["her2_status"])

    # Slight random variation in stage (3% of the time)
    stage = row["ajcc_stage"]
    if pd.notna(stage) and random.random() < 0.03:
        if "IIA" in str(stage):
            stage = "Stage IIB"
        elif "IIB" in str(stage):
            stage = "Stage IIA"

    return (
        f"Patient {row['patient_id']} with {row['primary_diagnosis']} "
        f"showed AJCC stage {stage} ({row['ajcc_T']}, {row['ajcc_N']}). "
        f"ER {er_sim or 'Unknown'}, PR {pr_sim or 'Unknown'}, HER2 {her2_sim or 'Unknown'}."
    )

# ---------------------------
# 3️⃣ Generate Pathology Reports
# ---------------------------
df["pathology_report"] = df.apply(simulate_report, axis=1)

# ---------------------------
# 4️⃣ Save Final CSV
# ---------------------------
output_path = Path("data/tcga_brca_clinical_with_reports.csv")
df.to_csv(output_path, index=False)

print(f"✅ Data parsed and simulated successfully!")
print(f"Patients processed: {len(df)}")
print(f"Saved to: {output_path}")
