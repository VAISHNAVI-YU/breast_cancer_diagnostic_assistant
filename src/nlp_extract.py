import re
import pandas as pd
import joblib

# --------------------------------------------------
# 1️⃣ Load the dataset generated from parse_json_to_csv.py
# --------------------------------------------------
df = pd.read_csv("data/tcga_brca_clinical_with_reports.csv")

# --------------------------------------------------
# 2️⃣ Define regex patterns for NLP entity extraction
# --------------------------------------------------
pattern_er = re.compile(r"ER\s+(positive|negative|unknown)", re.I)
pattern_pr = re.compile(r"PR\s+(positive|negative|unknown)", re.I)
pattern_her2 = re.compile(r"HER2\s+(positive|negative|unknown)", re.I)
pattern_stage = re.compile(r"stage\s+([A-Z0-9]+)", re.I)
pattern_tnm = re.compile(r"\((T[0-9a-zA-Z]+),\s*(N[0-9a-zA-Z]+)\)", re.I)

records = []

for _, row in df.iterrows():
    text = row["pathology_report"]

    er = pattern_er.search(text)
    pr = pattern_pr.search(text)
    her2 = pattern_her2.search(text)
    stage = pattern_stage.search(text)
    tnm = pattern_tnm.search(text)

    records.append({
        "patient_id": row["patient_id"],
        "extracted_er": er.group(1).capitalize() if er else None,
        "extracted_pr": pr.group(1).capitalize() if pr else None,
        "extracted_her2": her2.group(1).capitalize() if her2 else None,
        "extracted_stage": stage.group(1).upper() if stage else None,
        "extracted_T": tnm.group(1).upper() if tnm else None,
        "extracted_N": tnm.group(2).upper() if tnm else None
    })

# --------------------------------------------------
# 3️⃣ Merge extracted entities with main structured data
# --------------------------------------------------
entities = pd.DataFrame(records)
merged = pd.merge(df, entities, on="patient_id", how="left")

# --------------------------------------------------
# 4️⃣ Load ML model and vectorizer for AI-based prediction
# --------------------------------------------------
try:
    model = joblib.load("models/er_predictor.pkl")
    vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
    print("✅ Loaded trained ML model and vectorizer successfully.")
except Exception as e:
    print("⚠️ Could not load ML model. Run train_models.py first.")
    model = None

# --------------------------------------------------
# 5️⃣ Use ML model to predict ER status from pathology text
# --------------------------------------------------
if model is not None:
    print("🔍 Running ML predictions for ER status...")
    X_vec = vectorizer.transform(merged["pathology_report"])
    merged["ml_pred_er"] = model.predict(X_vec)
    merged["ml_pred_er"] = merged["ml_pred_er"].map({1: "Positive", 0: "Negative"})
else:
    merged["ml_pred_er"] = "N/A"

# --------------------------------------------------
# 6️⃣ Save the fused dataset (Structured + NLP + ML)
# --------------------------------------------------
merged.to_csv("data/tcga_brca_with_ml.csv", index=False)

print("✅ NLP extraction + ML integration complete!")
print(f"Total patients processed: {len(merged)}")
print("Results saved to: data/tcga_brca_with_ml.csv")
