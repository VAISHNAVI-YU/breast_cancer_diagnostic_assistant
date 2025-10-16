import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
import joblib
import os

# --------------------------------------------------
# 1️⃣ Load Clinical + ML data
# --------------------------------------------------
df = pd.read_csv("data/tcga_brca_with_ml.csv")

print("Original rows:", len(df))

# --------------------------------------------------
# 2️⃣ Handle Missing Values Gracefully
# --------------------------------------------------
# Fill missing vital status with "Alive" (assume not dead unless specified)
df["vital_status"] = df["vital_status"].fillna("Alive")

# Fill missing age, stage, lymph node data with defaults or averages
df["age_years"] = df["age_years"].fillna(df["age_years"].mean())
df["lymph_nodes_positive"] = pd.to_numeric(df["lymph_nodes_positive"], errors="coerce").fillna(0)
df["ajcc_stage"] = df["ajcc_stage"].fillna("Stage II")  # reasonable middle stage

# --------------------------------------------------
# 3️⃣ Encode Target (Alive=0, Dead=1)
# --------------------------------------------------
df["vital_label"] = df["vital_status"].apply(lambda x: 1 if str(x).lower().startswith("dead") else 0)

# --------------------------------------------------
# 4️⃣ Map AJCC Stage to Numeric
# --------------------------------------------------
stage_map = {
    "Stage I": 1, "Stage IA": 1.1, "Stage IB": 1.2,
    "Stage II": 2, "Stage IIA": 2.1, "Stage IIB": 2.2,
    "Stage III": 3, "Stage IIIA": 3.1, "Stage IIIB": 3.2, "Stage IIIC": 3.3,
    "Stage IV": 4
}
df["stage_num"] = df["ajcc_stage"].map(stage_map).fillna(2.0)

# --------------------------------------------------
# 5️⃣ Select Features
# --------------------------------------------------
features = ["age_years", "stage_num", "lymph_nodes_positive"]
X = df[features]
y = df["vital_label"]

print("Filtered rows used for training:", len(X))

if len(X) == 0:
    raise ValueError("❌ No data available after filtering. Check your CSV file or stage mappings.")

# --------------------------------------------------
# 6️⃣ Train-Test Split
# --------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --------------------------------------------------
# 7️⃣ Train Gradient Boosting Model
# --------------------------------------------------
model = GradientBoostingClassifier(
    n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42
)
model.fit(X_train, y_train)

# --------------------------------------------------
# 8️⃣ Evaluate Model
# --------------------------------------------------
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print("\n✅ Prognosis Model Trained Successfully!")
print("Accuracy:", round(accuracy_score(y_test, y_pred), 3))
print("ROC-AUC:", round(roc_auc_score(y_test, y_proba), 3))
print(classification_report(y_test, y_pred))

# --------------------------------------------------
# 9️⃣ Save Model
# --------------------------------------------------
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/prognosis_predictor.pkl")

print("\n✅ Model saved as models/prognosis_predictor.pkl")
