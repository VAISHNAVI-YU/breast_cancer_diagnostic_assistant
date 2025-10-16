import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

# --------------------------------------------------
# 1️⃣ Load Data
# --------------------------------------------------
df = pd.read_csv("data/tcga_brca_clinical_with_reports.csv")

# Drop missing labels
df = df.dropna(subset=["er_status", "pathology_report"])

# Convert target to binary (Positive = 1, Negative = 0)
df["er_label"] = df["er_status"].apply(lambda x: 1 if str(x).lower().startswith("pos") else 0)

# --------------------------------------------------
# 2️⃣ TF-IDF Vectorization
# --------------------------------------------------
vectorizer = TfidfVectorizer(max_features=2000, ngram_range=(1, 2))
X = vectorizer.fit_transform(df["pathology_report"])
y = df["er_label"]

# --------------------------------------------------
# 3️⃣ Train-Test Split
# --------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --------------------------------------------------
# 4️⃣ Train ML Model
# --------------------------------------------------
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# --------------------------------------------------
# 5️⃣ Evaluate
# --------------------------------------------------
y_pred = model.predict(X_test)
print("✅ ER Status Prediction Model")
print("Accuracy:", round(accuracy_score(y_test, y_pred), 3))
print(classification_report(y_test, y_pred))

# --------------------------------------------------
# 6️⃣ Save Model + Vectorizer
# --------------------------------------------------
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/er_predictor.pkl")
joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")

print("\n✅ Model and vectorizer saved successfully in /models/")
