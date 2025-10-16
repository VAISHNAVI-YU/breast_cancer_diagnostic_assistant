# 🧠 Breast Cancer Diagnostic AI System  
### An AI-Powered Clinical Decision Support System for Radiologists and Oncologists  

---

## 📋 Project Overview  

This project aims to assist **radiologists and oncologists** in making faster, data-driven, and accurate diagnostic decisions for **breast cancer** patients by integrating data from multiple sources such as:  

- 🧬 **Genomic & clinical data** (structured)  
- 📄 **Pathology and radiology reports** (unstructured text)  
- 🩸 **Molecular biomarkers** (ER, PR, HER2 receptor status)  

It fuses these multimodal sources to build a **diagnostic and prognostic assistant** that can:  
✅ Extract entities from clinical text reports using **NLP**,  
✅ Integrate with structured lab/clinical data,  
✅ Detect **cross-modal anomalies** (inconsistent findings),  
✅ Provide **patient-specific prognosis** (qualitative medical reasoning), and  
✅ Display all findings on a clean, real-time **dashboard** using Streamlit.  

---

## 🎯 Project Objectives  

1. **Entity Extraction (NLP)**  
   Use Natural Language Processing (NLP) to extract medical entities such as:
   - Tumor size  
   - Lymph node involvement  
   - Receptor status (ER/PR/HER2)  
   - AJCC staging  

2. **Data Fusion**  
   Combine structured (lab values, clinical data) and unstructured (pathology reports) sources into unified patient profiles.  

3. **Diagnostic Reasoning Engine**  
   Compare patient data with a curated knowledge base (clinical criteria) to rank likely diagnoses.  

4. **Cross-Modal Anomaly Detection**  
   Identify inconsistencies between structured and unstructured sources (e.g., ER positive in report but ER negative in genomic data).  

5. **Patient-Specific Prognosis**  
   Predict and interpret prognosis using ML-based survival models, providing clinician-style insights rather than raw probabilities.  

6. **Unified Dashboard**  
   Present all results interactively — including uploads, AI results, anomalies, and prognosis — through a Streamlit-based interface.  

---

## 🧩 Dataset Sources  

| Dataset | Description | Source |
|----------|--------------|--------|
| **TCGA-BRCA (Clinical)** | Patient demographics, AJCC staging, receptor status | [Kaggle: TCGA-BRCA Clinical Data](https://www.kaggle.com/datasets) |
| **TCIA_TCGA-BRCA** | Pathology & genomic metadata (JSON/CSV) | The Cancer Imaging Archive |
| **Simulated Text Reports** | Pathology-style unstructured reports generated for NLP training | Custom script |

💡 You can use small, sample subsets from TCGA-BRCA for easier testing.

---

## ⚙️ Project Architecture  

breast_cancer_diagnostic_assistant/
│
├── data/
│ ├── clinical.project-tcga-brca.json
│ ├── tcga_brca_clinical_with_reports.csv
│ ├── tcga_brca_with_anomalies_refined.csv
│
├── models/
│ ├── er_predictor.pkl
│ ├── tfidf_vectorizer.pkl
│ ├── prognosis_predictor.pkl
│
├── src/
│ ├── parse_json_to_csv.py # Converts TCGA JSON to CSV
│ ├── nlp_extract.py # Extracts entities from pathology text
│ ├── train_ml_model.py # Trains ER/PR/HER2 classifiers
│ ├── anomaly_detection.py # Cross-modal consistency check
│ ├── train_prognosis_model.py # ML model for patient prognosis
│ ├── dashboard.py # Streamlit dashboard (main app)
│
├── README.md
└── requirements.txt


---

## 🧠 Technologies Used  

| Category | Tools / Libraries |
|-----------|-------------------|
| **Programming** | Python 3.10+ |
| **Data Handling** | Pandas, NumPy |
| **NLP** | spaCy, Scikit-learn (TF-IDF, Logistic Regression) |
| **Machine Learning** | RandomForestClassifier, GradientBoostingClassifier |
| **Visualization** | Matplotlib, Altair, Plotly |
| **Web Interface** | Streamlit |
| **PDF/Text Parsing** | PyMuPDF (`fitz`) |

---

## 🧬 Model Training Overview  

### 1️⃣ **Entity Extraction (NLP)**
- Vectorized medical text using TF-IDF.
- Trained an ML model (e.g., Logistic Regression) to classify ER/PR/HER2 status from reports.

### 2️⃣ **Anomaly Detection**
- Compared structured receptor statuses with NLP-extracted ones.
- Flagged mismatches and contradictory findings across modalities.

### 3️⃣ **Prognosis Model**
- Features: `age`, `AJCC stage`, `lymph_nodes_positive`
- Target: `vital_status` (alive/dead)
- Model: Gradient Boosting Classifier  
- Output: Survival likelihood → qualitative prognosis (“Favorable”, “Moderate”, “Critical”)

---

## 🩺 Streamlit Dashboard Features  

**Upload Section**
- Upload real clinical report (TXT/PDF)
- Real-time NLP + ML prediction of receptor status

**Patient View**
- Displays full clinical details per patient  
- Structured + NLP receptor comparison  
- Cross-modal anomaly alerts  
- Patient-specific qualitative prognosis  
  - Personalized insights  
  - Clinical explanation  
  - Follow-up recommendations  

**Summary Dashboard**
- Global stats (anomaly rates, ER distribution)  
- Interactive Altair charts  
- Highlight mismatches between structured and NLP data  

---

## 💻 How to Run Locally  

### 🔹 1. Clone the repository
```bash
git clone https://github.com/VAISHNAVI-YU/breast_cancer_diagnostic_assistant.git
cd breast_cancer_diagnostic_assistant

2. Create virtual environment
python -m venv venv
venv\Scripts\activate

3. Install dependencies
pip install -r requirements.txt

4. Run the Streamlit dashboard
streamlit run src/dashboard.py

