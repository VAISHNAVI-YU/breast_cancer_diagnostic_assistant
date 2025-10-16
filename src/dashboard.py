import streamlit as st
import pandas as pd
import altair as alt
import joblib
import fitz  # PyMuPDF for PDF extraction
import numpy as np
from pathlib import Path

# --------------------------------------------------
# 1️⃣ Page Setup
# --------------------------------------------------
st.set_page_config(page_title="Medical Diagnostic AI System", layout="wide")

# --------------------------------------------------
# 2️⃣ Custom CSS (Dark Elegant UI)
# --------------------------------------------------
st.markdown("""
<style>
.main { background-color: #0d1117; color: white; }
.title-card {
    background: linear-gradient(90deg, #6a11cb, #2575fc);
    color: white;
    padding: 2rem;
    border-radius: 15px;
    text-align: center;
    box-shadow: 0px 4px 12px rgba(0,0,0,0.3);
}
.section {
    background-color: #161b22;
    border-radius: 12px;
    padding: 1.5rem;
    margin-top: 1.2rem;
    box-shadow: 0px 2px 8px rgba(0,0,0,0.25);
}
h1, h2, h3, h4, h5 {
    color: white !important;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# 3️⃣ Header
# --------------------------------------------------
st.markdown("""
<div class="title-card">
    <h1>🧠 Medical Diagnostic AI System</h1>
    <p>AI-powered integration of clinical, genomic, and pathology data for diagnostic and prognostic insights</p>
    <p><em>By Team Vaishnavi</em></p>
</div>
""", unsafe_allow_html=True)

st.markdown("### Upload Medical Files for Analysis")

# --------------------------------------------------
# 4️⃣ Helper Functions
# --------------------------------------------------
@st.cache_resource
def load_model():
    try:
        model = joblib.load("models/er_predictor.pkl")
        vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
        return model, vectorizer
    except Exception:
        st.error("⚠️ Model not found. Run train_models.py first.")
        return None, None

def extract_text_from_pdf(uploaded_pdf):
    doc = fitz.open(stream=uploaded_pdf.read(), filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()
    return text.strip()

def analyze_report(text, model, vectorizer):
    if not text.strip():
        st.warning("⚠️ Uploaded file has no readable text.")
        return
    X_vec = vectorizer.transform([text])
    pred = model.predict(X_vec)[0]
    proba = model.predict_proba(X_vec)[0][pred]
    result = "Positive" if pred == 1 else "Negative"
    snippet = text[:600].replace("\n", " ")
    st.success(f"🧠 Predicted ER Status: **{result}**")
    st.progress(float(proba))
    st.caption(f"Confidence: {proba*100:.2f}%")
    st.info(f"Report Preview:\n\n{snippet}...")

# --------------------------------------------------
# 5️⃣ Upload Section
# --------------------------------------------------
col1, col2 = st.columns(2)

with col1:
    st.markdown("#### 📷 Medical Image")
    st.file_uploader("Upload Medical Image (MRI, CT, X-ray, Ultrasound)", type=["jpg","png","jpeg","tif"])

with col2:
    st.markdown("#### 🧾 Clinical Report (Real-Time AI Analysis)")
    uploaded_report = st.file_uploader("Upload Medical Report (TXT or PDF)", type=["txt","pdf"])
    if uploaded_report is not None:
        model, vectorizer = load_model()
        if model is not None:
            st.info("Analyzing uploaded report... Please wait ⏳")
            if uploaded_report.name.lower().endswith(".pdf"):
                text = extract_text_from_pdf(uploaded_report)
            else:
                text = uploaded_report.read().decode("utf-8")
            analyze_report(text, model, vectorizer)

st.divider()

# --------------------------------------------------
# 6️⃣ Load Dataset
# --------------------------------------------------
@st.cache_data
def load_data():
    data_path = Path("data/tcga_brca_with_ml.csv")
    if not data_path.exists():
        st.error("⚠️ Data file missing.")
        st.stop()
    df = pd.read_csv(data_path)
    anomaly_path = Path("data/tcga_brca_with_anomalies_refined.csv")
    if anomaly_path.exists():
        anomalies = pd.read_csv(anomaly_path)[["patient_id","anomaly_count","anomaly_notes"]]
        df = pd.merge(df, anomalies, on="patient_id", how="left")
    else:
        df["anomaly_count"], df["anomaly_notes"] = 0, "None"
    return df

df = load_data()

# --------------------------------------------------
# 7️⃣ Sidebar Controls
# --------------------------------------------------
st.sidebar.header("🔍 Analysis Mode")
mode = st.sidebar.radio("Select View Mode", ["Single Patient View","Summary Dashboard"])

# --------------------------------------------------
# 8️⃣ Load Prognosis Model
# --------------------------------------------------
@st.cache_resource
def load_prognosis_model():
    try:
        return joblib.load("models/prognosis_predictor.pkl")
    except:
        st.error("⚠️ Prognosis model not found. Run train_prognosis_model.py first.")
        return None

model_prog = load_prognosis_model()

# --------------------------------------------------
# 9️⃣ SINGLE PATIENT VIEW
# --------------------------------------------------
if mode == "Single Patient View":
    st.markdown('<div class="section">', unsafe_allow_html=True)
    patient_id = st.selectbox("Select Patient ID", df["patient_id"].unique())
    patient = df[df["patient_id"] == patient_id].iloc[0]

    st.subheader(f"📋 Patient Overview — {patient['patient_id']}")
    c1,c2,c3 = st.columns(3)
    with c1:
        st.write("**Age (years):**", patient["age_years"])
        st.write("**Gender:**", patient["gender"])
        st.write("**Race:**", patient["race"])
    with c2:
        st.write("**Primary Diagnosis:**", patient["primary_diagnosis"])
        st.write("**AJCC Stage:**", patient["ajcc_stage"])
        st.write("**Lymph Nodes Positive:**", patient["lymph_nodes_positive"])
    with c3:
        st.write("**Vital Status:**", patient["vital_status"])
        st.write("**ER (Structured):**", patient["er_status"])
        st.write("**PR (Structured):**", patient["pr_status"])
        st.write("**HER2 (Structured):**", patient["her2_status"])
    st.markdown('</div>', unsafe_allow_html=True)

    # --------------------------------------------------
    # 🧬 PATIENT-SPECIFIC PROGNOSIS (QUALITATIVE)
    # --------------------------------------------------
    if model_prog is not None:
        try:
            age = float(patient["age_years"]) if not pd.isna(patient["age_years"]) else 55.0
            lymph = pd.to_numeric(patient["lymph_nodes_positive"], errors="coerce")
            if pd.isna(lymph): lymph = 0.0

            stage_map = {
                "Stage I":1,"Stage IA":1.1,"Stage IB":1.2,
                "Stage II":2,"Stage IIA":2.1,"Stage IIB":2.2,
                "Stage III":3,"Stage IIIA":3.1,"Stage IIIB":3.2,"Stage IIIC":3.3,
                "Stage IV":4
            }
            stage = stage_map.get(str(patient["ajcc_stage"]),2.0)

            X_new = np.array([[age, stage, lymph]])
            proba = model_prog.predict_proba(X_new)[0][1]
            survival_prob = 1 - proba

            st.markdown('<div class="section">', unsafe_allow_html=True)
            st.subheader("🧠 Patient-Specific Prognosis")
            st.markdown("---")

            if survival_prob > 0.8:
                risk_label, summary_color = "Favorable Prognosis","🟢"
                rec_text = "Early-stage carcinoma with strong recovery potential and low recurrence risk."
                followup_text = "Routine follow-up every 12 months is recommended."
            elif survival_prob > 0.5:
                risk_label, summary_color = "Intermediate Prognosis","🟡"
                rec_text = "Moderate disease progression; manageable with consistent therapy."
                followup_text = "Follow-up every 6 months with regular imaging."
            else:
                risk_label, summary_color = "Critical Prognosis","🔴"
                rec_text = "High-risk features suggesting aggressive tumor or metastasis."
                followup_text = "Aggressive treatment and close follow-up every 3 months required."

            # --- Clinical insights ---
            insights = []
            if "positive" in str(patient["er_status"]).lower() and "positive" in str(patient["pr_status"]).lower():
                insights.append("Strong hormone receptor positivity — good therapy response.")
            else:
                insights.append("Hormone receptor negative — limited response to hormonal therapy.")

            if "positive" in str(patient["her2_status"]).lower():
                insights.append("HER2 amplification — candidate for targeted HER2 therapy.")
            else:
                insights.append("HER2 non-amplified — standard therapy sufficient.")

            if lymph > 3:
                insights.append("Multiple lymph nodes involved — advanced regional spread.")
            elif lymph > 0:
                insights.append("Limited lymph node involvement — moderate spread risk.")
            else:
                insights.append("No lymph node involvement detected.")

            if stage >= 3:
                insights.append("Advanced stage carcinoma — high clinical vigilance required.")
            elif stage <= 2:
                insights.append("Early-stage carcinoma — favorable long-term outcome.")

            # --- Display prognosis ---
            st.markdown(f"### {summary_color} {risk_label}")
            st.write(f"**Summary:** {rec_text}")
            st.write(f"**Follow-up Recommendation:** {followup_text}")
            st.markdown("### 🧬 Clinical Insight")
            for i, note in enumerate(insights,1):
                st.markdown(f"{i}. {note}")

            # --- Bar indicator ---
            st.markdown("### Risk Indicator")
            if survival_prob > 0.8:
                st.progress(0.9)
            elif survival_prob > 0.5:
                st.progress(0.6)
            else:
                st.progress(0.3)

            if pd.isna(patient["lymph_nodes_positive"]):
                st.caption("ℹ️ Lymph node data missing — assumed 0 for prognosis.")

            st.markdown('</div>', unsafe_allow_html=True)

        except Exception as e:
            st.warning(f"Could not compute prognosis: {e}")

    # --------------------------------------------------
    # NLP & ML Results
    # --------------------------------------------------
    st.markdown('<div class="section">', unsafe_allow_html=True)
    st.subheader("🧠 NLP & ML Results")
    c1,c2,c3 = st.columns(3)
    with c1:
        st.write("**NLP Extracted ER:**", patient["extracted_er"])
        st.write("**NLP Extracted PR:**", patient["extracted_pr"])
        st.write("**NLP Extracted HER2:**", patient["extracted_her2"])
    with c2:
        st.write("**ML Predicted ER:**", patient["ml_pred_er"])
        st.write("**Extracted Stage:**", patient["extracted_stage"])
        st.write("**Extracted T/N:**", f"{patient['extracted_T']} / {patient['extracted_N']}")
    with c3:
        if patient["anomaly_count"]>0:
            st.error(f"⚠️ {patient['anomaly_count']} anomalies detected")
            st.write(patient["anomaly_notes"])
        else:
            st.success("✅ No anomalies detected")
    st.markdown('</div>', unsafe_allow_html=True)

    # --------------------------------------------------
    # Pathology Report
    # --------------------------------------------------
    st.markdown('<div class="section">', unsafe_allow_html=True)
    st.subheader("📄 Pathology Report Text")
    st.info(patient["pathology_report"])
    st.markdown('</div>', unsafe_allow_html=True)

# --------------------------------------------------
# 🔢 SUMMARY DASHBOARD
# --------------------------------------------------
else:
    st.markdown('<div class="section">', unsafe_allow_html=True)
    st.subheader("📊 Dataset Summary & AI Insights")

    c1,c2,c3 = st.columns(3)
    with c1: st.metric("Total Patients", len(df))
    with c2: st.metric("Patients with Anomalies", int((df["anomaly_count"]>0).sum()))
    with c3: st.metric("Anomaly Rate (%)", f"{100*(df['anomaly_count']>0).mean():.2f}")

    st.markdown("---")
    chart_data = pd.DataFrame({
        "Type":["Structured ER Positive","Structured ER Negative",
                 "ML ER Positive","ML ER Negative"],
        "Count":[
            (df["er_status"].str.lower()=="positive").sum(),
            (df["er_status"].str.lower()=="negative").sum(),
            (df["ml_pred_er"].str.lower()=="positive").sum(),
            (df["ml_pred_er"].str.lower()=="negative").sum()
        ]
    })
    chart=(alt.Chart(chart_data)
           .mark_bar()
           .encode(x="Type",y="Count",color="Type")
           .properties(width=700,height=400))
    st.altair_chart(chart,use_container_width=True)

    st.markdown("---")
    mismatch_df=df[df["er_status"].str.lower()!=df["ml_pred_er"].str.lower()]
    st.write("### 🔬 ER Status Mismatches")
    if not mismatch_df.empty:
        st.dataframe(mismatch_df[["patient_id","er_status","ml_pred_er","pathology_report"]].head(10))
    else:
        st.success("No mismatches found.")
    st.markdown('</div>', unsafe_allow_html=True)
