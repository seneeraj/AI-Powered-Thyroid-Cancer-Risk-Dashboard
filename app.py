import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import matplotlib.pyplot as plt
import joblib

# -----------------------------
# SAFE SHAP IMPORT (OPTIONAL)
# -----------------------------
try:
    import shap
    SHAP_AVAILABLE = True
except Exception:
    SHAP_AVAILABLE = False

# -----------------------------
# LOAD MODEL (SAFE)
# -----------------------------
@st.cache_resource
def load_model():
    return joblib.load("models/model.pkl")

model = load_model()

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(page_title="Thyroid Cancer AI", layout="wide")

# -----------------------------
# HEADER
# -----------------------------
st.title("🧬 AI-Powered Thyroid Cancer Risk Dashboard")
st.markdown("### Clinical Decision Support System with Explainable AI")

# -----------------------------
# SIDEBAR INPUT
# -----------------------------
st.sidebar.header("🧾 Patient Clinical Data")

age = st.sidebar.slider("Age", 10, 100, 30)
gender = st.sidebar.selectbox("Gender", ["Male", "Female"])

tsh = st.sidebar.number_input("TSH Level", 0.0, 10.0, 2.0)
t3 = st.sidebar.number_input("T3 Level", 0.0, 5.0, 1.5)
t4 = st.sidebar.number_input("T4 Level", 0.0, 20.0, 8.0)

nodule = st.sidebar.number_input("Nodule Size", 0.0, 10.0, 2.0)

radiation = st.sidebar.selectbox("Radiation Exposure", ["No", "Yes"])
family = st.sidebar.selectbox("Family History", ["No", "Yes"])
smoking = st.sidebar.selectbox("Smoking", ["No", "Yes"])
obesity = st.sidebar.selectbox("Obesity", ["No", "Yes"])
diabetes = st.sidebar.selectbox("Diabetes", ["No", "Yes"])
iodine = st.sidebar.selectbox("Iodine Deficiency", ["No", "Yes"])

# -----------------------------
# ENCODING
# -----------------------------
gender = 0 if gender == "Male" else 1
radiation = 1 if radiation == "Yes" else 0
family = 1 if family == "Yes" else 0
smoking = 1 if smoking == "Yes" else 0
obesity = 1 if obesity == "Yes" else 0
diabetes = 1 if diabetes == "Yes" else 0
iodine = 1 if iodine == "Yes" else 0

# -----------------------------
# MAIN LAYOUT
# -----------------------------
col1, col2 = st.columns(2)

# -----------------------------
# PREDICTION SECTION
# -----------------------------
with col1:
    st.subheader("🔍 Prediction Result")

    if st.button("🚀 Predict Cancer Risk"):

        data = np.array([[
            age, gender,
            tsh, t3, t4,
            nodule,
            radiation,
            family,
            smoking,
            obesity,
            diabetes,
            iodine
        ]])

        # Prediction
        pred = model.predict(data)[0]
        prob = model.predict_proba(data)[0][1]

        if pred == 1:
            st.error(f"⚠️ High Cancer Risk\nProbability: {prob:.2f}")
        else:
            st.success(f"✅ Low Cancer Risk\nProbability: {1 - prob:.2f}")

        # Risk Chart
        fig = px.pie(
            values=[prob, 1 - prob],
            names=["Malignant", "Benign"],
            title="Risk Distribution"
        )
        st.plotly_chart(fig, use_container_width=True)

# -----------------------------
# EXPLAINABILITY SECTION
# -----------------------------
with col2:
    st.subheader("🧠 Model Explainability")

    input_df = pd.DataFrame([[
        age, gender,
        tsh, t3, t4,
        nodule,
        radiation,
        family,
        smoking,
        obesity,
        diabetes,
        iodine
    ]], columns=[
        'Age', 'Gender',
        'TSH_Level', 'T3_Level', 'T4_Level',
        'Nodule_Size',
        'Radiation_Exposure',
        'Family_History',
        'Smoking',
        'Obesity',
        'Diabetes',
        'Iodine_Deficiency'
    ])

    # -----------------------------
    # SHAP (SAFE EXECUTION)
    # -----------------------------
    if SHAP_AVAILABLE:
        try:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(input_df)

            fig, ax = plt.subplots()

            shap.plots.waterfall(
                shap.Explanation(
                    values=shap_values[0],
                    base_values=0,
                    data=input_df.iloc[0],
                    feature_names=input_df.columns.tolist()
                ),
                show=False
            )

            st.pyplot(fig)

        except Exception:
            st.warning("⚠️ SHAP not supported in this environment.")
    else:
        st.info("ℹ️ SHAP not installed. Showing feature importance instead.")

# -----------------------------
# FEATURE IMPORTANCE (ALWAYS WORKS)
# -----------------------------
st.subheader("📊 Feature Importance")

importance = model.feature_importances_

feature_names = [
    'Age', 'Gender', 'TSH', 'T3', 'T4',
    'Nodule', 'Radiation', 'Family',
    'Smoking', 'Obesity', 'Diabetes', 'Iodine'
]

imp_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importance
})

fig_bar = px.bar(
    imp_df,
    x='Feature',
    y='Importance',
    title="Model Feature Importance"
)

st.plotly_chart(fig_bar, use_container_width=True)

# -----------------------------
# FOOTER
# -----------------------------
st.markdown("---")
st.markdown("⚡ Built with AI for Early Cancer Detection | Streamlit + XGBoost")
