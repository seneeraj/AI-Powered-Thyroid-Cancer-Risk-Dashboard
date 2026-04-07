import streamlit as st
import pandas as pd
import plotly.express as px
import matplotlib.pyplot as plt
import shap

from src.predict import predict
from src.explain import get_shap_values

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
        data = [
            age, gender,
            tsh, t3, t4,
            nodule,
            radiation,
            family,
            smoking,
            obesity,
            diabetes,
            iodine
        ]

        pred, prob = predict(data)
        risk_prob = prob[0][1]

        if pred[0] == 1:
            st.error(f"⚠️ High Cancer Risk\nProbability: {risk_prob:.2f}")
        else:
            st.success(f"✅ Low Cancer Risk\nProbability: {1 - risk_prob:.2f}")

        # Risk Distribution Chart
        fig = px.pie(
            values=[risk_prob, 1 - risk_prob],
            names=["Malignant", "Benign"],
            title="Risk Distribution"
        )
        st.plotly_chart(fig, use_container_width=True)

# -----------------------------
# EXPLAINABILITY SECTION
# -----------------------------
with col2:
    st.subheader("🧠 Model Explainability (SHAP)")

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

    try:
        shap_values = get_shap_values(input_df)

        if shap_values is not None:
            st.success("✅ SHAP Explanation Loaded")

            # Waterfall plot (best for single prediction)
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

        else:
            st.warning("⚠️ SHAP not available due to compatibility issue.")

    except Exception as e:
        st.error(f"SHAP Error: {e}")

# -----------------------------
# FEATURE INSIGHTS
# -----------------------------
st.subheader("📊 Feature Insights")

feature_data = pd.DataFrame({
    'Feature': [
        'TSH', 'T3', 'T4',
        'Nodule Size', 'Radiation',
        'Family History', 'Smoking',
        'Obesity', 'Diabetes', 'Iodine Deficiency'
    ],
    'Value': [
        tsh, t3, t4,
        nodule, radiation,
        family, smoking,
        obesity, diabetes, iodine
    ]
})

fig_bar = px.bar(
    feature_data,
    x='Feature',
    y='Value',
    title="Patient Clinical Features"
)

st.plotly_chart(fig_bar, use_container_width=True)

# -----------------------------
# FOOTER
# -----------------------------
st.markdown("---")
st.markdown("⚡ Built with AI for Early Cancer Detection | Streamlit + XGBoost + SHAP")