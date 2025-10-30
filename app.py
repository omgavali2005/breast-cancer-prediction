# app/app.py
import streamlit as st
import joblib
import numpy as np

# Load models
try:
    coimbra_model = joblib.load("../models/coimbra_model.pkl")
    coimbra_scaler = joblib.load("../models/coimbra_scaler.pkl")
    symptom_model = joblib.load("../models/symptom_model.pkl")
    symptom_scaler = joblib.load("../models/symptom_scaler.pkl")
except:
    st.error("⚠️ Please run train_model.py first to generate the models.")
    st.stop()

st.title("🩺 Breast Cancer Prediction System")

mode = st.selectbox("Select Prediction Type", ["Symptom-based", "Coimbra-based"])

# ---- SYMPTOM BASED ----
if mode == "Symptom-based":
    st.header("Symptom-based Prediction")

    Pain = st.selectbox("Pain", [0, 1])
    Lump = st.selectbox("Lump", [0, 1])
    Nipple_Discharge = st.selectbox("Nipple Discharge", [0, 1])
    Skin_Change = st.selectbox("Skin Change", [0, 1])
    Swelling = st.selectbox("Swelling", [0, 1])
    Family_History = st.selectbox("Family History", [0, 1])

    if st.button("Predict (Symptom-based)"):
        input_data = np.array([[Pain, Lump, Nipple_Discharge, Skin_Change, Swelling, Family_History]])
        input_scaled = symptom_scaler.transform(input_data)
        pred = symptom_model.predict(input_scaled)[0]

        st.success("🎯 Result: Cancer Detected" if pred == 1 else "✅ Result: No Cancer Detected")

# ---- COIMBRA BASED ----
else:
    st.header("Coimbra Dataset Prediction")

    Age = st.number_input("Age", 10, 100, 45)
    BMI = st.number_input("BMI", 10.0, 50.0, 25.0)
    Glucose = st.number_input("Glucose", 50.0, 200.0, 90.0)
    Insulin = st.number_input("Insulin", 0.0, 50.0, 10.0)
    HOMA = st.number_input("HOMA", 0.0, 10.0, 1.5)
    Leptin = st.number_input("Leptin", 0.0, 100.0, 20.0)
    Adiponectin = st.number_input("Adiponectin", 0.0, 50.0, 10.0)
    Resistin = st.number_input("Resistin", 0.0, 50.0, 5.0)
    MCP_1 = st.number_input("MCP.1", 0.0, 1000.0, 300.0)

    if st.button("Predict (Coimbra-based)"):
        input_data = np.array([[Age, BMI, Glucose, Insulin, HOMA, Leptin, Adiponectin, Resistin, MCP_1]])
        input_scaled = coimbra_scaler.transform(input_data)
        pred = coimbra_model.predict(input_scaled)[0]

        st.success("🎯 Result: Cancer Detected" if pred == 1 else "✅ Result: No Cancer Detected")
