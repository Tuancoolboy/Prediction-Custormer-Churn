import os
import requests
import streamlit as st

st.title("Telco customer churn")
st.caption("Dự đoán trên dữ liệu snapshot IBM Telco; kết quả không đo hiệu quả giữ chân khách hàng.")
api_url = os.getenv("API_URL", "http://127.0.0.1:8000")
with st.form("customer"):
    tenure = st.number_input("Tenure (months)", 0, 120, 12)
    monthly = st.number_input("Monthly charges", 0.0, 1000.0, 70.0)
    total = st.number_input("Total charges", 0.0, 100000.0, 840.0)
    senior = st.selectbox("Senior citizen", [0, 1])
    gender = st.selectbox("Gender", ["Male", "Female"])
    partner = st.selectbox("Partner", ["No", "Yes"])
    dependents = st.selectbox("Dependents", ["No", "Yes"])
    phone = st.selectbox("Phone service", ["Yes", "No"])
    lines = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
    internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
    services = {}
    for label, key in [("Online security", "OnlineSecurity"), ("Online backup", "OnlineBackup"),
                       ("Device protection", "DeviceProtection"), ("Tech support", "TechSupport"),
                       ("Streaming TV", "StreamingTV"), ("Streaming movies", "StreamingMovies")]:
        services[key] = st.selectbox(label, ["No", "Yes", "No internet service"])
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless billing", ["Yes", "No"])
    payment = st.selectbox("Payment method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
    submitted = st.form_submit_button("Predict")
if submitted:
    payload = {"tenure": tenure, "MonthlyCharges": monthly, "TotalCharges": total,
               "SeniorCitizen": senior, "gender": gender, "Partner": partner, "Dependents": dependents,
               "PhoneService": phone, "MultipleLines": lines, "InternetService": internet,
               "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment, **services}
    try:
        response = requests.post(f"{api_url}/predict", json=payload, timeout=10)
        response.raise_for_status()
        result = response.json()
        st.metric("Churn probability", f"{result['churn_probability']:.1%}")
        st.write(f"Prediction: {result['prediction']} · Threshold: {result['threshold']:.2f} · Model version: {result['model_version']}")
    except requests.RequestException as exc:
        st.error(f"API request failed: {exc}")
