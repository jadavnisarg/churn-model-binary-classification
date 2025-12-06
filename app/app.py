import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("models/churn_xgb_pipeline.pkl")

st.title("📞 Customer Churn Prediction App")
st.write("Predict whether a telecom customer is likely to churn.")

# Sidebar inputs
st.sidebar.header("Customer Information")

gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
senior = st.sidebar.selectbox("Senior Citizen", [0, 1])
partner = st.sidebar.selectbox("Partner", ["Yes", "No"])
dependents = st.sidebar.selectbox("Dependents", ["Yes", "No"])
tenure = st.sidebar.number_input("Tenure (months)", min_value=0, max_value=72, value=12)
phone = st.sidebar.selectbox("Phone Service", ["Yes", "No"])
multiple = st.sidebar.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
internet = st.sidebar.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
online_sec = st.sidebar.selectbox("Online Security", ["Yes", "No", "No internet service"])
online_backup = st.sidebar.selectbox("Online Backup", ["Yes", "No", "No internet service"])
device = st.sidebar.selectbox("Device Protection", ["Yes", "No", "No internet service"])
tech = st.sidebar.selectbox("Tech Support", ["Yes", "No", "No internet service"])
stream_tv = st.sidebar.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
stream_movies = st.sidebar.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
contract = st.sidebar.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
paperless = st.sidebar.selectbox("Paperless Billing", ["Yes", "No"])
pay_method = st.sidebar.selectbox("Payment Method", [
    "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
])
monthly = st.sidebar.number_input("Monthly Charges", min_value=0.0, value=70.0)
total = st.sidebar.number_input("Total Charges", min_value=0.0, value=500.0)

# Prepare input
input_data = pd.DataFrame([{
    "gender": gender,
    "SeniorCitizen": senior,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone,
    "MultipleLines": multiple,
    "InternetService": internet,
    "OnlineSecurity": online_sec,
    "OnlineBackup": online_backup,
    "DeviceProtection": device,
    "TechSupport": tech,
    "StreamingTV": stream_tv,
    "StreamingMovies": stream_movies,
    "Contract": contract,
    "PaperlessBilling": paperless,
    "PaymentMethod": pay_method,
    "MonthlyCharges": monthly,
    "TotalCharges": total
}])

if st.button("Predict Churn"):
    prob = model.predict_proba(input_data)[0][1]
    pred = model.predict(input_data)[0]

    st.subheader(f"Churn Probability: **{prob:.2f}**")

    if pred == 1:
        st.error("⚠️ Customer is likely to churn!")
    else:
        st.success("✅ Customer is unlikely to churn.")
