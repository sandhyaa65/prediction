import streamlit as st
import pandas as pd
import joblib

model = joblib.load("churn_model.pkl")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns.pkl")

st.title("Customer Churn Prediction")

gender = st.selectbox("Gender", ["Female", "Male"])
senior = st.selectbox("Senior Citizen (0 = No, 1 = Yes)", [0, 1])
partner = st.selectbox("Partner", ["Yes", "No"])
dependents = st.selectbox("Dependents", ["Yes", "No"])
tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=12)
phone = st.selectbox("Phone Service", ["Yes", "No"])
multiple = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
payment = st.selectbox("Payment Method", [
    "Electronic check", "Mailed check",
    "Bank transfer (automatic)", "Credit card (automatic)"])
monthly = st.number_input("Monthly Charges", min_value=0.0, value=70.0)
total = st.number_input("Total Charges", min_value=0.0, value=800.0)

if st.button("Predict"):
    data = pd.DataFrame([{
        "gender": gender, "SeniorCitizen": senior, "Partner": partner,
        "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
        "MultipleLines": multiple, "InternetService": internet,
        "OnlineSecurity": security, "OnlineBackup": backup,
        "DeviceProtection": protection, "TechSupport": support,
        "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
        "PaperlessBilling": paperless, "PaymentMethod": payment,
        "MonthlyCharges": monthly, "TotalCharges": total,
    }])

    data = pd.get_dummies(data)
    data = data.reindex(columns=columns, fill_value=0).astype(float)

    prob = model.predict_proba(scaler.transform(data))[0][1]

    st.write(f"Churn probability: {prob:.1%}")
    if prob >= 0.5:
        st.error("Ye customer churn kar sakta hai.")
    else:
        st.success("Ye customer rukne wala hai.")
