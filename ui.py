import streamlit as st
import requests

st.set_page_config(page_title="Churn Predictor", page_icon="📊", layout="centered")

st.title("📊 Customer Churn Prediction")

# Inputs
tenure = st.number_input("Tenure (months)", min_value=0)
monthly = st.number_input("Monthly Charges ($)", min_value=0.0)

if st.button("Predict"):

    data = {
        "tenure": tenure,
        "MonthlyCharges": monthly
    }

    # Check API running
    try:
        requests.get("http://127.0.0.1:5000/")
    except:
        st.error("❌ Flask API not running. Start app.py first.")
        st.stop()

    try:
        with st.spinner("Predicting..."):

            response = requests.post(
                "http://127.0.0.1:5000/predict",
                json=data
            )

            res = response.json()

            # Handle API error
            if "error" in res:
                st.error(res["error"])
                st.stop()

            result = res["prediction"]
            prob = res["probability"]

            # Output
            if result == 1:
                st.error("⚠️ Customer likely to churn")
            else:
                st.success("✅ Customer likely to stay")

            st.write(f"📊 Churn Probability: {prob:.2f}")

    except Exception as e:
        st.error(str(e))