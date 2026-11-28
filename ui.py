import requests
import streamlit as st


API_URL = "http://127.0.0.1:5000"

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📊", layout="centered")
st.title("📊 Customer Churn Prediction")
st.caption("Enter customer details to estimate churn probability.")

tenure = st.number_input("Tenure (months)", min_value=0, step=1)
monthly_charges = st.number_input("Monthly charges ($)", min_value=0.0, step=1.0)

if st.button("Predict churn", type="primary", use_container_width=True):
    payload = {
        "tenure": int(tenure),
        "MonthlyCharges": float(monthly_charges),
    }

    try:
        with st.spinner("Generating prediction..."):
            response = requests.post(
                f"{API_URL}/predict",
                json=payload,
                timeout=15,
            )

        if not response.ok:
            error = response.json().get("error", "The API returned an error.")
            st.error(error)
        else:
            result = response.json()
            probability = result["probability"]

            if result["prediction"] == 1:
                st.warning("This customer is likely to churn.")
            else:
                st.success("This customer is likely to stay.")

            st.metric("Churn probability", f"{probability:.1%}")

    except requests.ConnectionError:
        st.error("Flask API is not running. Start it with: python app.py")
    except requests.Timeout:
        st.error("The API request timed out. Please try again.")
    except (ValueError, KeyError):
        st.error("Unexpected API response. Check the Flask terminal.")
