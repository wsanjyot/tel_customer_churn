from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import yaml

MODEL_PATH = Path(__file__).parent / "models" / "model.pkl"
PARAMS_PATH = Path(__file__).parent / "params.yaml"

# Must match the column names used in src/feature_engineering.py
NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📉", layout="centered")


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def load_threshold() -> float:
    """Use the same decision threshold as model_evaluation.py."""
    try:
        with open(PARAMS_PATH, "r", encoding="utf-8") as file:
            return float(yaml.safe_load(file)["decision_threshold"])
    except Exception:
        return 0.5


st.title("📉 Telco Customer Churn Prediction")

model = load_model()
if model is None:
    st.error(
        f"Model not found at `{MODEL_PATH}`. "
        "Run `dvc repro` (or `dvc pull`) to generate `models/model.pkl`."
    )
    st.stop()

threshold = load_threshold()

st.write("Enter customer details below:")

# ---- Account information ----
st.subheader("Account")
col1, col2 = st.columns(2)
with col1:
    tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12, step=1)
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
with col2:
    monthly = st.number_input("Monthly Charges", min_value=0.0, max_value=200.0, value=70.0, step=1.0)
    payment = st.selectbox(
        "Payment Method",
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
    )

estimate_total = st.checkbox("Estimate Total Charges as tenure × monthly charges", value=True)
if estimate_total:
    total = float(tenure) * float(monthly)
    st.caption(f"Total Charges used: {total:,.2f}")
else:
    total = st.number_input("Total Charges", min_value=0.0, max_value=20000.0, value=1000.0, step=10.0)

# ---- Customer profile ----
st.subheader("Customer")
col3, col4 = st.columns(2)
with col3:
    gender = st.selectbox("Gender", ["Female", "Male"])
    partner = st.selectbox("Partner", ["No", "Yes"])
with col4:
    senior_label = st.selectbox("Senior Citizen", ["No", "Yes"])
    dependents = st.selectbox("Dependents", ["No", "Yes"])

# ---- Services ----
st.subheader("Services")
col5, col6 = st.columns(2)
with col5:
    phone = st.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
with col6:
    addon_options = ["No", "Yes", "No internet service"]
    online_security = st.selectbox("Online Security", addon_options)
    online_backup = st.selectbox("Online Backup", addon_options)
    device_protection = st.selectbox("Device Protection", addon_options)

col7, col8, col9 = st.columns(3)
with col7:
    tech_support = st.selectbox("Tech Support", addon_options)
with col8:
    streaming_tv = st.selectbox("Streaming TV", addon_options)
with col9:
    streaming_movies = st.selectbox("Streaming Movies", addon_options)

if st.button("Predict"):
    input_data = pd.DataFrame(
        [{
            "tenure": tenure,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
            "gender": gender,
            "SeniorCitizen": 1 if senior_label == "Yes" else 0,  # stored as 0/1 in training data
            "Partner": partner,
            "Dependents": dependents,
            "PhoneService": phone,
            "MultipleLines": multiple_lines,
            "InternetService": internet,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
        }],
        columns=FEATURES,
    )

    # Probability of churn (class 1), only if the champion model supports it
    if hasattr(model, "predict_proba"):
        churn_prob = float(model.predict_proba(input_data)[0][1])
        is_churn = churn_prob >= threshold

        if is_churn:
            st.error(f"⚠️ High churn risk: {churn_prob:.1%}")
        else:
            st.success(f"✅ Likely to stay. Churn probability: {churn_prob:.1%}")

        st.progress(min(max(churn_prob, 0.0), 1.0))
        st.caption(f"Flagged as churn when probability ≥ {threshold:.2f}")

        proba_df = pd.DataFrame(
            {"Probability": [1 - churn_prob, churn_prob]},
            index=["Stay", "Churn"],
        )
        st.bar_chart(proba_df)
    else:
        # e.g. SVC without probability output
        prediction = int(model.predict(input_data)[0])
        if prediction == 1:
            st.error("⚠️ Predicted: Customer is likely to churn")
        else:
            st.success("✅ Predicted: Customer is likely to stay")