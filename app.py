"""Streamlit serving application for the Telco Churn MLOps Pipeline.

Features:
- Live churn prediction with probability visualisation.
- Production payload and prediction logging for data drift tracking.
- Model lineage and metrics inspector.
- Data drift monitoring dashboard (KS test for numeric, chi-square for categorical).
"""
from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st
import yaml

from src.monitor_drift import (
    INFERENCE_LOG_PATH,
    REFERENCE_DATA_PATH,
    analyze_drift,
    load_inference_logs,
    log_inference,
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "model.pkl"
SELECTION_PATH = BASE_DIR / "reports" / "model_selection.json"
METRICS_PATH = BASE_DIR / "reports" / "metrics.json"
COMPARISON_PATH = BASE_DIR / "reports" / "model_comparison.csv"
PARAMS_PATH = BASE_DIR / "params.yaml"
RAW_PATH = BASE_DIR / "data" / "raw" / "Telco-Customer-Churn.csv"

# Must match src/feature_engineering.py
NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS

st.set_page_config(
    page_title="Telco Churn MLOps Portal",
    page_icon="📉",
    layout="wide",
)


# -----------------------------------------------------------------------------
# Loaders
# -----------------------------------------------------------------------------
def clean_raw_telco(path: Path) -> pd.DataFrame:
    """Same cleaning as data_ingestion.py (used only for fallbacks)."""
    df = pd.read_csv(path).drop_duplicates()
    df = df.drop(columns=["customerID"])
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    return df


@st.cache_resource
def load_champion_model():
    """Return (model, is_fallback)."""
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH), False

    # Cloud fallback: train a small baseline if the champion file is missing
    # but the raw CSV is in the repo.
    if RAW_PATH.exists():
        from sklearn.compose import ColumnTransformer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler

        data = clean_raw_telco(RAW_PATH)
        pipeline = Pipeline([
            ("Preprocessor", ColumnTransformer([
                ("num", StandardScaler(), NUMERIC_COLUMNS),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                 CATEGORICAL_COLUMNS),
            ])),
            ("Model", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ])
        pipeline.fit(data[FEATURES], data["Churn"])
        return pipeline, True
    return None, False


@st.cache_data
def load_reports():
    selection, metrics = None, None
    if SELECTION_PATH.exists():
        with open(SELECTION_PATH, "r", encoding="utf-8") as f:
            selection = json.load(f)
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)
    return selection, metrics


@st.cache_data
def load_reference():
    """Training data used as the drift baseline."""
    if REFERENCE_DATA_PATH.exists():
        return pd.read_csv(REFERENCE_DATA_PATH)
    if RAW_PATH.exists():
        return clean_raw_telco(RAW_PATH).drop(columns=["Churn"])
    return None


def load_threshold() -> float:
    """Use the same decision threshold as model_evaluation.py."""
    try:
        with open(PARAMS_PATH, "r", encoding="utf-8") as file:
            return float(yaml.safe_load(file)["decision_threshold"])
    except Exception:
        return 0.5


# -----------------------------------------------------------------------------
# Sidebar: model lineage and system info
# -----------------------------------------------------------------------------
model, is_fallback = load_champion_model()
selection, metrics = load_reports()
threshold = load_threshold()

with st.sidebar:
    st.title("📉 MLOps Platform")
    st.caption("Automated Champion Model Serving")

    if is_fallback:
        st.warning("Champion file not found. Serving a fallback logistic regression baseline.")

    if selection and "champion" in selection:
        champ = selection["champion"]
        crit = champ.get("criteria", {})
        metric_label = str(champ.get("primary_metric", "score")).upper()

        st.subheader("🏆 Active Champion")
        st.info(f"**Model:** {champ.get('display_name', champ.get('model_name'))}")

        col_a, col_b = st.columns(2)
        with col_a:
            st.metric(f"Val {metric_label}", f"{crit.get('validation_score_pct', 0.0):.1f}%")
            st.metric("Latency", f"{crit.get('prediction_time_ms', 0.0):.2f} ms")
        with col_b:
            if metrics:
                st.metric("Test F1", f"{metrics.get('f1', 0.0) * 100:.1f}%")
            st.metric("Size", f"{crit.get('model_size_mb', 0.0):.3f} MB")

        with st.expander("Selection Rationale"):
            st.write(champ.get("explanation", "Selected via multi-criteria rules."))
    else:
        st.warning("Model metadata not found. Run `dvc repro` to build.")

    st.divider()
    st.subheader("📡 Live Monitoring")
    st.metric("Logged Inferences", len(load_inference_logs(INFERENCE_LOG_PATH)))

    st.caption("Powered by DVC, MLflow, Optuna & Streamlit")

# -----------------------------------------------------------------------------
# Main tabs
# -----------------------------------------------------------------------------
tab_predict, tab_metrics, tab_monitoring = st.tabs([
    "📉 Live Inference",
    "📊 Model Lineage & Metrics",
    "🛡️ Data Drift & Monitoring",
])

# ------------------ TAB 1: PREDICTION ------------------
with tab_predict:
    st.header("Customer Churn Prediction")

    if model is None:
        st.error(
            f"Champion model not found at `{MODEL_PATH}`. "
            "Please run `dvc repro` to train and select the champion model."
        )
    else:
        st.write("Enter customer details to get a real-time churn prediction from the champion model:")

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

        st.subheader("Customer")
        col3, col4 = st.columns(2)
        with col3:
            gender = st.selectbox("Gender", ["Female", "Male"])
            partner = st.selectbox("Partner", ["No", "Yes"])
        with col4:
            senior_label = st.selectbox("Senior Citizen", ["No", "Yes"])
            dependents = st.selectbox("Dependents", ["No", "Yes"])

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

        if st.button("Predict Churn", type="primary"):
            input_data = pd.DataFrame(
                [{
                    "tenure": tenure,
                    "MonthlyCharges": monthly,
                    "TotalCharges": total,
                    "gender": gender,
                    "SeniorCitizen": 1 if senior_label == "Yes" else 0,  # 0/1 in training data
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

            if hasattr(model, "predict_proba"):
                churn_prob = float(model.predict_proba(input_data)[0][1])
                is_churn = churn_prob >= threshold
                label = "Churn" if is_churn else "Stay"
                proba_dict = {"Stay": 1 - churn_prob, "Churn": churn_prob}

                log_inference(input_data, label, proba_dict)

                if is_churn:
                    st.error(f"⚠️ High churn risk: {churn_prob:.1%}")
                else:
                    st.success(f"✅ Likely to stay. Churn probability: {churn_prob:.1%}")

                st.progress(min(max(churn_prob, 0.0), 1.0))
                st.caption(f"Flagged as churn when probability ≥ {threshold:.2f}")

                st.write("##### Prediction Probabilities")
                proba_df = pd.DataFrame(
                    {"Probability": [1 - churn_prob, churn_prob]}, index=["Stay", "Churn"]
                )
                st.bar_chart(proba_df)
            else:
                # e.g. SVC without probability output
                prediction = int(model.predict(input_data)[0])
                label = "Churn" if prediction == 1 else "Stay"
                log_inference(input_data, label, None)
                if prediction == 1:
                    st.error("⚠️ Predicted: Customer is likely to churn")
                else:
                    st.success("✅ Predicted: Customer is likely to stay")

# ------------------ TAB 2: MODEL LINEAGE & METRICS ------------------
with tab_metrics:
    st.header("Model Lineage & Multi-Criteria Benchmark")

    if metrics:
        st.write("##### Champion performance on the held-out test set")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("F1 (churn)", f"{metrics.get('f1', 0.0):.3f}")
        m2.metric("Recall", f"{metrics.get('recall', 0.0):.3f}")
        m3.metric("Precision", f"{metrics.get('precision', 0.0):.3f}")
        m4.metric("ROC-AUC", f"{metrics.get('roc_auc', 0.0):.3f}")

        st.caption(
            f"Accuracy {metrics.get('accuracy', 0.0):.3f} vs majority-class baseline "
            f"{metrics.get('baseline_accuracy', 0.0):.3f}. "
            "Accuracy alone is misleading on this imbalanced data."
        )

        cm = pd.DataFrame(
            [[metrics.get("true_negatives", 0), metrics.get("false_positives", 0)],
             [metrics.get("false_negatives", 0), metrics.get("true_positives", 0)]],
            index=["Actual: Stay", "Actual: Churn"],
            columns=["Predicted: Stay", "Predicted: Churn"],
        )
        st.write("##### Confusion matrix")
        st.dataframe(cm)

    st.write("##### All 6 candidate models across the selection criteria")
    if COMPARISON_PATH.exists():
        st.dataframe(pd.read_csv(COMPARISON_PATH))
    elif selection:
        st.json(selection)
    else:
        st.info("Run `dvc repro` to generate comparison metrics.")

# ------------------ TAB 3: DATA DRIFT MONITORING ------------------
with tab_monitoring:
    st.header("Production Data Drift & Quality Monitoring")
    st.write(
        "Production inputs are compared with the reference training data: "
        "**Kolmogorov-Smirnov test** for numeric features and "
        "**chi-square test** for categorical features."
    )

    run_check = st.button("Run Drift Check", type="primary")

    log_df = load_inference_logs(INFERENCE_LOG_PATH)
    if not log_df.empty:
        st.write(f"**Total production records logged:** `{len(log_df)}`")
        if len(log_df) < 30:
            st.caption(
                "With fewer than about 30 logged predictions, drift results are unreliable. "
                "Treat them as a demo."
            )

        if run_check or len(log_df) >= 5:
            ref_df = load_reference()
            if ref_df is not None:
                report = analyze_drift(ref_df, log_df)

                status_color = "red" if report["dataset_drift_detected"] else "green"
                status_msg = "⚠️ DRIFT DETECTED" if report["dataset_drift_detected"] else "✅ HEALTHY DISTRIBUTION"

                st.markdown(f"#### Status: :{status_color}[{status_msg}]")
                st.write(
                    f"Drifted features: **{report['drifted_features']} / {report['total_features']}** "
                    f"({report['drift_share_pct']}%)"
                )

                drift_rows = []
                for feat, d in report["features"].items():
                    drift_rows.append({
                        "Feature": feat,
                        "Test": d["test"],
                        "Status": "DRIFT ⚠️" if d["drift_detected"] else "HEALTHY ✅",
                        "p-value": round(d["p_value"], 4),
                        "Statistic": round(d["statistic"], 4),
                        "Reference": d["reference_summary"],
                        "Production": d["current_summary"],
                        "Shift": d["shift"],
                    })
                st.dataframe(pd.DataFrame(drift_rows))
            else:
                st.warning("Reference training data not found. Run `dvc repro` first.")

        with st.expander("View Recent Production Logs (Last 10 Requests)"):
            st.dataframe(log_df.tail(10))
    else:
        st.info("No production inferences logged yet. Head over to the 'Live Inference' tab to submit predictions.")