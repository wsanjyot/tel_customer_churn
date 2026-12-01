import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml

MODEL_PATH = Path("models/model.pkl")
METRICS_PATH = Path("reports/metrics.json")
PARAMS_PATH = Path("params.yaml")

NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
VALID_CLASSES = {0, 1}

# Customer likely to leave: new, month-to-month, fiber, electronic check, no support.
HIGH_RISK = {
    "tenure": 2, "MonthlyCharges": 90.0, "TotalCharges": 180.0,
    "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
    "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No",
    "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
    "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
}

# Customer likely to stay: long tenure, two-year contract, DSL, support add-ons.
LOW_RISK = {
    "tenure": 60, "MonthlyCharges": 50.0, "TotalCharges": 3000.0,
    "gender": "Male", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "Yes",
    "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "DSL",
    "OnlineSecurity": "Yes", "OnlineBackup": "Yes", "DeviceProtection": "Yes",
    "TechSupport": "Yes", "StreamingTV": "No", "StreamingMovies": "No",
    "Contract": "Two year", "PaperlessBilling": "No",
    "PaymentMethod": "Bank transfer (automatic)",
}


def make_frame(*rows):
    return pd.DataFrame(list(rows), columns=FEATURES)


def risk_score(model, X):
    """Higher = more likely to churn. Works for models without predict_proba (SVC)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


@pytest.fixture(scope="module")
def model():
    assert MODEL_PATH.exists(), f"Champion model not found at {MODEL_PATH}"
    return joblib.load(MODEL_PATH)


def test_model_pipeline_structure(model):
    """Champion is a Pipeline with Preprocessor and Model stages."""
    assert hasattr(model, "steps"), "Model should be a scikit-learn Pipeline"
    step_names = [name for name, _ in model.steps]
    assert "Preprocessor" in step_names, "Pipeline missing 'Preprocessor' stage"
    assert "Model" in step_names, "Pipeline missing 'Model' stage"


def test_single_row_inference(model):
    """One customer in, one valid 0/1 prediction out."""
    pred = model.predict(make_frame(HIGH_RISK))
    assert len(pred) == 1
    assert int(pred[0]) in VALID_CLASSES


def test_batch_inference_and_probabilities(model):
    """Batch inference works and probabilities are valid and sum to ~1."""
    batch = make_frame(HIGH_RISK, LOW_RISK, HIGH_RISK)
    preds = model.predict(batch)
    assert len(preds) == 3
    for p in preds:
        assert int(p) in VALID_CLASSES

    if hasattr(model, "predict_proba"):
        probas = model.predict_proba(batch)
        assert probas.shape == (3, 2)
        assert np.all((probas >= 0) & (probas <= 1))
        for row in probas:
            assert np.isclose(np.sum(row), 1.0, atol=1e-5)


def test_high_risk_scores_higher_than_low_risk(model):
    """Sanity check: the risky customer must score above the loyal one."""
    scores = risk_score(model, make_frame(HIGH_RISK, LOW_RISK))
    assert scores[0] > scores[1], (
        f"High-risk score {scores[0]:.3f} should exceed low-risk score {scores[1]:.3f}"
    )


def test_prediction_determinism(model):
    """Identical inputs give identical outputs."""
    sample = make_frame(HIGH_RISK)
    assert model.predict(sample)[0] == model.predict(sample)[0]
    assert np.allclose(risk_score(model, sample), risk_score(model, sample))


def test_unseen_category_does_not_crash(model):
    """The encoder uses handle_unknown='ignore', so a new category must not raise."""
    odd = dict(HIGH_RISK, PaymentMethod="Crypto")
    pred = model.predict(make_frame(odd))
    assert int(pred[0]) in VALID_CLASSES


def test_champion_metrics_are_sane():
    """The saved test metrics beat the majority-class baseline and are not overfit."""
    assert METRICS_PATH.exists(), f"Metrics not found at {METRICS_PATH}"
    metrics = json.load(open(METRICS_PATH, encoding="utf-8"))
    params = yaml.safe_load(open(PARAMS_PATH, encoding="utf-8"))

    assert metrics["roc_auc"] > 0.70, "ROC-AUC too low for a useful churn model"
    assert metrics["f1"] > 0.45, "F1 on the churn class is too low"
    max_gap = float(params["selection"]["max_score_gap_pct"])
    assert metrics["champion_score_gap_pct"] < max_gap