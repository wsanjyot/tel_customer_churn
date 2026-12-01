import numpy as np
import pandas as pd

from src.monitor_drift import (
    CATEGORICAL_COLUMNS,
    FEATURE_COLUMNS,
    NUMERIC_COLUMNS,
    analyze_drift,
    generate_alert_markdown,
    log_inference,
    send_drift_alert,
)


def make_data(rng, n, num_mean, p_yes):
    """Synthetic customers: normal numerics and Yes/No categoricals."""
    data = {col: rng.normal(num_mean, 5.0, n) for col in NUMERIC_COLUMNS}
    for col in CATEGORICAL_COLUMNS:
        data[col] = rng.choice(["Yes", "No"], size=n, p=[p_yes, 1 - p_yes])
    return pd.DataFrame(data)[FEATURE_COLUMNS]


def test_log_inference_writes_record(tmp_path):
    """Logging appends a valid structured record."""
    test_log = tmp_path / "test_logs.csv"
    row = {col: 1.0 for col in NUMERIC_COLUMNS}
    row.update({col: "No" for col in CATEGORICAL_COLUMNS})
    input_sample = pd.DataFrame([row], columns=FEATURE_COLUMNS)

    log_inference(input_sample, "Churn", {"Stay": 0.10, "Churn": 0.90}, log_path=test_log)

    assert test_log.exists()
    logged_df = pd.read_csv(test_log)
    assert len(logged_df) == 1
    assert logged_df.iloc[0]["predicted_class"] == "Churn"
    assert "timestamp" in logged_df.columns
    assert logged_df.iloc[0]["prob_Churn"] == 0.90

    # A second call appends without repeating the header.
    log_inference(input_sample, "Stay", {"Stay": 0.8, "Churn": 0.2}, log_path=test_log)
    assert len(pd.read_csv(test_log)) == 2


def test_analyze_drift_no_drift_when_identical():
    """Identical distributions report no drift."""
    rng = np.random.RandomState(42)
    ref_df = make_data(rng, 200, num_mean=30.0, p_yes=0.5)
    curr_df = ref_df.copy()

    report = analyze_drift(ref_df, curr_df)
    assert report["dataset_drift_detected"] is False
    assert report["drifted_features"] == 0
    assert report["drift_share_pct"] == 0.0


def test_analyze_drift_detects_distribution_shift():
    """Large shifts are caught by KS (numeric) and chi-square (categorical)."""
    rng = np.random.RandomState(42)
    ref_df = make_data(rng, 300, num_mean=30.0, p_yes=0.9)
    curr_df = make_data(rng, 300, num_mean=80.0, p_yes=0.1)

    report = analyze_drift(ref_df, curr_df)
    assert report["dataset_drift_detected"] is True
    assert report["drifted_features"] == len(FEATURE_COLUMNS)


def test_categorical_only_shift_is_detected_per_feature():
    """Shifting only one categorical column flags that column, not the others."""
    rng = np.random.RandomState(7)
    ref_df = make_data(rng, 400, num_mean=30.0, p_yes=0.5)
    curr_df = ref_df.copy()
    curr_df["Contract"] = rng.choice(["Yes", "No"], size=400, p=[0.05, 0.95])

    report = analyze_drift(ref_df, curr_df)
    assert report["features"]["Contract"]["drift_detected"] is True
    assert report["features"]["tenure"]["drift_detected"] is False
    assert report["dataset_drift_detected"] is False  # only 1 of 19 features


def test_generate_alert_markdown_creates_valid_report(tmp_path):
    """Alert markdown is written with all headers and the method names."""
    alert_path = tmp_path / "test_alert.md"
    rng = np.random.RandomState(42)
    ref_df = make_data(rng, 200, num_mean=30.0, p_yes=0.9)
    curr_df = make_data(rng, 200, num_mean=80.0, p_yes=0.1)

    report = analyze_drift(ref_df, curr_df)
    md_text = generate_alert_markdown(report, output_path=alert_path)

    assert alert_path.exists()
    assert "DATA DRIFT DETECTED" in md_text
    assert "Continuous Training Required" in md_text
    assert "Kolmogorov-Smirnov" in md_text


def test_send_drift_alert_graceful_without_webhook():
    """A missing webhook must not crash."""
    report = {
        "dataset_drift_detected": True,
        "drifted_features": 19,
        "total_features": 19,
        "drift_share_pct": 100.0,
    }
    result = send_drift_alert(report, webhook_url=None)
    assert result is False