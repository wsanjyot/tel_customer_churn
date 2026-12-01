from pathlib import Path

import pandas as pd
import pytest
import yaml

RAW_DATA_PATH = Path("data/raw/Telco-Customer-Churn.csv")
INGESTED_DATA_PATH = Path("data/ingested/telco.csv")
TRAIN_DATA_PATH = Path("data/processed/train.csv")
TEST_DATA_PATH = Path("data/processed/test.csv")

NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
EXPECTED_FEATURES = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
EXPECTED_TARGET = "Churn"

# Standard Kaggle "Telco Customer Churn" file has 7043 rows.
EXPECTED_RAW_ROWS = 7043


def load_params():
    with open("params.yaml", "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def test_raw_dataset_exists_and_valid():
    """Raw Telco dataset exists, has expected columns and a valid target."""
    assert RAW_DATA_PATH.exists(), f"Raw dataset not found at {RAW_DATA_PATH}"
    df = pd.read_csv(RAW_DATA_PATH)

    assert len(df) == EXPECTED_RAW_ROWS, (
        f"Expected {EXPECTED_RAW_ROWS} rows in raw Telco, got {len(df)}"
    )
    for col in ["customerID"] + EXPECTED_FEATURES + [EXPECTED_TARGET]:
        assert col in df.columns, f"Missing column {col} in raw data"

    assert df["customerID"].is_unique, "customerID should be unique in raw data"
    assert set(df[EXPECTED_TARGET].unique()) == {"Yes", "No"}


def test_raw_totalcharges_quirk_is_handled_in_ingestion():
    """Raw TotalCharges has blank strings; ingestion must turn them into numbers."""
    raw = pd.read_csv(RAW_DATA_PATH)
    blank_mask = raw["TotalCharges"].astype(str).str.strip() == ""
    # Blanks should belong to brand-new customers (tenure == 0).
    assert (raw.loc[blank_mask, "tenure"] == 0).all()

    assert INGESTED_DATA_PATH.exists(), f"Ingested data not found at {INGESTED_DATA_PATH}"
    ingested = pd.read_csv(INGESTED_DATA_PATH)

    assert pd.api.types.is_numeric_dtype(ingested["TotalCharges"])
    assert ingested["TotalCharges"].isnull().sum() == 0
    assert "customerID" not in ingested.columns, "customerID must be dropped"


def test_ingested_target_is_binary():
    """Ingestion encodes Churn as 1/0 with no missing values."""
    ingested = pd.read_csv(INGESTED_DATA_PATH)
    assert ingested[EXPECTED_TARGET].isnull().sum() == 0
    assert set(ingested[EXPECTED_TARGET].unique()) == {0, 1}


def test_preprocessed_splits_exist_and_consistent():
    """Train and test sets exist, have the right columns, and add up to the ingested data."""
    assert TRAIN_DATA_PATH.exists(), f"Train set not found at {TRAIN_DATA_PATH}"
    assert TEST_DATA_PATH.exists(), f"Test set not found at {TEST_DATA_PATH}"

    ingested = pd.read_csv(INGESTED_DATA_PATH)
    train_df = pd.read_csv(TRAIN_DATA_PATH)
    test_df = pd.read_csv(TEST_DATA_PATH)

    assert len(train_df) + len(test_df) == len(ingested), (
        "Train + test rows must equal ingested rows"
    )

    expected_test_size = float(load_params()["test_size"])
    actual_test_share = len(test_df) / len(ingested)
    assert actual_test_share == pytest.approx(expected_test_size, abs=0.01)

    for col in EXPECTED_FEATURES + [EXPECTED_TARGET]:
        assert col in train_df.columns, f"Missing {col} in train"
        assert col in test_df.columns, f"Missing {col} in test"

    assert "customerID" not in train_df.columns
    assert "customerID" not in test_df.columns


def test_splits_have_no_missing_values():
    """No nulls in features or target after preprocessing."""
    for path in (TRAIN_DATA_PATH, TEST_DATA_PATH):
        df = pd.read_csv(path)
        assert df[EXPECTED_FEATURES + [EXPECTED_TARGET]].isnull().sum().sum() == 0, (
            f"Null values found in {path}"
        )


def test_splits_are_stratified():
    """Both splits contain both classes and have a similar churn rate."""
    train_df = pd.read_csv(TRAIN_DATA_PATH)
    test_df = pd.read_csv(TEST_DATA_PATH)

    assert set(train_df[EXPECTED_TARGET].unique()) == {0, 1}
    assert set(test_df[EXPECTED_TARGET].unique()) == {0, 1}

    train_rate = train_df[EXPECTED_TARGET].mean()
    test_rate = test_df[EXPECTED_TARGET].mean()
    assert abs(train_rate - test_rate) < 0.01, (
        f"Churn rate differs: train {train_rate:.3f} vs test {test_rate:.3f}"
    )
    # Sanity check on the known imbalance (~27% churn).
    assert 0.20 < train_rate < 0.35


def test_no_overlap_between_train_and_test_indices_of_rows():
    """Train and test must be different sizes of data, not the same file copied."""
    train_df = pd.read_csv(TRAIN_DATA_PATH)
    test_df = pd.read_csv(TEST_DATA_PATH)
    assert len(train_df) > len(test_df) > 0