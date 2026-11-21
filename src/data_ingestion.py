from pathlib import Path
import pandas as pd

RAW_PATH = Path("data/raw/Telco-Customer-Churn.csv")
OUTPUT_PATH = Path("data/ingested/telco.csv")

REQUIRED_COLUMNS = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents",
    "tenure", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn",
]


def main():
    if not RAW_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_PATH}. Put the Telco CSV at this location."
        )

    data = pd.read_csv(RAW_PATH)

    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    data = data[REQUIRED_COLUMNS].copy()

    if data.empty:
        raise ValueError("The input dataset is empty.")

    # Remove duplicate records while customerID still exists
    # (customerID is unique, so this only catches true duplicate rows).
    before = len(data)
    data = data.drop_duplicates().reset_index(drop=True)
    print(f"Removed {before - len(data)} duplicate rows.")

    # customerID is an identifier, not a predictive feature.
    data = data.drop(columns=["customerID"])

    # TotalCharges is stored as text and has blank strings for some rows.
    # Convert to numeric; blanks become NaN.
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")

    # Those blank rows are customers with tenure == 0 (brand new, nothing
    # billed yet), so 0 is the logically correct value.
    blank_mask = data["TotalCharges"].isna()
    print(f"Fixed {blank_mask.sum()} blank TotalCharges values (set to 0).")
    data.loc[blank_mask, "TotalCharges"] = 0.0

    # Encode the target: Yes -> 1, No -> 0
    valid_labels = {"Yes", "No"}
    unexpected = set(data["Churn"].unique()) - valid_labels
    if unexpected:
        raise ValueError(f"Unexpected values in Churn: {unexpected}")
    data["Churn"] = data["Churn"].map({"Yes": 1, "No": 0})

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT_PATH, index=False)

    print(f"Data ingestion completed: {data.shape[0]} rows, {data.shape[1]} columns")
    print(f"Churn rate: {data['Churn'].mean():.2%}")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()