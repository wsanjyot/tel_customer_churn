# 📉 Telco Customer Churn: End-to-End MLOps Pipeline

![Python](https://img.shields.io/badge/Python-3.11-blue)
![DVC](https://img.shields.io/badge/DVC-versioned-945DD6)
![MLflow](https://img.shields.io/badge/MLflow-tracking-0194E2)
![Optuna](https://img.shields.io/badge/Optuna-tuning-blue)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED)
![CI/CD](https://img.shields.io/badge/GitHub%20Actions-CI%2FCD-2088FF)
![Pytest](https://img.shields.io/badge/Tests-20%20pytest-green)

A reproducible machine learning system that predicts which telecom customers are likely to cancel their service, so a retention team can contact the highest-risk customers first. The project covers the full ML lifecycle: data validation, a versioned DVC pipeline, Bayesian hyperparameter search across six models, multi-criteria champion selection, test-set quarantine, automated tests, CI/CD quality gates, containerised serving and production data drift monitoring.

**Live app:** `https://sanjyot-tel-customer-churn.streamlit.app/`

## 🎯 Problem and Success Metric

- **Task:** binary classification of customer churn on the Kaggle IBM Telco Customer Churn dataset (7,043 customers, 19 features).
- **Imbalance:** about 27% of customers churn. A model that always predicts "no churn" scores about 73% accuracy and is useless, so accuracy is **not** the success metric.
- **Primary metric: F1 on the churn class.** Recall and ROC-AUC are also reported, because missing a customer who is about to leave costs more than offering a discount to one who would have stayed.

## 🏛️ System Architecture

![Architecture](docs/architecture_.png)

## 📁 Repository Structure

```
├── .dvc/                          # DVC internal configuration
├── .github/workflows/
│   └── main.yaml                  # CI/CD: DVC repro, tests, quality gate, Docker smoke test
├── data/
│   ├── raw/                       # Source dataset (Telco-Customer-Churn.csv)
│   ├── ingested/                  # Cleaned and validated data
│   ├── processed/                 # Train/test splits and X/y files
│   └── monitoring/                # Production inference logs (git-ignored)
├── models/                        # Candidate models and active champion (model.pkl)
├── reports/                       # Metrics, model comparison, selection rationale, drift reports
├── src/
│   ├── data_ingestion.py          # Validates columns, fixes TotalCharges, drops customerID, encodes target
│   ├── data_preprocessing.py      # Stratified train/test split
│   ├── feature_engineering.py     # Selects features, separates target
│   ├── model_building.py          # Optuna tuning, 5-fold CV, multi-criteria champion selection
│   ├── model_evaluation.py        # One-time evaluation on the held-out test set
│   └── monitor_drift.py           # Inference logging, drift tests, alerts
├── tests/
│   ├── test_data.py               # Data validation, schema and split checks
│   ├── test_model.py              # Model loading, inference, probabilities, determinism
│   └── test_monitoring.py         # Logging, drift tests and alert checks
├── app.py                         # Multi-tab Streamlit application
├── Dockerfile                     # Container definition
├── dvc.yaml                       # Declarative pipeline definition
├── params.yaml                    # Central configuration
├── requirements-dvc.txt           # Training, testing and pipeline dependencies
└── requirements.txt               # Minimal serving dependencies
```

## ⚡ Core MLOps Pillars

### 1. Data Quality and Leakage-Safe Preprocessing
- `TotalCharges` is stored as text with blank strings. These belong to brand-new customers (tenure 0), so they are converted to numeric and set to 0.
- Duplicates are removed **before** `customerID` is dropped, so two different customers with identical features are never deleted.
- Scaling and one-hot encoding live inside a scikit-learn `ColumnTransformer` in the pipeline, so they are fit on training folds only. The test set is never read during training or selection.

### 2. Pipeline Versioning (DVC)
The five-stage pipeline is declared in `dvc.yaml`. Unchanged stages are skipped by hash matching:

```bash
dvc repro
```

### 3. Multi-Model Competition and Champion Selection
`src/model_building.py` runs Bayesian optimisation (Optuna TPE) with stratified 5-fold CV on six models: KNN, Decision Tree, SVM, Gaussian Naive Bayes, Random Forest and Gradient Boosting. Class weighting is part of the search where the model supports it, and overfit trials are penalised.

**Automated selection rules (`params.yaml`):**
1. **Overfitting filter:** (train F1 minus validation F1) must be strictly below 5 percentage points.
2. **Tolerance:** models within 1 point of the best validation F1 become finalists.
3. **Weighted cost:** finalists are ranked by 0.4 × model size + 0.3 × training time + 0.3 × prediction latency, each min-max normalised.

**Current champion:** `Random Forest`

| Metric (held-out test set) | Value |
|---|---|
| F1 (churn) | 0.630 |
| Recall | 0.794 |
| Precision | 0.522 |
| ROC-AUC | 0.843 |
| Accuracy | 0.752 (majority-class baseline 0.73) |
| Validation F1 / gap | 0.630 / 3.89 pp |
| Latency / size | 55.269 ms / 5.8977 MB |

### 4. Experiment Tracking (MLflow)
Every Optuna trial, with its parameters and cross-validated scores, is logged:

```bash
mlflow ui
```

### 5. Automated Tests (pytest)
Twenty tests cover the full chain:
- **Data:** schema, the `TotalCharges` fix, binary target, stratified splits, no missing values.
- **Model:** pipeline structure, valid predictions, probabilities, determinism, unseen categories, and a high-risk customer scoring above a low-risk one.
- **Monitoring:** inference logging, drift detection (numeric and categorical), alert report and webhook handling.

### 6. Continuous Integration and Quality Gates (GitHub Actions)
Every push and pull request to `main` triggers `.github/workflows/main.yaml`:

1. **Pipeline reproduction:** `dvc repro`
2. **Unit tests:** `pytest tests/ -v`
3. **Quality gate:** fails the build if test F1 is below `MIN_F1`, ROC-AUC is below `MIN_ROC_AUC`, the score gap is not below the threshold, or the fallback rule was used.
4. **Job summary:** the model comparison table is published in the run summary.
5. **Container smoke test:** builds the Docker image, starts it and checks `/_stcore/health`.
6. **Docker Hub push:** only when the Docker Hub secrets are configured.

### 7. Production Monitoring and Data Drift Detection
- Every prediction in the app is logged to `data/monitoring/inference_logs.csv` (19 input features, predicted class, probabilities).
- `src/monitor_drift.py` compares logged traffic with the training data: a **Kolmogorov-Smirnov test** for numeric features and a **chi-square test** for categorical features.
- A feature drifts when p < 0.05. The dataset is flagged when at least 50% of features drift.
- Outputs: `reports/drift_report.json`, `reports/drift_report.html` and `reports/drift_alert.md`. A webhook alert (Slack/Discord/Teams) is sent if `ALERT_WEBHOOK_URL` is set.
- Drift results on fewer than about 30 logged predictions are unreliable, so treat small samples as a demo.

## 🚀 Quickstart Guide

### 1. Clone and set up the environment
```bash
git clone https://github.com/wsanjyot/tel_customer_churn.git
cd tel_customer_churn

python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

pip install -r requirements-dvc.txt
```

### 2. Run the full pipeline
```bash
dvc repro
dvc metrics show
```
For a quick test, set `n_trials: 5` in `params.yaml` first.

### 3. Run the tests
```bash
pytest tests/ -v
```
The data and model tests read pipeline outputs, so run `dvc repro` first.

### 4. Run drift analysis
```bash
# Normal traffic:
python src/monitor_drift.py --generate-sample-data

# Simulated distribution shift (triggers an alert):
python src/monitor_drift.py --simulate-drift
```
Open `reports/drift_report.html` in a browser, or read `reports/drift_alert.md`.

### 5. Launch the Streamlit app
```bash
pip install streamlit
streamlit run app.py
```
Open http://localhost:8501. The app has three tabs:
- 📉 **Live Inference:** enter customer details and get a churn probability.
- 📊 **Model Lineage and Metrics:** test metrics, confusion matrix and the benchmark of all six models.
- 🛡️ **Data Drift and Monitoring:** logged traffic and one-click drift checks.

## 🐳 Docker Deployment

```bash
dvc repro                                   # the model must exist before building
docker build -t telco-churn-streamlit-app .
docker run -d -p 8501:8501 --name churn-app telco-churn-streamlit-app
```
Visit http://localhost:8501.

## ☁️ Streamlit Community Cloud Deployment

1. Make sure `app.py`, `params.yaml`, `requirements.txt`, `src/` and `models/model.pkl` are committed (the model is added with `git add -f models/model.pkl`).
2. On share.streamlit.io, choose this repo, branch `main` and main file `app.py`, with Python 3.11.
3. Every push to `main` redeploys the app.

Note: the inference log resets when the Streamlit Cloud app restarts, so monitoring there is a demo.

## ⚠️ Limitations

- The decision threshold is fixed at 0.5 (`decision_threshold` in `params.yaml`).
- Trained on one static public dataset, so there is no real production traffic.
- The champion model file is committed to Git for deployment, which is a workaround rather than a proper model registry.

## 🔮 Future Improvements

- Tune the decision threshold from cross-validated predictions on training data, matched to the retention team's capacity.
- Scheduled drift check with automatic retraining through GitHub Actions (create an issue and send a webhook on drift, then run `dvc repro` and the quality gate).
- Remote DVC storage (S3 or similar) instead of committing the champion model.
- Richer feature engineering and a model registry.

## 👤 Author

**Sanjyot Singh Wasrikar**: [GitHub](https://github.com/wsanjyot) · [LinkedIn](https://linkedin.com/in/sanjyotsinghwasrikar)
