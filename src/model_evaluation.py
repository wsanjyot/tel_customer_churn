"""Final evaluation of the automatically selected champion on the untouched
test set.

The champion is chosen in model_building.py using ONLY training data
(cross-validation + size/time criteria). This script never changes that choice;
test metrics for the other models are reported for comparison only.
"""
from pathlib import Path
import json

import joblib
import mlflow
import pandas as pd
import yaml
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

X_TEST_PATH = Path("data/processed/X_test.csv")
Y_TEST_PATH = Path("data/processed/y_test.csv")
SELECTION_PATH = Path("reports/model_selection.json")
COMPARISON_CSV_PATH = Path("reports/model_comparison.csv")
METRICS_PATH = Path("reports/metrics.json")
DETAILS_PATH = Path("reports/evaluation_details.json")
TARGET = "Churn"

MODEL_NAMES = [
    "KNN",
    "DecisionTree",
    "SVM",
    "GaussianNB",
    "RandomForest",
    "GradientBoosting",
]


def predict_with_scores(model, X, threshold):
    """Return (class predictions, ranking scores).

    Models with predict_proba use the configured decision threshold.
    SVC has no predict_proba by default, so it uses its own predict()
    (threshold 0 on decision_function) and decision_function for ROC-AUC.
    """
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X)[:, 1]
        predictions = (scores >= threshold).astype(int)
    else:
        scores = model.decision_function(X)
        predictions = model.predict(X)
    return predictions, scores


def evaluate_model(model, X_test, y_test, threshold):
    predictions, scores = predict_with_scores(model, X_test, threshold)
    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, scores)),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def detailed_report(model, X_test, y_test, threshold):
    predictions, _ = predict_with_scores(model, X_test, threshold)
    return classification_report(
        y_test, predictions, output_dict=True, zero_division=0
    )


def main():
    with open("params.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    threshold = float(config["decision_threshold"])

    X_test = pd.read_csv(X_TEST_PATH)
    y_test = pd.read_csv(Y_TEST_PATH)[TARGET].astype(int)

    with open(SELECTION_PATH, "r", encoding="utf-8") as file:
        selection = json.load(file)

    champion_info = selection["champion"]
    champion_name = champion_info["model_name"]
    metric = champion_info["primary_metric"]
    champion_path = Path(selection["champion_model_path"])
    champion = joblib.load(champion_path)
    criteria = champion_info["criteria"]
    policy = selection["selection_policy"]

    # Test metrics for ALL candidates are for comparison/reporting only.
    # They are never used to pick or change the champion.
    all_results = {}
    for model_name in MODEL_NAMES:
        model = joblib.load(Path("models") / f"{model_name}.pkl")
        all_results[model_name] = evaluate_model(model, X_test, y_test, threshold)

    champion_metrics = evaluate_model(champion, X_test, y_test, threshold)

    # Baseline: always predicting the majority class ("no churn").
    baseline_accuracy = float(max(y_test.mean(), 1 - y_test.mean()))
    test_primary_pct = champion_metrics[metric.replace("roc_auc", "roc_auc")] * 100.0

    # Flat, numeric-only file so `dvc metrics show` stays readable.
    metrics = {
        "accuracy": champion_metrics["accuracy"],
        "baseline_accuracy": baseline_accuracy,
        "accuracy_vs_baseline": champion_metrics["accuracy"] - baseline_accuracy,
        "precision": champion_metrics["precision"],
        "recall": champion_metrics["recall"],
        "f1": champion_metrics["f1"],
        "roc_auc": champion_metrics["roc_auc"],
        "true_negatives": champion_metrics["true_negatives"],
        "false_positives": champion_metrics["false_positives"],
        "false_negatives": champion_metrics["false_negatives"],
        "true_positives": champion_metrics["true_positives"],
        "decision_threshold": threshold,
        "champion_cv_score": champion_info["best_cv_score"],
        "champion_training_score_pct": criteria["training_score_pct"],
        "champion_validation_score_pct": criteria["validation_score_pct"],
        "champion_score_gap_pct": criteria["score_gap_pct"],
        "champion_model_size_mb": criteria["model_size_mb"],
        "champion_training_time_seconds": criteria["training_time_seconds"],
        "champion_prediction_time_ms": criteria["prediction_time_ms"],
        "test_vs_validation_gap_pct": criteria["validation_score_pct"] - test_primary_pct,
    }

    # Everything else (names, per-model comparison, per-class reports).
    details = {
        "champion_model": champion_name,
        "primary_metric": metric,
        "decision_threshold": threshold,
        "threshold_note": (
            "Threshold applies to models with predict_proba. SVC uses its own "
            "decision function (threshold 0)."
        ),
        "selection_basis": (
            f"automated multi-criteria selection: {metric} gap strictly below "
            f"{policy['max_score_gap_pct (strictly below)']}%, then highest validation "
            f"{metric} (within tolerance), then smaller model size, lower training "
            "time and lower prediction time"
        ),
        "selection_explanation": champion_info["explanation"],
        "selection_policy": policy,
        "selection_comparison": {
            name: {
                k: selection[name][k]
                for k in (
                    "model_size_mb",
                    "training_time_seconds",
                    "prediction_time_ms",
                    "training_score_pct",
                    "validation_score_pct",
                    "score_gap_pct",
                    "eligible",
                    "status",
                )
            }
            for name in MODEL_NAMES
        },
        "all_models_test_metrics": all_results,
        "champion_confusion_matrix": {
            "labels": ["No churn (0)", "Churn (1)"],
            "matrix": [
                [champion_metrics["true_negatives"], champion_metrics["false_positives"]],
                [champion_metrics["false_negatives"], champion_metrics["true_positives"]],
            ],
        },
        "champion_classification_report": detailed_report(
            champion, X_test, y_test, threshold
        ),
    }

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)
    with open(DETAILS_PATH, "w", encoding="utf-8") as file:
        json.dump(details, file, indent=4)

    mlflow.set_experiment(config["experiment_name"])
    with mlflow.start_run(run_name="champion_evaluation"):
        mlflow.log_param("champion_model", champion_name)
        mlflow.log_param("primary_metric", metric)
        mlflow.log_param("decision_threshold", threshold)
        mlflow.log_param("selection_method", "multi_criteria_gap_score_size_time")
        mlflow.log_metrics({
            "test_accuracy": champion_metrics["accuracy"],
            "test_precision": champion_metrics["precision"],
            "test_recall": champion_metrics["recall"],
            "test_f1": champion_metrics["f1"],
            "test_roc_auc": champion_metrics["roc_auc"],
            "baseline_accuracy": baseline_accuracy,
            "champion_training_score_pct": criteria["training_score_pct"],
            "champion_validation_score_pct": criteria["validation_score_pct"],
            "champion_score_gap_pct": criteria["score_gap_pct"],
            "champion_model_size_mb": criteria["model_size_mb"],
            "champion_training_time_seconds": criteria["training_time_seconds"],
            "champion_prediction_time_ms": criteria["prediction_time_ms"],
        })
        mlflow.log_artifact(str(METRICS_PATH))
        mlflow.log_artifact(str(DETAILS_PATH))
        mlflow.log_artifact(str(SELECTION_PATH))
        if COMPARISON_CSV_PATH.exists():
            mlflow.log_artifact(str(COMPARISON_CSV_PATH))

    print(f"Champion model: {champion_name}")
    print(f"Why: {champion_info['explanation']}")
    print(f"Validation {metric}: {criteria['validation_score_pct']:.2f}%  "
          f"Gap: {criteria['score_gap_pct']:.2f}pp")
    print(f"Test accuracy: {champion_metrics['accuracy']:.4f} "
          f"(baseline {baseline_accuracy:.4f})")
    print(f"Test precision: {champion_metrics['precision']:.4f}  "
          f"recall: {champion_metrics['recall']:.4f}  "
          f"F1: {champion_metrics['f1']:.4f}  "
          f"ROC-AUC: {champion_metrics['roc_auc']:.4f}")
    print(f"Confusion matrix [[TN, FP], [FN, TP]]: "
          f"{details['champion_confusion_matrix']['matrix']}")
    print(f"Metrics saved to: {METRICS_PATH}")


if __name__ == "__main__":
    main()