"""Data drift monitoring module for production inference tracking.

Compares production inference logs against baseline training data.
  - numeric features     -> Kolmogorov-Smirnov (KS) two-sample test
  - categorical features -> chi-square test on category counts
Generates structured JSON metrics, an HTML dashboard and a Markdown alert.
"""
from pathlib import Path
import argparse
import datetime
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

REFERENCE_DATA_PATH = Path("data/processed/train.csv")
INFERENCE_LOG_PATH = Path("data/monitoring/inference_logs.csv")
REPORTS_DIR = Path("reports")
DRIFT_JSON_PATH = REPORTS_DIR / "drift_report.json"
DRIFT_HTML_PATH = REPORTS_DIR / "drift_report.html"
DRIFT_ALERT_MD_PATH = REPORTS_DIR / "drift_alert.md"

# Must match src/feature_engineering.py
NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
FEATURE_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS

LOG_COLUMNS = (
    ["timestamp"] + FEATURE_COLUMNS + ["predicted_class", "prob_Stay", "prob_Churn"]
)


def load_inference_logs(log_path: Path = INFERENCE_LOG_PATH) -> pd.DataFrame:
    """Load production inference logs with schema enforcement and error recovery."""
    if not log_path.exists() or log_path.stat().st_size == 0:
        return pd.DataFrame(columns=LOG_COLUMNS)

    try:
        df = pd.read_csv(log_path)
    except Exception:
        try:
            df = pd.read_csv(log_path, on_bad_lines="skip")
        except Exception:
            return pd.DataFrame(columns=LOG_COLUMNS)

    for col in LOG_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    return df


def log_inference(
    input_df: pd.DataFrame,
    prediction: str,
    probabilities: dict = None,
    log_path: Path = INFERENCE_LOG_PATH,
):
    """Append a single inference payload to the monitoring log."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    row_data = {"timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    for col in FEATURE_COLUMNS:
        value = input_df[col].iloc[0]
        row_data[col] = float(value) if col in NUMERIC_COLUMNS else value
    row_data["predicted_class"] = prediction
    row_data["prob_Stay"] = probabilities.get("Stay", np.nan) if probabilities else np.nan
    row_data["prob_Churn"] = probabilities.get("Churn", np.nan) if probabilities else np.nan

    df_row = pd.DataFrame([row_data], columns=LOG_COLUMNS)
    header = not log_path.exists() or log_path.stat().st_size == 0
    df_row.to_csv(log_path, mode="a", index=False, header=header)


def generate_sample_inferences(
    reference_df: pd.DataFrame,
    n_samples: int = 50,
    drift: bool = False,
    log_path: Path = INFERENCE_LOG_PATH,
):
    """Generate synthetic inference logs with the exact canonical schema.

    Normal traffic is resampled from the training data. Drifted traffic is
    shifted toward new, high-bill, month-to-month fiber customers.
    """
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(42)

    sample = (
        reference_df[FEATURE_COLUMNS]
        .sample(n=n_samples, replace=True, random_state=42)
        .reset_index(drop=True)
    )

    if drift:
        sample["tenure"] = (sample["tenure"] * 0.25).round()
        sample["MonthlyCharges"] = (sample["MonthlyCharges"] + 35).clip(upper=118.75)
        sample["TotalCharges"] = (sample["tenure"] * sample["MonthlyCharges"]).round(2)
        sample["Contract"] = "Month-to-month"
        sample["InternetService"] = "Fiber optic"
        sample["PaymentMethod"] = "Electronic check"
        sample["TechSupport"] = "No"

    # Mock probabilities (the real app logs the model's actual output).
    prob_churn = np.round(rng.uniform(0.60, 0.95, n_samples) if drift
                          else rng.beta(1.5, 4.0, n_samples), 4)
    sample["predicted_class"] = np.where(prob_churn >= 0.5, "Churn", "Stay")
    sample["prob_Churn"] = prob_churn
    sample["prob_Stay"] = np.round(1 - prob_churn, 4)
    sample["timestamp"] = [
        (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=i * 5)).isoformat()
        for i in range(n_samples)
    ]

    sample = sample[LOG_COLUMNS]
    sample.to_csv(log_path, mode="w", index=False, header=True)
    print(f"Generated {n_samples} sample inference logs (drift={drift}) at: {log_path}")
    return sample


def _numeric_test(ref, cur):
    ref_vals = pd.to_numeric(ref, errors="coerce").dropna().values
    cur_vals = pd.to_numeric(cur, errors="coerce").dropna().values
    if len(ref_vals) == 0 or len(cur_vals) == 0:
        return None
    stat, p_val = ks_2samp(ref_vals, cur_vals)
    return {
        "test": "Kolmogorov-Smirnov",
        "statistic": float(stat),
        "p_value": float(p_val),
        "reference_summary": f"{np.mean(ref_vals):.2f} (±{np.std(ref_vals):.2f})",
        "current_summary": f"{np.mean(cur_vals):.2f} (±{np.std(cur_vals):.2f})",
        "shift": f"{np.mean(cur_vals) - np.mean(ref_vals):+.2f}",
    }


def _categorical_test(ref, cur):
    ref = ref.dropna().astype(str)
    cur = cur.dropna().astype(str)
    if len(ref) == 0 or len(cur) == 0:
        return None
    ref_counts, cur_counts = ref.value_counts(), cur.value_counts()
    table = pd.concat([ref_counts, cur_counts], axis=1).fillna(0)
    if table.shape[0] < 2:  # a single category on both sides: nothing can differ
        stat, p_val = 0.0, 1.0
    else:
        stat, p_val, _, _ = chi2_contingency(table.values)

    ref_top, cur_top = ref_counts.idxmax(), cur_counts.idxmax()
    return {
        "test": "Chi-square",
        "statistic": float(stat),
        "p_value": float(p_val),
        "reference_summary": f"{ref_top} ({ref_counts.max() / len(ref):.0%})",
        "current_summary": f"{cur_top} ({cur_counts.max() / len(cur):.0%})",
        "shift": "top category changed" if ref_top != cur_top else "same top category",
    }


def analyze_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    p_value_threshold: float = 0.05,
    dataset_drift_threshold: float = 0.5,
) -> dict:
    """Run a statistical test per feature to detect data drift."""
    features_report = {}
    drifted_count = 0

    for col in FEATURE_COLUMNS:
        if col not in reference_df.columns or col not in current_df.columns:
            continue

        if col in NUMERIC_COLUMNS:
            result = _numeric_test(reference_df[col], current_df[col])
        else:
            result = _categorical_test(reference_df[col], current_df[col])
        if result is None:
            continue

        is_drift = bool(result["p_value"] < p_value_threshold)
        drifted_count += int(is_drift)
        features_report[col] = {
            "drift_detected": is_drift,
            "threshold": p_value_threshold,
            **result,
        }

    total_features = len(features_report)
    drift_share = (drifted_count / total_features) if total_features > 0 else 0.0

    return {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "reference_samples": len(reference_df),
        "current_samples": len(current_df),
        "total_features": total_features,
        "drifted_features": drifted_count,
        "drift_share_pct": round(drift_share * 100, 2),
        "dataset_drift_detected": bool(drift_share >= dataset_drift_threshold),
        "dataset_drift_threshold_pct": round(dataset_drift_threshold * 100, 2),
        "features": features_report,
    }


def render_html_report(report: dict, output_path: Path = DRIFT_HTML_PATH):
    """Render a standalone HTML dashboard for the drift analysis."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    status_color = "#ef4444" if report["dataset_drift_detected"] else "#10b981"
    status_text = "DRIFT DETECTED" if report["dataset_drift_detected"] else "DISTRIBUTION HEALTHY"

    cards_html = ""
    for feat, data in report["features"].items():
        feat_color = "#ef4444" if data["drift_detected"] else "#10b981"
        feat_status = "DRIFT" if data["drift_detected"] else "PASS"
        cards_html += f"""
        <div style="border:1px solid #e2e8f0;border-radius:8px;padding:16px;margin-bottom:12px;background:white;">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
                <strong style="font-size:16px;color:#1e293b;">{feat}
                    <span style="font-weight:normal;color:#64748b;font-size:12px;">({data['test']})</span></strong>
                <span style="background:{feat_color};color:white;padding:3px 10px;border-radius:12px;font-weight:bold;font-size:12px;">{feat_status}</span>
            </div>
            <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:8px;font-size:13px;color:#64748b;">
                <div>p-value: <b style="color:#0f172a;">{data['p_value']:.4f}</b></div>
                <div>Statistic: <b style="color:#0f172a;">{data['statistic']:.4f}</b></div>
                <div>Reference: <b style="color:#0f172a;">{data['reference_summary']}</b></div>
                <div>Production: <b style="color:#0f172a;">{data['current_summary']}</b></div>
            </div>
        </div>
        """

    html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>MLOps Data Drift Monitoring</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:#f8fafc; margin:0; padding:24px; color:#1e293b; }}
        .container {{ max-width: 900px; margin: 0 auto; }}
        .header {{ background:white; padding:24px; border-radius:12px; border:1px solid #e2e8f0; margin-bottom:24px; }}
        .badge {{ display:inline-block; padding:6px 14px; border-radius:16px; color:white; font-weight:bold; font-size:14px; background:{status_color}; }}
        .stats {{ display:grid; grid-template-columns:repeat(4,1fr); gap:16px; margin-top:16px; }}
        .stat-card {{ background:#f1f5f9; padding:12px; border-radius:8px; text-align:center; }}
        .stat-num {{ font-size:20px; font-weight:bold; color:#0f172a; }}
        .stat-label {{ font-size:12px; color:#64748b; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <div style="display:flex;justify-content:space-between;align-items:center;">
                <div>
                    <h1 style="margin:0 0 6px 0;font-size:24px;">📉 Churn Model: Production Data Drift Report</h1>
                    <div style="color:#64748b;font-size:13px;">Analyzed at: {report['timestamp']}</div>
                </div>
                <div class="badge">{status_text}</div>
            </div>
            <div class="stats">
                <div class="stat-card"><div class="stat-num">{report['reference_samples']}</div><div class="stat-label">Reference Samples</div></div>
                <div class="stat-card"><div class="stat-num">{report['current_samples']}</div><div class="stat-label">Production Logs</div></div>
                <div class="stat-card"><div class="stat-num">{report['drifted_features']} / {report['total_features']}</div><div class="stat-label">Drifted Features</div></div>
                <div class="stat-card"><div class="stat-num">{report['drift_share_pct']}%</div><div class="stat-label">Drift Share</div></div>
            </div>
        </div>
        <h2 style="font-size:18px;margin-bottom:12px;">Feature Drift Tests (Kolmogorov-Smirnov for numeric, chi-square for categorical)</h2>
        {cards_html}
    </div>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")


def generate_alert_markdown(report: dict, output_path: Path = DRIFT_ALERT_MD_PATH) -> str:
    """Generate a Markdown incident report for GitHub Issues, Slack, or Step Summary."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    drift_header = (
        "🚨 **HIGH PRIORITY: PRODUCTION DATA DRIFT DETECTED**"
        if report["dataset_drift_detected"]
        else "✅ **PRODUCTION DATA DISTRIBUTION HEALTHY**"
    )

    rows = []
    for feat, data in report["features"].items():
        status = "⚠️ **DRIFT**" if data["drift_detected"] else "✅ OK"
        rows.append(
            f"| `{feat}` | {data['test']} | {status} | `{data['p_value']:.4f}` | "
            f"`{data['statistic']:.4f}` | `{data['reference_summary']}` | "
            f"`{data['current_summary']}` | `{data['shift']}` |"
        )
    table_content = "\n".join(rows)

    action_text = (
        "⚠️ **Continuous Training Required:** Production feature distributions have deviated "
        "significantly from the baseline training distribution. Collect recent labelled data, "
        "retrain with `dvc repro`, and let the quality gate evaluate the new champion."
        if report["dataset_drift_detected"]
        else "✅ **No Action Needed:** Production traffic matches the reference baseline "
             "distribution within statistical tolerance."
    )

    md = f"""# {drift_header}

### 📊 Monitoring Summary
- **Evaluation Timestamp:** `{report['timestamp']}`
- **Drifted Features:** **{report['drifted_features']} of {report['total_features']}** ({report['drift_share_pct']}%)
- **Dataset Drift Threshold:** `{report['dataset_drift_threshold_pct']}%`
- **Reference Training Samples:** `{report['reference_samples']}`
- **Production Inference Samples:** `{report['current_samples']}`

### 🔬 Statistical Tests: Kolmogorov-Smirnov (numeric) and Chi-square (categorical)
| Feature | Test | Status | p-value | Statistic | Reference | Production | Shift |
|---|---|---|---|---|---|---|---|
{table_content}

---
### ⚙️ Action & Continuous Training Status
{action_text}
"""
    output_path.write_text(md, encoding="utf-8")
    return md


def send_drift_alert(report: dict, webhook_url: str = None) -> bool:
    """Send a webhook alert to Slack, Discord or Teams if configured and drift detected."""
    import os
    import urllib.request

    if not report.get("dataset_drift_detected"):
        return False

    target_url = webhook_url or os.getenv("ALERT_WEBHOOK_URL") or os.getenv("SLACK_WEBHOOK_URL")
    if not target_url:
        print("Note: No ALERT_WEBHOOK_URL configured. Markdown alert generated at reports/drift_alert.md.")
        return False

    payload = {
        "text": (
            f"🚨 *[MLOps Alert] Churn model: production data drift detected!*\n"
            f"• Drifted Features: {report['drifted_features']}/{report['total_features']} "
            f"({report['drift_share_pct']}%)\n"
            f"• Action: retrain with `dvc repro` and review the new champion."
        )
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(target_url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            print(f"Alert successfully delivered to webhook (HTTP {resp.status}).")
            return 200 <= resp.status < 300
    except Exception as e:
        print(f"Warning: Failed to deliver alert to webhook: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Check production data drift against baseline training data.")
    parser.add_argument("--reference", type=Path, default=REFERENCE_DATA_PATH, help="Path to reference training CSV.")
    parser.add_argument("--logs", type=Path, default=INFERENCE_LOG_PATH, help="Path to production inference logs CSV.")
    parser.add_argument("--generate-sample-data", action="store_true", help="Generate synthetic inference logs.")
    parser.add_argument("--simulate-drift", action="store_true", help="Simulate drifted traffic for demonstration.")
    parser.add_argument("--fail-on-drift", action="store_true", help="Exit with code 1 if dataset drift is detected.")
    parser.add_argument("--webhook-url", type=str, default=None, help="Optional Slack/Discord webhook URL.")
    args = parser.parse_args()

    if not args.reference.exists():
        fallback = Path("data/ingested/telco.csv")
        if fallback.exists():
            ref_df = pd.read_csv(fallback)
        else:
            print(f"Error: Reference training data not found at {args.reference}. Run dvc repro first.")
            sys.exit(1)
    else:
        ref_df = pd.read_csv(args.reference)

    logs_df = load_inference_logs(args.logs)
    if len(logs_df) < 5 or args.generate_sample_data or args.simulate_drift:
        if not (args.generate_sample_data or args.simulate_drift):
            print(f"Inference log file {args.logs} is empty or has < 5 entries. Auto-generating sample traffic...")
        logs_df = generate_sample_inferences(
            ref_df, n_samples=50, drift=args.simulate_drift, log_path=args.logs
        )

    report = analyze_drift(ref_df, logs_df)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(DRIFT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    render_html_report(report, DRIFT_HTML_PATH)
    generate_alert_markdown(report, DRIFT_ALERT_MD_PATH)

    if report["dataset_drift_detected"]:
        send_drift_alert(report, webhook_url=args.webhook_url)

    print("\n=== Data Drift Monitoring Report ===")
    print(f"Status: {'DRIFT DETECTED ⚠️' if report['dataset_drift_detected'] else 'DISTRIBUTION HEALTHY ✅'}")
    print(f"Drifted features: {report['drifted_features']} / {report['total_features']} ({report['drift_share_pct']}%)")
    for feat, data in report["features"].items():
        flag = "DRIFT" if data["drift_detected"] else "OK"
        print(f"  - {feat:17s}: [{flag}] {data['test']:18s} p-val={data['p_value']:.4f}")
    print(f"\nSaved JSON report: {DRIFT_JSON_PATH}")
    print(f"Saved HTML report: {DRIFT_HTML_PATH}")
    print(f"Saved Alert Markdown: {DRIFT_ALERT_MD_PATH}")

    if args.fail_on_drift and report["dataset_drift_detected"]:
        print("\nQuality Gate Error: Production data drift exceeds threshold!")
        sys.exit(1)


if __name__ == "__main__":
    main()