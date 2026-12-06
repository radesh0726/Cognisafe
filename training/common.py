"""Shared helpers for the training scripts. Run all scripts from the project root."""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))  # lets us import app.ml.feature_extraction

RAW_DIR = ROOT / "datasets" / "raw"
PROCESSED_DIR = ROOT / "datasets" / "processed"
MODELS_DIR = ROOT / "models"

RAW_URL_CSV = RAW_DIR / "PhiUSIIL_Phishing_URL_Dataset.csv"
CLEAN_URL_CSV = PROCESSED_DIR / "url_clean.csv"
URL_REPORT_JSON = PROCESSED_DIR / "url_data_report.json"
URL_MODEL_PATH = MODELS_DIR / "url_model.joblib"
URL_METRICS_PATH = MODELS_DIR / "url_model_metrics.json"

RANDOM_SEED = 42
THRESHOLD = 0.5  # score at or above this means "phishing"


def featurize(urls: list[str]) -> np.ndarray:
    """Turn URLs into the feature matrix, using the SAME code as the live scanner."""
    from app.ml.feature_extraction import features_vector

    rows = []
    for i, url in enumerate(urls, 1):
        rows.append(features_vector(url))
        if i % 50_000 == 0:
            print(f"  featurized {i:,}/{len(urls):,}")
    return np.asarray(rows, dtype=float)


def compute_metrics(y_true, y_score, threshold: float = THRESHOLD) -> dict:
    """Positive class = phishing (1). All numbers are measured, never assumed."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    try:
        auc = float(roc_auc_score(y_true, y_score))
    except ValueError:  # only one class present
        auc = None
    return {
        "n": int(len(y_true)),
        "threshold": threshold,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": auc,
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else None,
        "false_negative_rate": float(fn / (fn + tp)) if (fn + tp) else None,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def print_metrics(title: str, m: dict) -> None:
    print(f"\n=== {title} (n={m['n']:,}) ===")
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc",
                "false_positive_rate", "false_negative_rate"):
        value = m[key]
        print(f"  {key:<22} {value:.4f}" if value is not None else f"  {key:<22} n/a")
    c = m["confusion_matrix"]
    print("  confusion matrix (rows = actual, columns = predicted)")
    print("                      legit   phishing")
    print(f"    actual legit   {c['tn']:>8,} {c['fp']:>10,}")
    print(f"    actual phish   {c['fn']:>8,} {c['tp']:>10,}")