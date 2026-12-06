""""Re-measures a saved model on a split of the prepared data.

Run from the project root:
  python training\\evaluate_models.py                  (URL model, test split)
  python training\\evaluate_models.py --model text     (message model)
  python training\\evaluate_models.py --split val

Tip: don't tune your model by repeatedly looking at the test split.
"""
import argparse
import json
import sys

import joblib
import pandas as pd

import common
from common import (
    CLEAN_URL_CSV, URL_METRICS_PATH, URL_MODEL_PATH, compute_metrics,
    featurize, print_metrics,
)
from text_common import (
    CLEAN_TEXT_CSV, TEXT_METRICS_PATH, TEXT_MODEL_PATH, compute_text_metrics,
    print_text_metrics,
)


def evaluate_url(split: str) -> None:
    from app.ml.feature_extraction import FEATURE_NAMES

    if not URL_MODEL_PATH.exists():
        print("No trained URL model. Run:  python training\\train_url_model.py")
        sys.exit(1)
    if not CLEAN_URL_CSV.exists():
        print("Prepared data not found. Run:  python training\\prepare_url_data.py")
        sys.exit(1)
    bundle = joblib.load(URL_MODEL_PATH)  # only load model files you trained yourself
    if bundle.get("feature_names") != FEATURE_NAMES:
        print("The model was trained with a different feature set. Retrain it.")
        sys.exit(1)

    df = pd.read_csv(CLEAN_URL_CSV, encoding="utf-8")
    part = df[df["split"] == split]
    print(f"Featurizing {len(part):,} URLs from the '{split}' split...")
    scores = bundle["model"].predict_proba(featurize(part["url"].tolist()))[:, 1]
    metrics = compute_metrics(part["is_phishing"].to_numpy(), scores, bundle.get("threshold", 0.5))
    print_metrics(f"{bundle['model_name']} on '{split}'", metrics)

    if split == "test" and URL_METRICS_PATH.exists():
        saved = json.loads(URL_METRICS_PATH.read_text(encoding="utf-8"))
        saved_f1 = saved["selected_model"]["test_metrics"]["f1"]
        print(f"\nF1 recorded at training time: {saved_f1:.4f}   F1 now: {metrics['f1']:.4f}")
        print("These should match; if not, the data or feature code changed since training.")


def evaluate_text(split: str) -> None:
    from app.ml.text_preprocessing import PREPROCESS_VERSION, clean_text

    if not TEXT_MODEL_PATH.exists():
        print("No trained text model. Run:  python training\\train_text_model.py")
        sys.exit(1)
    if not CLEAN_TEXT_CSV.exists():
        print("Prepared data not found. Run:  python training\\prepare_text_data.py")
        sys.exit(1)
    bundle = joblib.load(TEXT_MODEL_PATH)  # only load model files you trained yourself
    if bundle.get("preprocess_version") != PREPROCESS_VERSION:
        print("The model was trained with different text cleaning. Retrain it.")
        sys.exit(1)

    df = pd.read_csv(CLEAN_TEXT_CSV, encoding="utf-8")
    part = df[df["split"] == split]
    print(f"Scoring {len(part):,} messages from the '{split}' split...")
    proba = bundle["model"].predict_proba([clean_text(t) for t in part["text"]])
    metrics = compute_text_metrics(part["label"].to_numpy(), proba, bundle["classes"])
    print_text_metrics(f"{bundle['model_name']} on '{split}'", metrics)

    if split == "test" and TEXT_METRICS_PATH.exists():
        saved = json.loads(TEXT_METRICS_PATH.read_text(encoding="utf-8"))
        saved_f1 = saved["selected_model"]["test_metrics"]["macro_f1"]
        print(f"\nMacro F1 recorded at training time: {saved_f1:.4f}   now: {metrics['macro_f1']:.4f}")
        print("These should match; if not, the data or cleaning code changed since training.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["url", "text"], default="url")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    args = parser.parse_args()
    (evaluate_url if args.model == "url" else evaluate_text)(args.split)


if __name__ == "__main__":
    main()