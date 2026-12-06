"""Trains and compares URL phishing classifiers, then saves the best one.

Run from the project root:  python training\\train_url_model.py

Model selection uses the VALIDATION split only. The TEST split is scored once,
for the selected model, after the choice has been made.
"""
import json
import platform
import sys
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import common
from common import (
    CLEAN_URL_CSV, MODELS_DIR, RANDOM_SEED, THRESHOLD, URL_METRICS_PATH,
    URL_MODEL_PATH, compute_metrics, featurize, print_metrics,
)
from app.ml.feature_extraction import FEATURE_NAMES


def build_candidates() -> dict:
    candidates = {
        "logistic_regression": Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
            n_jobs=-1, random_state=RANDOM_SEED,
        ),
    }
    try:
        from xgboost import XGBClassifier
        candidates["xgboost"] = XGBClassifier(
            n_estimators=400, max_depth=6, learning_rate=0.1, subsample=0.8,
            colsample_bytree=0.8, eval_metric="logloss", n_jobs=-1,
            random_state=RANDOM_SEED,
        )
    except Exception as exc:  # not installed, or its native library failed to load
        print(f"XGBoost is not available ({type(exc).__name__}); skipping it.")
    return candidates


def top_features(model, k: int = 10):
    estimator = model[-1] if isinstance(model, Pipeline) else model
    if hasattr(estimator, "feature_importances_"):
        values, kind = estimator.feature_importances_, "importance"
    elif hasattr(estimator, "coef_"):
        values, kind = np.abs(estimator.coef_[0]), "abs_standardized_coefficient"
    else:
        return None
    order = np.argsort(values)[::-1][:k]
    return {"kind": kind,
            "top": [{"feature": FEATURE_NAMES[i], "value": float(values[i])} for i in order]}


def fmt(value) -> str:
    return f"{value:>8.4f}" if value is not None else f"{'n/a':>8}"


def main() -> None:
    if not CLEAN_URL_CSV.exists():
        print(f"Prepared data not found: {CLEAN_URL_CSV}\nRun:  python training\\prepare_url_data.py")
        sys.exit(1)

    df = pd.read_csv(CLEAN_URL_CSV, encoding="utf-8")
    X, y = {}, {}
    for name in ("train", "val", "test"):
        part = df[df["split"] == name]
        print(f"Featurizing {name} split ({len(part):,} URLs)...")
        X[name] = featurize(part["url"].tolist())
        y[name] = part["is_phishing"].to_numpy()

    fitted, val_results = {}, {}
    for name, model in build_candidates().items():
        print(f"\nTraining {name}...")
        started = time.time()
        model.fit(X["train"], y["train"])
        print(f"  trained in {time.time() - started:.1f}s")
        fitted[name] = model
        val_results[name] = compute_metrics(y["val"], model.predict_proba(X["val"])[:, 1])

    print("\n" + "=" * 78)
    print("VALIDATION RESULTS (positive class = phishing)")
    print(f"{'model':<22}{'accuracy':>8}{'precision':>8}{'recall':>8}{'f1':>8}{'auc':>8}{'FPR':>8}{'FNR':>8}")
    for name, m in val_results.items():
        print(f"{name:<22}{fmt(m['accuracy'])}{fmt(m['precision'])}{fmt(m['recall'])}"
              f"{fmt(m['f1'])}{fmt(m['roc_auc'])}{fmt(m['false_positive_rate'])}"
              f"{fmt(m['false_negative_rate'])}")

    best = max(val_results, key=lambda n: val_results[n]["f1"])
    print(f"\nSelected model: {best}  (highest validation F1)")
    best_model = fitted[best]

    test_scores = best_model.predict_proba(X["test"])[:, 1]
    test_metrics = compute_metrics(y["test"], test_scores)
    print_metrics(f"TEST RESULTS for {best} (scored once, after selection)", test_metrics)

    # Subgroups: does performance depend on whether the URL has a path?
    has_path = X["test"][:, FEATURE_NAMES.index("path_depth")] > 0
    subgroups = {}
    for label, mask in (("url_has_path", has_path), ("url_has_no_path", ~has_path)):
        if mask.sum() == 0:
            continue
        sub = compute_metrics(y["test"][mask], test_scores[mask])
        sub["phishing_share"] = float(y["test"][mask].mean())
        subgroups[label] = sub
        print_metrics(f"TEST subgroup: {label}", sub)

    importances = top_features(best_model)
    if importances:
        print(f"\nTop features ({importances['kind']}):")
        for item in importances["top"]:
            print(f"  {item['feature']:<26} {item['value']:.4f}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    bundle = {
        "model": best_model,
        "model_name": best,
        "feature_names": FEATURE_NAMES,
        "threshold": THRESHOLD,
        "trained_at": trained_at,
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "dataset": "PhiUSIIL Phishing URL Dataset (UCI id 967, CC BY 4.0)",
        "random_seed": RANDOM_SEED,
    }
    joblib.dump(bundle, URL_MODEL_PATH)

    metrics_doc = {
        "trained_at": trained_at,
        "dataset": bundle["dataset"],
        "split_method": "grouped by registered domain; exact-URL duplicates removed",
        "split_rows": {k: int(len(v)) for k, v in y.items()},
        "feature_names": FEATURE_NAMES,
        "validation_metrics_all_models": val_results,
        "selected_model": {
            "name": best,
            "selection_rule": "highest validation F1 (phishing = positive class)",
            "test_metrics": test_metrics,
            "test_subgroups": subgroups,
            "feature_importance": importances,
        },
        "notes": [
            "Scores are NOT calibrated probabilities.",
            "Test data comes from the same collection as the training data, so real-world "
            "performance can be lower.",
            "The dataset's phishing share is far higher than real traffic; real-world precision "
            "will be lower than the test precision.",
        ],
        "versions": {"sklearn": sklearn.__version__, "python": platform.python_version()},
    }
    URL_METRICS_PATH.write_text(json.dumps(metrics_doc, indent=2), encoding="utf-8")

    print(f"\nSaved model:   {URL_MODEL_PATH}")
    print(f"Saved metrics: {URL_METRICS_PATH}")
    print("Restart the backend server so it loads the new model.")


if __name__ == "__main__":
    main()