"""Trains and compares message classifiers, then saves the best one.

Run from the project root:  python training\\train_text_model.py

Models are compared on the VALIDATION split (by macro F1). The TEST split is
scored once, for the selected model, after the choice is made.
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
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight

import common
from text_common import (
    CLEAN_TEXT_CSV, MODELS_DIR, RANDOM_SEED, TEXT_METRICS_PATH, TEXT_MODEL_PATH,
    compute_text_metrics, print_text_metrics, scam_vs_legit,
)
from app.ml.text_preprocessing import PREPROCESS_VERSION, clean_text


def build_features() -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(
            token_pattern=r"(?u)\b\w+\b|[£$€₹%!?]", ngram_range=(1, 2), min_df=2,
            max_features=100_000, sublinear_tf=True, lowercase=False)),
        ("char", TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=3,
            max_features=150_000, sublinear_tf=True, lowercase=False)),
    ])


def build_candidates() -> dict:
    return {
        "logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "naive_bayes": MultinomialNB(alpha=0.1),
        "linear_svm": CalibratedClassifierCV(
            LinearSVC(class_weight="balanced", max_iter=5000), cv=3),
    }


def top_terms(lr_model, features, classes, k: int = 8):
    """Words that push the logistic regression toward each non-legitimate class."""
    names = np.asarray(features.get_feature_names_out())
    word_idx = np.flatnonzero([n.startswith("word__") for n in names])
    coef = lr_model.coef_
    rows = {classes[1]: coef[0]} if coef.shape[0] == 1 else {
        c: coef[i] for i, c in enumerate(classes)}
    out = {}
    for label, weights in rows.items():
        if label == "legitimate":
            continue
        order = word_idx[np.argsort(weights[word_idx])[::-1][:k]]
        out[label] = [{"term": names[i].split("__", 1)[1], "weight": float(weights[i])} for i in order]
    return out


def main() -> None:
    if not CLEAN_TEXT_CSV.exists():
        print(f"Prepared data not found: {CLEAN_TEXT_CSV}\nRun:  python training\\prepare_text_data.py")
        sys.exit(1)

    df = pd.read_csv(CLEAN_TEXT_CSV, encoding="utf-8")
    parts = {name: df[df["split"] == name].reset_index(drop=True) for name in ("train", "val", "test")}
    cleaned = {name: [clean_text(t) for t in part["text"]] for name, part in parts.items()}
    y = {name: part["label"].to_numpy() for name, part in parts.items()}

    print("Fitting TF-IDF features on the training split...")
    features = build_features()
    X_train = features.fit_transform(cleaned["train"])
    X_val = features.transform(cleaned["val"])
    X_test = features.transform(cleaned["test"])
    print(f"  {X_train.shape[1]:,} features")

    sample_weight = compute_sample_weight("balanced", y["train"])
    fitted, val_results = {}, {}
    for name, model in build_candidates().items():
        print(f"\nTraining {name}...")
        started = time.time()
        if name == "naive_bayes":
            model.fit(X_train, y["train"], sample_weight=sample_weight)
        else:
            model.fit(X_train, y["train"])
        print(f"  trained in {time.time() - started:.1f}s")
        fitted[name] = model
        val_results[name] = compute_text_metrics(y["val"], model.predict_proba(X_val), model.classes_)

    print("\n" + "=" * 86)
    print("VALIDATION RESULTS")
    print(f"{'model':<22}{'accuracy':>9}{'macroP':>9}{'macroR':>9}{'macroF1':>9}"
          f"{'scamFPR':>9}{'scamFNR':>9}")
    for name, m in val_results.items():
        b = m["scam_vs_legitimate"]
        fpr = b["false_positive_rate"]
        fnr = b["false_negative_rate"]
        print(f"{name:<22}{m['accuracy']:>9.4f}{m['macro_precision']:>9.4f}{m['macro_recall']:>9.4f}"
              f"{m['macro_f1']:>9.4f}{(fpr if fpr is not None else float('nan')):>9.4f}"
              f"{(fnr if fnr is not None else float('nan')):>9.4f}")

    best = max(val_results, key=lambda n: val_results[n]["macro_f1"])
    best_model = fitted[best]
    classes = [str(c) for c in best_model.classes_]
    print(f"\nSelected model: {best}  (highest validation macro F1)")

    test_proba = best_model.predict_proba(X_test)
    test_metrics = compute_text_metrics(y["test"], test_proba, classes)
    print_text_metrics(f"TEST RESULTS for {best} (scored once, after selection)", test_metrics)

    majority_share = float(pd.Series(y["test"]).value_counts(normalize=True).max())
    print(f"\n  For context: always guessing the most common class scores accuracy {majority_share:.4f}")

    predicted = np.asarray(classes)[test_proba.argmax(axis=1)]
    per_source = {}
    for source in sorted(parts["test"]["source"].unique()):
        mask = (parts["test"]["source"] == source).to_numpy()
        sub = scam_vs_legit(y["test"][mask], test_proba[mask], classes)
        sub["accuracy"] = float((predicted[mask] == y["test"][mask]).mean())
        per_source[source] = sub
        print(f"\n  source '{source}': n={sub['n']:,} accuracy={sub['accuracy']:.4f} "
              f"FPR={sub['false_positive_rate']} FNR={sub['false_negative_rate']}")

    terms = top_terms(fitted["logistic_regression"], features,
                      [str(c) for c in fitted["logistic_regression"].classes_])
    print("\nTop words pushing toward each class (logistic regression, for interpretation):")
    for label, items in terms.items():
        print(f"  {label}: " + ", ".join(f"{i['term']} ({i['weight']:.2f})" for i in items))
    print("  If 'urltoken' is near the top, the model is leaning on 'contains a link'.")

    pipeline = Pipeline([("features", features), ("clf", best_model)])
    check = pipeline.predict_proba(cleaned["test"][:50])
    assert np.allclose(check, best_model.predict_proba(X_test[:50])), "Saved pipeline disagrees with the model."

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    sources = sorted(df["source"].unique())
    joblib.dump({
        "model": pipeline,
        "model_name": best,
        "classes": classes,
        "preprocess_version": PREPROCESS_VERSION,
        "trained_at": trained_at,
        "sources": sources,
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "random_seed": RANDOM_SEED,
    }, TEXT_MODEL_PATH)

    TEXT_METRICS_PATH.write_text(json.dumps({
        "trained_at": trained_at,
        "sources": sources,
        "classes": classes,
        "split_rows": {k: int(len(v)) for k, v in parts.items()},
        "validation_metrics_all_models": val_results,
        "selected_model": {
            "name": best,
            "selection_rule": "highest validation macro F1",
            "test_metrics": test_metrics,
            "test_by_source": per_source,
            "majority_class_accuracy_on_test": majority_share,
            "top_terms_logistic_regression": terms,
        },
        "notes": [
            "Scores are NOT calibrated probabilities.",
            "The default data is SMS only; it does not represent email or modern smishing well.",
            "Test data comes from the same collection as the training data, so real-world "
            "performance can be lower.",
        ],
        "versions": {"sklearn": sklearn.__version__, "python": platform.python_version()},
    }, indent=2), encoding="utf-8")

    print(f"\nSaved model:   {TEXT_MODEL_PATH}")
    print(f"Saved metrics: {TEXT_METRICS_PATH}")
    print("Restart the backend server so it loads the new model.")


if __name__ == "__main__":
    main()