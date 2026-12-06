"""Shared helpers for the message-model training scripts. Run scripts from the project root."""
import numpy as np
from sklearn.metrics import (
    accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score,
)

# Importing common also puts backend/ on sys.path.
from common import MODELS_DIR, PROCESSED_DIR, RANDOM_SEED, RAW_DIR, ROOT  # noqa: F401

EMAIL_RAW_DIR = RAW_DIR / "email"
SMS_RAW_CSV = RAW_DIR / "sms_spam_collection.csv"
SMS_RAW_TSV = RAW_DIR / "SMSSpamCollection"  # manual-download fallback
CLEAN_TEXT_CSV = PROCESSED_DIR / "text_clean.csv"
TEXT_REPORT_JSON = PROCESSED_DIR / "text_data_report.json"
TEXT_MODEL_PATH = MODELS_DIR / "text_model.joblib"
TEXT_METRICS_PATH = MODELS_DIR / "text_model_metrics.json"

ALLOWED_LABELS = ("legitimate", "spam", "phishing")


def scam_vs_legit(y_true, proba, classes) -> dict:
    """Collapses the classes into 'legitimate' vs 'anything else' (spam or phishing).

    A message counts as flagged when the model's top class is not 'legitimate',
    which is exactly the rule the scanner uses. Positive class = flagged.
    """
    classes = list(classes)
    proba = np.asarray(proba)
    y_true = np.asarray(y_true)
    legit = classes.index("legitimate")
    predicted = np.asarray(classes)[proba.argmax(axis=1)]
    y_bin = (y_true != "legitimate").astype(int)
    p_bin = (predicted != "legitimate").astype(int)
    tn, fp, fn, tp = confusion_matrix(y_bin, p_bin, labels=[0, 1]).ravel()
    try:
        auc = float(roc_auc_score(y_bin, 1.0 - proba[:, legit]))
    except ValueError:  # only one class present
        auc = None
    return {
        "n": int(len(y_true)),
        "precision": float(tp / (tp + fp)) if (tp + fp) else None,
        "recall": float(tp / (tp + fn)) if (tp + fn) else None,
        "f1": float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else None,
        "roc_auc": auc,
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else None,
        "false_negative_rate": float(fn / (fn + tp)) if (fn + tp) else None,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def compute_text_metrics(y_true, proba, classes) -> dict:
    classes = list(classes)
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    predicted = np.asarray(classes)[proba.argmax(axis=1)]
    mp, mr, mf, _ = precision_recall_fscore_support(
        y_true, predicted, labels=classes, average="macro", zero_division=0)
    pp, pr, pf, support = precision_recall_fscore_support(
        y_true, predicted, labels=classes, zero_division=0)
    return {
        "n": int(len(y_true)),
        "classes": classes,
        "accuracy": float(accuracy_score(y_true, predicted)),
        "macro_precision": float(mp),
        "macro_recall": float(mr),
        "macro_f1": float(mf),
        "per_class": {
            c: {"precision": float(pp[i]), "recall": float(pr[i]),
                "f1": float(pf[i]), "support": int(support[i])}
            for i, c in enumerate(classes)
        },
        "confusion_matrix": confusion_matrix(y_true, predicted, labels=classes).tolist(),
        "scam_vs_legitimate": scam_vs_legit(y_true, proba, classes),
    }


def _fmt(value) -> str:
    return f"{value:.4f}" if value is not None else "n/a"


def print_text_metrics(title: str, m: dict) -> None:
    classes = m["classes"]
    print(f"\n=== {title} (n={m['n']:,}) ===")
    print(f"  accuracy        {_fmt(m['accuracy'])}")
    print(f"  macro precision {_fmt(m['macro_precision'])}")
    print(f"  macro recall    {_fmt(m['macro_recall'])}")
    print(f"  macro F1        {_fmt(m['macro_f1'])}")
    print(f"\n  {'class':<12}{'precision':>10}{'recall':>10}{'f1':>10}{'support':>10}")
    for c in classes:
        s = m["per_class"][c]
        print(f"  {c:<12}{s['precision']:>10.4f}{s['recall']:>10.4f}{s['f1']:>10.4f}{s['support']:>10,}")
    print("\n  confusion matrix (rows = actual, columns = predicted)")
    print("  " + " " * 12 + "".join(f"{c:>12}" for c in classes))
    for c, row in zip(classes, m["confusion_matrix"]):
        print(f"  {c:<12}" + "".join(f"{v:>12,}" for v in row))
    b = m["scam_vs_legitimate"]
    print("\n  scam-vs-legitimate view (flagged = spam or phishing)")
    print(f"    precision {_fmt(b['precision'])}   recall {_fmt(b['recall'])}   f1 {_fmt(b['f1'])}   "
          f"roc_auc {_fmt(b['roc_auc'])}")
    print(f"    false positive rate {_fmt(b['false_positive_rate'])}  (legitimate messages wrongly flagged)")
    print(f"    false negative rate {_fmt(b['false_negative_rate'])}  (scams missed)")