"""Cleans the message data and makes the train/val/test split.

Run from the project root:  python training\\prepare_text_data.py

Sources used: the SMS Spam Collection (ham -> legitimate) plus any CSV files in
datasets\\raw\\email\\ (made with import_email_csv.py).
Output: datasets\\processed\\text_clean.csv (text, label, source, split)
"""
import json
import re
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

import common
from text_common import (
    ALLOWED_LABELS, CLEAN_TEXT_CSV, EMAIL_RAW_DIR, PROCESSED_DIR, RANDOM_SEED,
    SMS_RAW_CSV, TEXT_REPORT_JSON,
)

_DIGITS = re.compile(r"\d+")
_SPACES = re.compile(r"\s+")


def dedup_key(text: str) -> str:
    """Texts that differ only by case, spacing or digits count as duplicates."""
    return _SPACES.sub(" ", _DIGITS.sub("0", text.lower())).strip()[:1000]


def stratify_key(frame: pd.DataFrame, minimum: int):
    for key in (frame["label"] + "|" + frame["source"], frame["label"]):
        if key.value_counts().min() >= minimum:
            return key
    return None


def main() -> None:
    frames = []
    if SMS_RAW_CSV.exists():
        sms = pd.read_csv(SMS_RAW_CSV, encoding="utf-8")
        sms["label"] = sms["label"].astype(str).str.strip().str.lower().map(
            {"ham": "legitimate", "spam": "spam"})
        sms["source"] = "sms_uci"
        frames.append(sms[["text", "label", "source"]])
    if EMAIL_RAW_DIR.exists():
        for path in sorted(EMAIL_RAW_DIR.glob("*.csv")):
            part = pd.read_csv(path, encoding="utf-8")
            if not {"text", "label", "source"} <= set(part.columns):
                print(f"Skipping {path.name}: needs columns text, label, source.")
                continue
            frames.append(part[["text", "label", "source"]])
    if not frames:
        print("No data found. Run:  python training\\download_text_datasets.py")
        sys.exit(1)

    df = pd.concat(frames, ignore_index=True)
    report = {"raw_rows": int(len(df))}

    df = df.dropna(subset=["text", "label"])
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    unknown = set(df["label"].unique()) - set(ALLOWED_LABELS)
    if unknown:
        print(f"Unexpected labels {unknown}. Allowed: {ALLOWED_LABELS}")
        sys.exit(1)
    df["text"] = df["text"].astype(str).str.strip()
    before = len(df)
    df = df[df["text"].str.len() >= 3]
    report["dropped_too_short"] = int(before - len(df))

    df["key"] = df["text"].map(dedup_key)
    counts = df.groupby("key")["label"].nunique()
    conflicting = set(counts[counts > 1].index)
    before = len(df)
    df = df[~df["key"].isin(conflicting)]
    report["dropped_conflicting_labels"] = int(before - len(df))
    before = len(df)
    df = df.drop_duplicates(subset="key").reset_index(drop=True)
    report["dropped_duplicates"] = int(before - len(df))

    label_counts = df["label"].value_counts()
    if len(label_counts) < 2 or "legitimate" not in label_counts or label_counts.min() < 20:
        print(f"Not enough data to train safely. Class counts: {label_counts.to_dict()}")
        sys.exit(1)

    # Source-confound check: a class that comes from only one source is dangerous.
    warnings = []
    if df["source"].nunique() >= 2:
        for label, n_sources in df.groupby("label")["source"].nunique().items():
            if n_sources == 1:
                only = df.loc[df["label"] == label, "source"].iloc[0]
                warnings.append(
                    f"Class '{label}' comes only from source '{only}'. The model may learn to "
                    "recognise the source (length, style, era) instead of the scam itself."
                )
    report["source_confound_warnings"] = warnings

    strat = stratify_key(df, 3)
    if strat is None:
        print("Too few examples of one class to split safely.")
        sys.exit(1)
    train, temp = train_test_split(df, test_size=0.30, stratify=strat, random_state=RANDOM_SEED)
    strat_temp = stratify_key(temp, 2)
    if strat_temp is None:
        print("Too few examples of one class to split safely.")
        sys.exit(1)
    val, test = train_test_split(temp, test_size=0.5, stratify=strat_temp, random_state=RANDOM_SEED)

    df["split"] = ""
    df.loc[train.index, "split"] = "train"
    df.loc[val.index, "split"] = "val"
    df.loc[test.index, "split"] = "test"
    names = ["train", "val", "test"]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not (set(df[df.split == a]["key"]) & set(df[df.split == b]["key"])), \
                f"Duplicate text between {a} and {b}"
    print("Leakage check passed: no duplicate text appears in more than one split.")

    report["final_rows"] = int(len(df))
    crosstab = pd.crosstab(df["source"], df["label"])
    report["rows_by_source_and_label"] = {
        s: {l: int(v) for l, v in row.items()} for s, row in crosstab.iterrows()}
    report["splits"] = {
        name: {l: int(n) for l, n in df[df.split == name]["label"].value_counts().items()}
        for name in names}

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df[["text", "label", "source", "split"]].to_csv(CLEAN_TEXT_CSV, index=False, encoding="utf-8")
    TEXT_REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nCleaning summary:")
    for key in ("raw_rows", "dropped_too_short", "dropped_conflicting_labels",
                "dropped_duplicates", "final_rows"):
        print(f"  {key:<30} {report[key]:,}")
    print("\nRows by source and label:")
    print(crosstab.to_string())
    print("\nSplit sizes:")
    for name, by_label in report["splits"].items():
        print(f"  {name:<6} {by_label}")
    if warnings:
        print("\n" + "!" * 70)
        for w in warnings:
            print("WARNING: " + w)
        print("!" * 70)
    print(f"\nSaved {CLEAN_TEXT_CSV}")


if __name__ == "__main__":
    main()