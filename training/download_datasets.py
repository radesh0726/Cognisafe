""""Downloads the SMS Spam Collection (UCI id 228, licence CC BY 4.0).

Run from the project root:  python training\\download_text_datasets.py

Manual fallback: download the file named 'SMSSpamCollection' from
https://archive.ics.uci.edu/dataset/228 and put it in datasets\\raw\\
(this script will convert it).
"""
import csv
import sys

import pandas as pd

import common
from text_common import RAW_DIR, SMS_RAW_CSV, SMS_RAW_TSV

EXPECTED_ROWS = 5574


def save(df: pd.DataFrame) -> None:
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["text"] = df["text"].astype(str)
    bad = set(df["label"].unique()) - {"ham", "spam"}
    if bad:
        print(f"Unexpected labels {bad}. Stopping so nothing wrong is saved.")
        sys.exit(1)
    df[["text", "label"]].to_csv(SMS_RAW_CSV, index=False, encoding="utf-8")
    print(f"Saved {len(df):,} rows to {SMS_RAW_CSV}")
    if len(df) != EXPECTED_ROWS:
        print(f"Note: the source describes {EXPECTED_ROWS:,} messages; you got {len(df):,}.")
    print("Remember to credit: Almeida & Hidalgo (2011), SMS Spam Collection, "
          "UCI ML Repository, CC BY 4.0.")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if SMS_RAW_CSV.exists():
        print(f"Already present: {SMS_RAW_CSV}\nNothing to do.")
        return

    if SMS_RAW_TSV.exists():
        print(f"Converting manually downloaded file {SMS_RAW_TSV} ...")
        df = pd.read_csv(SMS_RAW_TSV, sep="\t", header=None, names=["label", "text"],
                         encoding="utf-8", encoding_errors="replace", quoting=csv.QUOTE_NONE)
        save(df)
        return

    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError:
        print("The 'ucimlrepo' package is missing. Run:  pip install ucimlrepo")
        sys.exit(1)

    print("Downloading SMS Spam Collection from UCI...")
    try:
        dataset = fetch_ucirepo(id=228)
    except Exception as exc:
        print(f"Download failed ({type(exc).__name__}: {exc}).")
        print("Manual fallback: download 'SMSSpamCollection' from "
              "https://archive.ics.uci.edu/dataset/228")
        print(f"and save it as {SMS_RAW_TSV}, then run this script again.")
        sys.exit(1)

    full = getattr(dataset.data, "original", None)
    if full is None:
        full = pd.concat([dataset.data.features, dataset.data.targets], axis=1)

    label_col = next((c for c in full.columns if c.lower() == "label"), None)
    text_col = next((c for c in full.columns
                     if c != label_col and pd.api.types.is_string_dtype(full[c])), None)
    if label_col is None or text_col is None:
        print(f"Could not identify the text and label columns in {list(full.columns)}.")
        print("Use the manual fallback described at the top of this script.")
        sys.exit(1)

    save(full[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"}))


if __name__ == "__main__":
    main()