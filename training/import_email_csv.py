"""Optional: converts an email dataset YOU downloaded into COGNISAFE's format.

Check the dataset's licence and record it in datasets\\README.md BEFORE using it.

Example (replace the file, column names and label mapping with the real ones):
  python training\\import_email_csv.py --file C:\\data\\emails.csv --name spamassassin \\
      --text-col body --label-col label --map "0=legitimate,1=spam"

Find the column names with:
  python -c "import pandas as pd; print(pd.read_csv(r'C:\\data\\emails.csv', nrows=3).columns.tolist())"

Allowed labels after mapping: legitimate, spam, phishing.
Result: datasets\\raw\\email\\<name>.csv  (columns: text, label, source)
"""
import argparse
import re
import sys

import pandas as pd

import common
from text_common import ALLOWED_LABELS, EMAIL_RAW_DIR


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", required=True)
    parser.add_argument("--name", required=True, help="short source name, e.g. spamassassin")
    parser.add_argument("--text-col", required=True)
    parser.add_argument("--label-col", required=True)
    parser.add_argument("--map", required=True, help='e.g. "0=legitimate,1=phishing"')
    parser.add_argument("--subject-col", help="optional column prepended to the text")
    args = parser.parse_args()

    mapping = {}
    for pair in args.map.split(","):
        if "=" not in pair:
            print(f"Bad --map entry '{pair}'. Use key=label, e.g. 0=legitimate")
            sys.exit(1)
        key, value = pair.split("=", 1)
        value = value.strip().lower()
        if value not in ALLOWED_LABELS:
            print(f"Label '{value}' is not allowed. Use one of {ALLOWED_LABELS}.")
            sys.exit(1)
        mapping[key.strip().lower()] = value

    df = pd.read_csv(args.file, encoding="utf-8", encoding_errors="replace")
    for col in (args.text_col, args.label_col, args.subject_col):
        if col and col not in df.columns:
            print(f"Column '{col}' not found. Available columns: {list(df.columns)}")
            sys.exit(1)

    raw_labels = (df[args.label_col].astype(str).str.strip().str.lower()
                  .str.replace(r"\.0$", "", regex=True))
    labels = raw_labels.map(mapping)
    text = df[args.text_col].astype(str)
    if args.subject_col:
        text = df[args.subject_col].astype(str) + "\n" + text

    out = pd.DataFrame({"text": text, "label": labels}).dropna(subset=["label"])
    dropped = len(df) - len(out)
    if out.empty:
        print(f"No rows matched your --map. Label values found in the file: "
              f"{sorted(raw_labels.unique())[:20]}")
        sys.exit(1)

    source = re.sub(r"[^a-z0-9_]+", "_", args.name.lower()).strip("_")
    out["source"] = source
    EMAIL_RAW_DIR.mkdir(parents=True, exist_ok=True)
    target = EMAIL_RAW_DIR / f"{source}.csv"
    out.to_csv(target, index=False, encoding="utf-8")

    print(f"Saved {len(out):,} rows to {target} ({dropped:,} rows had unmapped labels and were skipped)")
    print(out["label"].value_counts().to_string())
    print("\nNow record this dataset's source and licence in datasets\\README.md,")
    print("then run:  python training\\prepare_text_data.py")


if __name__ == "__main__":
    main()