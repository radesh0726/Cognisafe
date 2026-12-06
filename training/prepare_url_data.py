"""Cleans the raw URL dataset and makes leak-resistant train/val/test splits.

Run from the project root:  python training\\prepare_url_data.py

Output: datasets\\processed\\url_clean.csv  (columns: url, is_phishing, group, split)
        datasets\\processed\\url_data_report.json
"""
import json
import sys

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

import common
from common import CLEAN_URL_CSV, PROCESSED_DIR, RANDOM_SEED, RAW_URL_CSV, URL_REPORT_JSON


def main() -> None:
    if not RAW_URL_CSV.exists():
        print(f"Raw dataset not found: {RAW_URL_CSV}\nRun:  python training\\download_datasets.py")
        sys.exit(1)

    from app.ml.feature_extraction import features_vector, parse_url_host

    df = pd.read_csv(
        RAW_URL_CSV, encoding="utf-8",
        usecols=lambda c: c.strip().lower() in {"url", "label"},
    )
    df.columns = [c.strip().lower() for c in df.columns]
    if not {"url", "label"} <= set(df.columns):
        print(f"Expected columns 'URL' and 'label', found {list(df.columns)}")
        sys.exit(1)

    report = {"raw_rows": int(len(df))}

    df = df.dropna(subset=["url", "label"])
    df["label"] = df["label"].astype(int)
    if not set(df["label"].unique()) <= {0, 1}:
        print(f"Unexpected label values: {sorted(df['label'].unique())}")
        sys.exit(1)

    # The source uses 1 = legitimate, 0 = phishing. We want 1 = phishing.
    df["is_phishing"] = 1 - df["label"]

    df["url"] = df["url"].astype(str).str.strip()
    before = len(df)
    df = df[df["url"].str.lower().str.match(r"^https?://")]
    report["dropped_no_http_scheme"] = int(before - len(df))

    # Duplicates: same URL (ignoring case and a trailing slash) must appear once.
    df["key"] = df["url"].str.lower().str.rstrip("/")
    label_counts = df.groupby("key")["is_phishing"].nunique()
    conflicting = set(label_counts[label_counts > 1].index)
    before = len(df)
    df = df[~df["key"].isin(conflicting)]
    report["dropped_conflicting_labels"] = int(before - len(df))
    before = len(df)
    df = df.drop_duplicates(subset="key")
    report["dropped_duplicates"] = int(before - len(df))

    # Keep only URLs our feature extractor can handle; compute the domain group.
    print(f"Validating {len(df):,} URLs with the feature extractor...")
    groups = []
    for url in df["url"]:
        try:
            features_vector(url)
            groups.append(parse_url_host(url).registered_domain)
        except Exception:
            groups.append("")
    df["group"] = groups
    before = len(df)
    df = df[df["group"] != ""].reset_index(drop=True)
    report["dropped_unparseable"] = int(before - len(df))

    # Split by registered domain so one site never appears in two splits.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=RANDOM_SEED)
    trainval_pos, test_pos = next(splitter.split(df, df["is_phishing"], groups=df["group"]))
    trainval = df.iloc[trainval_pos]
    splitter2 = GroupShuffleSplit(n_splits=1, test_size=0.15 / 0.85, random_state=RANDOM_SEED)
    train_pos, val_pos = next(
        splitter2.split(trainval, trainval["is_phishing"], groups=trainval["group"])
    )
    df["split"] = ""
    df.loc[df.index[test_pos], "split"] = "test"
    df.loc[trainval.index[train_pos], "split"] = "train"
    df.loc[trainval.index[val_pos], "split"] = "val"

    # Leakage checks: stop loudly if anything overlaps.
    names = ["train", "val", "test"]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            sa, sb = df[df.split == a], df[df.split == b]
            assert not (set(sa["key"]) & set(sb["key"])), f"URL overlap between {a} and {b}"
            assert not (set(sa["group"]) & set(sb["group"])), f"Domain overlap between {a} and {b}"
    print("Leakage checks passed: no URL or domain appears in more than one split.")

    report["final_rows"] = int(len(df))
    report["splits"] = {}
    for name in names:
        part = df[df.split == name]
        report["splits"][name] = {
            "rows": int(len(part)),
            "phishing": int(part["is_phishing"].sum()),
            "legitimate": int((1 - part["is_phishing"]).sum()),
            "phishing_share": round(float(part["is_phishing"].mean()), 4),
            "distinct_domains": int(part["group"].nunique()),
        }

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df[["url", "is_phishing", "group", "split"]].to_csv(CLEAN_URL_CSV, index=False, encoding="utf-8")
    URL_REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nCleaning summary:")
    for key, value in report.items():
        if key != "splits":
            print(f"  {key:<30} {value:,}")
    print("\nSplits:")
    for name, s in report["splits"].items():
        print(f"  {name:<6} rows={s['rows']:>8,}  phishing={s['phishing']:>7,}  "
              f"legit={s['legitimate']:>7,}  phishing_share={s['phishing_share']:.2%}  "
              f"domains={s['distinct_domains']:,}")
    print(f"\nSaved {CLEAN_URL_CSV}")


if __name__ == "__main__":
    main()