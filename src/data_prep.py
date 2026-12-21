"""Prepare the CFPB Consumer Complaint Database for 6-class triage training.

Steps performed:
1. Stream-read only `Product` and `Consumer complaint narrative` from the raw CSV
   to stay memory-efficient on large CFPB dumps.
2. Map raw CFPB product names into 6 core fintech/banking categories.
3. Drop null/empty narratives, strip CFPB `XXXX` redaction markers, normalize
   whitespace, and deduplicate exact `(text, category)` pairs.
4. Draw a stratified sample of up to 30,000 rows (default).
5. Fit and save `models/label_encoder.pkl`.
6. Export stratified splits: `train.csv` (70%), `val.csv` (15%), `test.csv` (15%)
   plus `data/processed/colab_data.zip` for Google Colab T4 GPU training.
"""

from __future__ import annotations

import argparse
import re
import zipfile
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

RAW_TEXT_COL = "Consumer complaint narrative"
RAW_TARGET_COL = "Product"

# Consolidated mapping across historical and current CFPB Product labels.
PRODUCT_MAPPING: dict[str, str] = {
    # 1. Credit reporting
    "Credit reporting": "Credit reporting",
    "Credit reporting or other personal consumer reports": "Credit reporting",
    "Credit reporting, credit repair services, or other personal consumer reports": "Credit reporting",
    # 2. Debt collection
    "Debt collection": "Debt collection",
    # 3. Credit card
    "Credit card": "Credit card",
    "Credit card or prepaid card": "Credit card",
    "Prepaid card": "Credit card",
    # 4. Checking or savings account
    "Checking or savings account": "Checking or savings account",
    "Bank account or service": "Checking or savings account",
    # 5. Mortgage
    "Mortgage": "Mortgage",
    # 6. Money transfer/virtual currency
    "Money transfer, virtual currency, or money service": "Money transfer/virtual currency",
    "Money transfers": "Money transfer/virtual currency",
    "Virtual currency": "Money transfer/virtual currency",
}

# Matches CFPB redactions such as XXXX, XXX, XX, XX/XX/XXXX, XX-XX-XX.
REDACTION_PATTERN = re.compile(r"\b[xX]{2,}(?:[/-][xX]{2,})*\b")
# Matches stray placeholder tokens like {$, } left around redacted dollar amounts.
WHITESPACE_PATTERN = re.compile(r"\s+")
MIN_TEXT_LENGTH = 15


def clean_narrative(text: str) -> str:
    """Remove CFPB redaction tokens and normalize whitespace."""
    if not isinstance(text, str):
        return ""
    cleaned = REDACTION_PATTERN.sub(" ", text)
    cleaned = cleaned.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    cleaned = WHITESPACE_PATTERN.sub(" ", cleaned).strip()
    return cleaned


def load_and_filter_cfpb(
    input_path: Path,
    chunk_size: int = 100_000,
) -> tuple[pd.DataFrame, int]:
    """Read raw CFPB CSV in chunks, filter to 6 target categories, and clean text."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at '{input_path}'. "
            "Download the CFPB Consumer Complaint Database CSV and place it at "
            "`data/raw/complaints.csv` (or pass `--input <path>`)."
        )

    chunks: list[pd.DataFrame] = []
    total_scanned = 0

    reader = pd.read_csv(
        input_path,
        usecols=[RAW_TARGET_COL, RAW_TEXT_COL],
        chunksize=chunk_size,
        dtype=str,
        low_memory=False,
    )

    for chunk in reader:
        total_scanned += len(chunk)
        chunk = chunk.dropna(subset=[RAW_TARGET_COL, RAW_TEXT_COL])
        if chunk.empty:
            continue

        chunk["category"] = chunk[RAW_TARGET_COL].str.strip().map(PRODUCT_MAPPING)
        chunk = chunk.dropna(subset=["category"])
        if chunk.empty:
            continue

        chunk["text"] = chunk[RAW_TEXT_COL].map(clean_narrative)
        chunk = chunk[chunk["text"].str.len() >= MIN_TEXT_LENGTH]
        if not chunk.empty:
            chunks.append(chunk[["text", "category"]])

    if not chunks:
        raise ValueError(
            "No valid rows remained after filtering for target categories and "
            "non-empty narratives. Verify the CSV column names and contents."
        )

    combined = pd.concat(chunks, ignore_index=True)
    return combined, total_scanned


def build_colab_bundle(
    zip_path: Path,
    files_to_pack: list[Path],
) -> None:
    """Create a zip archive containing processed splits and label_encoder.pkl."""
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in files_to_pack:
            zf.write(file_path, arcname=file_path.name)


def print_split_distribution(name: str, df: pd.DataFrame) -> None:
    """Print row count and per-class counts for a dataset split."""
    print(f"\n[{name}] rows={len(df):,}")
    counts = df["category"].value_counts().sort_index()
    for category, count in counts.items():
        pct = (count / len(df)) * 100
        print(f"  - {category:<32} {count:>6,} ({pct:5.1f}%)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean CFPB complaints and export stratified splits for training."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/complaints.csv"),
        help="Path to raw CFPB complaints CSV (default: data/raw/complaints.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory to write train/val/test CSVs and colab_data.zip.",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("models"),
        help="Directory to save label_encoder.pkl (default: models).",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=30_000,
        help="Target stratified sample size (default: 30000).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducible sampling and splitting (default: 42).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=100_000,
        help="Number of CSV rows per chunk while reading (default: 100000).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)

    print(f"Reading raw CFPB dataset from: {args.input}")
    df, total_scanned = load_and_filter_cfpb(args.input, chunk_size=args.chunk_size)
    print(f"Total rows scanned        : {total_scanned:,}")
    print(f"Valid mapped rows         : {len(df):,}")

    before_dedup = len(df)
    df = df.drop_duplicates(subset=["text", "category"]).reset_index(drop=True)
    print(f"After deduplication       : {len(df):,} (removed {before_dedup - len(df):,})")

    if len(df) > args.sample_size:
        df, _ = train_test_split(
            df,
            train_size=args.sample_size,
            stratify=df["category"],
            random_state=args.random_state,
        )
        df = df.reset_index(drop=True)
        print(f"Stratified sample created : {len(df):,}")
    else:
        print(
            f"Available rows ({len(df):,}) <= sample_size ({args.sample_size:,}); "
            "keeping all rows."
        )

    # Fit LabelEncoder on the full sampled dataset so class IDs are consistent.
    label_encoder = LabelEncoder()
    df["label"] = label_encoder.fit_transform(df["category"])

    label_encoder_path = args.model_dir / "label_encoder.pkl"
    joblib.dump(label_encoder, label_encoder_path)
    print(f"\nSaved LabelEncoder to: {label_encoder_path}")
    print("Class mapping:")
    for idx, cls_name in enumerate(label_encoder.classes_):
        print(f"  {idx} -> {cls_name}")

    # Stratified split: 70% train, 15% val, 15% test.
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        stratify=df["label"],
        random_state=args.random_state,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["label"],
        random_state=args.random_state,
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    train_path = args.output_dir / "train.csv"
    val_path = args.output_dir / "val.csv"
    test_path = args.output_dir / "test.csv"

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    colab_zip_path = args.output_dir / "colab_data.zip"
    build_colab_bundle(
        colab_zip_path,
        [train_path, val_path, test_path, label_encoder_path],
    )

    print_split_distribution("train.csv", train_df)
    print_split_distribution("val.csv", val_df)
    print_split_distribution("test.csv", test_df)

    print("\nExported artifacts:")
    for path in (train_path, val_path, test_path, label_encoder_path, colab_zip_path):
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"  - {path} ({size_mb:.2f} MB)")

    print("\nDone! Upload `data/processed/colab_data.zip` to Google Drive for Colab phases.")


if __name__ == "__main__":
    main()
