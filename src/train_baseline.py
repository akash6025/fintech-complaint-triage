"""Train and evaluate the Tier 1 Baseline: TF-IDF + Logistic Regression.

Loads processed splits from `data/processed/`, fits a TF-IDF vectorizer and a
balanced Logistic Regression classifier on `train.csv`, logs validation metrics
on `val.csv`, evaluates Macro F1, Weighted F1, Confusion Matrix, and per-sample
inference latency (ms) on `test.csv`, and saves:
  - models/tfidf_vectorizer.pkl
  - models/baseline_logreg.pkl
  - reports/baseline_metrics.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def measure_single_inference_latency(
    vectorizer: TfidfVectorizer,
    classifier: LogisticRegression,
    texts: list[str],
    max_samples: int = 500,
) -> tuple[float, float]:
    """Measure average and p95 per-complaint inference latency in milliseconds."""
    sample_texts = texts[: min(max_samples, len(texts))]

    # Warm up once so first-call overhead does not skew timings.
    _ = classifier.predict(vectorizer.transform([sample_texts[0]]))

    latencies_ms: list[float] = []
    for text in sample_texts:
        start = time.perf_counter()
        features = vectorizer.transform([text])
        _ = classifier.predict(features)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        latencies_ms.append(elapsed_ms)

    avg_ms = float(np.mean(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    return avg_ms, p95_ms


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Tier 1 TF-IDF + Logistic Regression baseline."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory containing train.csv, val.csv, test.csv.",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("models"),
        help="Directory containing label_encoder.pkl and output model pickles.",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("reports"),
        help="Directory to write baseline_metrics.json.",
    )
    parser.add_argument(
        "--max-features",
        type=int,
        default=50_000,
        help="Maximum TF-IDF vocabulary size (default: 50000).",
    )
    parser.add_argument(
        "--latency-samples",
        type=int,
        default=500,
        help="Number of test complaints to benchmark single-item latency.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.model_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(args.data_dir / "train.csv")
    val_df = pd.read_csv(args.data_dir / "val.csv")
    test_df = pd.read_csv(args.data_dir / "test.csv")
    label_encoder = joblib.load(args.model_dir / "label_encoder.pkl")
    class_names = label_encoder.classes_.tolist()

    X_train = train_df["text"].astype(str).tolist()
    y_train = train_df["label"].to_numpy()
    X_val = val_df["text"].astype(str).tolist()
    y_val = val_df["label"].to_numpy()
    X_test = test_df["text"].astype(str).tolist()
    y_test = test_df["label"].to_numpy()

    print("Fitting TF-IDF vectorizer (1-2 ngrams, sublinear_tf=True)...")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=args.max_features,
        min_df=3,
        max_df=0.95,
        sublinear_tf=True,
        strip_accents="unicode",
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_val_vec = vectorizer.transform(X_val)
    X_test_vec = vectorizer.transform(X_test)
    print(f"TF-IDF feature matrix shape: {X_train_vec.shape}")

    print("Training LogisticRegression (class_weight='balanced')...")
    classifier = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        C=2.0,
        solver="lbfgs",
        random_state=42,
    )
    classifier.fit(X_train_vec, y_train)

    val_preds = classifier.predict(X_val_vec)
    val_macro_f1 = f1_score(y_val, val_preds, average="macro")
    val_weighted_f1 = f1_score(y_val, val_preds, average="weighted")
    print(
        f"Validation | Macro F1: {val_macro_f1:.4f} | "
        f"Weighted F1: {val_weighted_f1:.4f}"
    )

    test_preds = classifier.predict(X_test_vec)
    test_accuracy = float(accuracy_score(y_test, test_preds))
    test_macro_f1 = float(f1_score(y_test, test_preds, average="macro"))
    test_weighted_f1 = float(f1_score(y_test, test_preds, average="weighted"))
    cm = confusion_matrix(y_test, test_preds).tolist()
    cls_report = classification_report(
        y_test,
        test_preds,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    avg_latency_ms, p95_latency_ms = measure_single_inference_latency(
        vectorizer=vectorizer,
        classifier=classifier,
        texts=X_test,
        max_samples=args.latency_samples,
    )

    print("\n--- Test Set Evaluation (Tier 1: TF-IDF + Logistic Regression) ---")
    print(f"Accuracy       : {test_accuracy:.4f}")
    print(f"Macro F1       : {test_macro_f1:.4f}")
    print(f"Weighted F1    : {test_weighted_f1:.4f}")
    print(f"Avg Latency    : {avg_latency_ms:.3f} ms/complaint")
    print(f"P95 Latency    : {p95_latency_ms:.3f} ms/complaint")
    print("\nPer-class Classification Report:")
    print(
        classification_report(
            y_test,
            test_preds,
            target_names=class_names,
            digits=4,
            zero_division=0,
        )
    )

    vectorizer_path = args.model_dir / "tfidf_vectorizer.pkl"
    model_path = args.model_dir / "baseline_logreg.pkl"
    metrics_path = args.report_dir / "baseline_metrics.json"

    joblib.dump(vectorizer, vectorizer_path)
    joblib.dump(classifier, model_path)

    metrics_payload = {
        "model_name": "TF-IDF + Logistic Regression",
        "tier": "Tier 1 (Baseline)",
        "environment": "Local CPU",
        "num_test_samples": int(len(y_test)),
        "accuracy": round(test_accuracy, 4),
        "macro_f1": round(test_macro_f1, 4),
        "weighted_f1": round(test_weighted_f1, 4),
        "avg_latency_ms": round(avg_latency_ms, 4),
        "p95_latency_ms": round(p95_latency_ms, 4),
        "classes": class_names,
        "confusion_matrix": cm,
        "classification_report": cls_report,
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print("Saved artifacts:")
    print(f"  - {vectorizer_path}")
    print(f"  - {model_path}")
    print(f"  - {metrics_path}")


if __name__ == "__main__":
    main()
