"""Aggregate Tier 1, Tier 2, and Tier 3 evaluation metrics into unified reports.

Reads:
  - reports/baseline_metrics.json
  - reports/bilstm_metrics.json
  - reports/distilbert_metrics.json

Generates:
  - reports/model_comparison.csv
  - reports/model_comparison.png
  - reports/confusion_matrices.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

DEFAULT_METRIC_FILES = [
    "baseline_metrics.json",
    "bilstm_metrics.json",
    "distilbert_metrics.json",
]


def load_metrics(report_dir: Path, metric_files: list[str]) -> list[dict]:
    """Load available model metric JSON payloads in tier order."""
    records: list[dict] = []
    missing: list[str] = []

    for filename in metric_files:
        path = report_dir / filename
        if not path.exists():
            missing.append(str(path))
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        records.append(payload)

    if missing:
        print("Notice — missing metric files:")
        for m in missing:
            print(f"  - {m}")

    if not records:
        raise FileNotFoundError(
            f"No metric JSON files found in '{report_dir}'. "
            "Run Tier 1-3 training scripts/notebooks first."
        )

    return records


def build_comparison_dataframe(records: list[dict]) -> pd.DataFrame:
    """Create a tidy summary DataFrame from loaded metric payloads."""
    rows = []
    for r in records:
        rows.append(
            {
                "tier": r["tier"],
                "model_name": r["model_name"],
                "environment": r["environment"],
                "num_test_samples": int(r["num_test_samples"]),
                "accuracy": float(r["accuracy"]),
                "macro_f1": float(r["macro_f1"]),
                "weighted_f1": float(r["weighted_f1"]),
                "avg_latency_ms": float(r["avg_latency_ms"]),
                "p95_latency_ms": float(r["p95_latency_ms"]),
            }
        )
    return pd.DataFrame(rows)


def plot_model_comparison(df: pd.DataFrame, output_path: Path) -> None:
    """Generate a two-panel comparison chart for F1/Accuracy and latency."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    x = np.arange(len(df))
    labels = [f"{row.tier}\n({row.model_name.split(' (')[0]})" for row in df.itertuples()]

    # Left panel: Accuracy, Macro F1, Weighted F1
    width = 0.25
    metrics = [
        ("macro_f1", "Macro F1", "#2563EB"),
        ("weighted_f1", "Weighted F1", "#0D9488"),
        ("accuracy", "Accuracy", "#64748B"),
    ]
    for idx, (col, label, color) in enumerate(metrics):
        bars = axes[0].bar(x + (idx - 1) * width, df[col], width=width, label=label, color=color)
        for bar in bars:
            val = bar.get_height()
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.012,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    axes[0].set_title("Classification Quality Across Tiers", fontsize=12, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=9)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_ylabel("Score")
    axes[0].legend(loc="lower right")

    # Right panel: Avg vs P95 single-complaint inference latency
    lat_width = 0.32
    avg_bars = axes[1].bar(
        x - lat_width / 2,
        df["avg_latency_ms"],
        width=lat_width,
        label="Avg Latency (ms)",
        color="#F59E0B",
    )
    p95_bars = axes[1].bar(
        x + lat_width / 2,
        df["p95_latency_ms"],
        width=lat_width,
        label="P95 Latency (ms)",
        color="#DC2626",
    )
    for bar in list(avg_bars) + list(p95_bars):
        val = bar.get_height()
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            val * 1.02 + 0.2,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    axes[1].set_title("Single-Complaint Inference Latency (ms)", fontsize=12, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=9)
    axes[1].set_ylabel("Milliseconds (ms)")
    axes[1].set_ylim(0, max(df["p95_latency_ms"].max() * 1.2, 1.0))
    axes[1].legend(loc="upper left")

    fig.suptitle(
        "Fintech Complaint Triage — 3-Tier Model Benchmark",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(records: list[dict], output_path: Path) -> None:
    """Plot side-by-side normalized/raw confusion matrices for all evaluated models."""
    n = len(records)
    fig, axes = plt.subplots(1, n, figsize=(6.2 * n, 5.2))
    if n == 1:
        axes = [axes]

    for ax, rec in zip(axes, records):
        cm = np.array(rec["confusion_matrix"])
        classes = rec["classes"]
        short_classes = [c.replace("Checking or savings account", "Checking/Savings").replace("Money transfer/virtual currency", "Money/Crypto") for c in classes]
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=short_classes,
            yticklabels=short_classes,
            ax=ax,
        )
        ax.set_title(f"{rec['tier']}\nMacro F1: {rec['macro_f1']:.4f}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.tick_params(axis="x", rotation=30)

    plt.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate 3-tier model metrics and generate comparison reports."
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("reports"),
        help="Directory containing *_metrics.json files (default: reports).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.report_dir.mkdir(parents=True, exist_ok=True)

    records = load_metrics(args.report_dir, DEFAULT_METRIC_FILES)
    df = build_comparison_dataframe(records)

    csv_path = args.report_dir / "model_comparison.csv"
    chart_path = args.report_dir / "model_comparison.png"
    cm_path = args.report_dir / "confusion_matrices.png"

    df.to_csv(csv_path, index=False)
    plot_model_comparison(df, chart_path)
    plot_confusion_matrices(records, cm_path)

    best_row = df.loc[df["macro_f1"].idxmax()]
    print("\n=== Unified Model Comparison ===")
    print(df.to_string(index=False))
    print(
        f"\nBest model by Macro F1: {best_row['model_name']} "
        f"({best_row['tier']}, Macro F1={best_row['macro_f1']:.4f}, "
        f"Weighted F1={best_row['weighted_f1']:.4f})"
    )
    print("\nGenerated reports:")
    print(f"  - {csv_path}")
    print(f"  - {chart_path}")
    print(f"  - {cm_path}")


if __name__ == "__main__":
    main()
