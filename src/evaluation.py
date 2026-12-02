"""Phase 5: Metric aggregation, 300-DPI publication figures, and error analysis export."""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import ExperimentConfig

logger = logging.getLogger(__name__)

# Colorblind-safe academic palette (Okabe-Ito inspired)
_PALETTE = ["#4E79A7", "#F28E2B", "#59A14F"]


def classify_error_category(
    true_label: int,
    distilbert_pred: int,
    distilbert_prob: float,
    bert_pred: int,
    bert_prob: float,
    high_conf_threshold: float = 0.90,
) -> str:
    """Assign a mutually exclusive diagnostic category comparing fine-tuned models.

    Categories:
        - ``correct_both``: Both fine-tuned DistilBERT and BERT-base predict ``true_label``.
        - ``high_confidence_error``: Either fine-tuned model makes an incorrect prediction
          with predicted-class probability strictly exceeding ``high_conf_threshold`` (0.90).
        - ``shared_error``: Both fine-tuned models misclassify the review (with confidence <= 0.90).
        - ``bert_fixed_distilbert``: DistilBERT misclassifies (<= 0.90) while BERT-base is correct.
        - ``bert_regression``: DistilBERT is correct while BERT-base misclassifies (<= 0.90).

    Args:
        true_label: Ground-truth binary sentiment label (0=neg, 1=pos).
        distilbert_pred: Predicted label from fine-tuned DistilBERT.
        distilbert_prob: Predicted-class softmax probability from fine-tuned DistilBERT.
        bert_pred: Predicted label from fine-tuned BERT-base.
        bert_prob: Predicted-class softmax probability from fine-tuned BERT-base.
        high_conf_threshold: Probability threshold defining high-confidence errors.

    Returns:
        Diagnostic string tag.
    """
    distil_ok = distilbert_pred == true_label
    bert_ok = bert_pred == true_label

    if distil_ok and bert_ok:
        return "correct_both"

    distil_high_conf_err = (not distil_ok) and (distilbert_prob > high_conf_threshold)
    bert_high_conf_err = (not bert_ok) and (bert_prob > high_conf_threshold)
    if distil_high_conf_err or bert_high_conf_err:
        return "high_confidence_error"

    if (not distil_ok) and (not bert_ok):
        return "shared_error"
    if (not distil_ok) and bert_ok:
        return "bert_fixed_distilbert"
    return "bert_regression"


def _plot_classification_comparison(
    experiments: list[dict[str, Any]],
    plots_dir: Path,
) -> Path:
    """Render grouped bar chart of Accuracy, Precision, Recall, and F1 at 300 DPI."""
    metric_keys = ["accuracy", "precision", "recall", "f1"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score"]

    x = np.arange(len(metric_keys))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    for idx, exp in enumerate(experiments):
        values = [exp["test_metrics"][k] for k in metric_keys]
        offset = (idx - 1) * width
        bars = ax.bar(
            x + offset,
            values,
            width=width,
            label=exp["display_name"],
            color=_PALETTE[idx % len(_PALETTE)],
            edgecolor="black",
            linewidth=0.6,
             zorder=3,
        )
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2.0, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="normal",
            )

    all_vals = [exp["test_metrics"][k] for exp in experiments for k in metric_keys]
    lower_bound = max(0.0, min(all_vals) - 0.12) if min(all_vals) > 0.4 else 0.0
    ax.set_ylim(lower_bound, 1.06)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title(
        "IMDb Sentiment Classification Performance Across Adaptation Regimes",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax.legend(frameon=True, loc="lower right", fontsize=9.5)

    out_path = plots_dir / "classification_comparison.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_efficiency_tradeoff(
    experiments: list[dict[str, Any]],
    plots_dir: Path,
) -> Path:
    """Render dual-panel plot comparing F1 vs. Latency and Training Time / Peak VRAM."""
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(12.5, 5.2))

    # Panel A: Test F1-Score vs. Inference Latency (ms/review)
    latencies = [exp["efficiency_metrics"]["inference_ms_per_review"] for exp in experiments]
    f1_scores = [exp["test_metrics"]["f1"] for exp in experiments]
    markers = ["o", "s", "^"]

    for idx, exp in enumerate(experiments):
        lat = latencies[idx]
        f1_val = f1_scores[idx]
        params_m = exp["efficiency_metrics"]["total_parameters"] / 1e6
        ax_left.scatter(
            lat,
            f1_val,
            s=140,
            color=_PALETTE[idx % len(_PALETTE)],
            marker=markers[idx % len(markers)],
            edgecolors="black",
            linewidths=0.9,
            zorder=4,
            label=f"{exp['display_name']} ({params_m:.1f}M params)",
        )
        ax_left.annotate(
            f"{exp['display_name']}\n({lat:.2f} ms, F1={f1_val:.3f})",
            xy=(lat, f1_val),
            xytext=(0, 10 if idx % 2 == 0 else -24),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
        )

    lat_span = max(latencies) - min(latencies)
    lat_pad = max(lat_span * 0.28, max(latencies) * 0.2, 0.5)
    f1_span = max(f1_scores) - min(f1_scores)
    f1_pad = max(f1_span * 0.30, 0.05)

    ax_left.set_xlim(max(0.0, min(latencies) - lat_pad), max(latencies) + lat_pad)
    ax_left.set_ylim(max(0.0, min(f1_scores) - f1_pad), min(1.05, max(f1_scores) + f1_pad))
    ax_left.set_xlabel("Test Inference Latency (ms / review)", fontsize=10.5)
    ax_left.set_ylabel("Test F1-Score", fontsize=10.5)
    ax_left.set_title("(a) Accuracy–Latency Frontier", fontsize=11.5, fontweight="bold")
    ax_left.grid(True, linestyle="--", alpha=0.45, zorder=0)
    ax_left.legend(loc="best", fontsize=8.5, frameon=True)

    # Panel B: Wall-Clock Training Time (s) & Peak GPU VRAM (MB)
    names = [
        exp["display_name"].replace(" + ", "\n+ ").replace("Fine-Tuned ", "FT ")
        for exp in experiments
    ]
    train_times = [exp["efficiency_metrics"]["training_time_seconds"] for exp in experiments]
    peak_vrams = [exp["efficiency_metrics"]["peak_vram_mb"] for exp in experiments]

    x = np.arange(len(experiments))
    bar_w = 0.34

    bars_time = ax_right.bar(
        x - bar_w / 2,
        train_times,
        width=bar_w,
        color="#4E79A7",
        edgecolor="black",
        linewidth=0.6,
        label="Training Time (s)",
        zorder=3,
    )
    ax_right.set_ylabel("Wall-Clock Training Time (seconds)", color="#2B4C7E", fontsize=10.5)
    ax_right.tick_params(axis="y", labelcolor="#2B4C7E")
    max_time = max(train_times) if max(train_times) > 0 else 1.0
    ax_right.set_ylim(0, max_time * 1.25)

    ax_vram = ax_right.twinx()
    bars_vram = ax_vram.bar(
        x + bar_w / 2,
        peak_vrams,
        width=bar_w,
        color="#E15759",
        edgecolor="black",
        linewidth=0.6,
        label="Peak GPU VRAM (MB)",
        zorder=3,
    )
    ax_vram.set_ylabel("Peak Allocated GPU Memory (MB)", color="#9E2A2B", fontsize=10.5)
    ax_vram.tick_params(axis="y", labelcolor="#9E2A2B")
    max_vram = max(peak_vrams)
    ax_vram.set_ylim(0, max_vram * 1.25 if max_vram > 0 else 100.0)

    for b in bars_time:
        val = b.get_height()
        ax_right.annotate(
            f"{val:.1f}s",
            xy=(b.get_x() + b.get_width() / 2, val),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    for b in bars_vram:
        val = b.get_height()
        label_txt = f"{val:.0f} MB" if val > 0 else "0 MB (CPU)"
        x_offset = 0 if val > 0 else 6
        ax_vram.annotate(
            label_txt,
            xy=(b.get_x() + b.get_width() / 2, val),
            xytext=(x_offset, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    ax_right.set_xticks(x)
    ax_right.set_xticklabels(names, fontsize=9.5)
    ax_right.set_title("(b) Training Cost & Peak VRAM Footprint", fontsize=11.5, fontweight="bold")
    ax_right.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)

    handles_1, labels_1 = ax_right.get_legend_handles_labels()
    handles_2, labels_2 = ax_vram.get_legend_handles_labels()
    ax_right.legend(handles_1 + handles_2, labels_1 + labels_2, loc="upper left", fontsize=8.5)

    out_path = plots_dir / "efficiency_tradeoff.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_confusion_matrices(
    experiments: list[dict[str, Any]],
    plots_dir: Path,
) -> Path:
    """Render side-by-side raw + row-normalized confusion matrices for all 3 experiments."""
    fig, axes = plt.subplots(1, len(experiments), figsize=(13.5, 4.4))
    if len(experiments) == 1:
        axes = [axes]

    class_names = ["Negative (0)", "Positive (1)"]

    for idx, (ax, exp) in enumerate(zip(axes, experiments)):
        cm = np.asarray(exp["test_metrics"]["confusion_matrix"], dtype=np.float64)
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        cm_norm = (cm / row_sums) * 100.0

        im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=100.0)
        ax.set_title(exp["display_name"], fontsize=11, fontweight="bold", pad=8)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(class_names, fontsize=9.5)
        ax.set_yticklabels(class_names if idx == 0 else ["", ""], fontsize=9.5)
        ax.set_xlabel("Predicted Label", fontsize=10)
        if idx == 0:
            ax.set_ylabel("True Label", fontsize=10)

        for r in range(2):
            for c in range(2):
                raw_val = int(cm[r, c])
                pct_val = cm_norm[r, c]
                txt_color = "white" if pct_val > 55.0 else "black"
                ax.text(
                    c,
                    r,
                    f"{raw_val:,}\n({pct_val:.1f}%)",
                    ha="center",
                    va="center",
                    color=txt_color,
                    fontsize=10,
                    fontweight="bold",
                )

    cbar = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.03)
    cbar.set_label("Row-Normalized Percentage (%)", fontsize=9.5)

    fig.suptitle(
        "Test-Set Confusion Matrices (Raw Counts & Row-Normalized %)",
        fontsize=12.5,
        fontweight="bold",
        y=1.03,
    )
    out_path = plots_dir / "confusion_matrices.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def compile_evaluation_artifacts(
    baseline_result: dict[str, Any],
    distilbert_result: dict[str, Any],
    bert_result: dict[str, Any],
    test_texts: list[str],
    test_labels: list[int],
    config: ExperimentConfig,
    environment_metadata: dict[str, Any],
    dataset_stats: dict[str, Any],
) -> dict[str, Any]:
    """Aggregate metrics, save summary tables, generate 300-DPI figures, and export error analysis.

    Outputs written under ``<output_dir>/``:
        - ``results.json``
        - ``summary_metrics.csv``
        - ``error_analysis.csv``
        - ``plots/classification_comparison.png``
        - ``plots/efficiency_tradeoff.png``
        - ``plots/confusion_matrices.png``
    """
    out_dir = Path(config.output_dir)
    plots_dir = out_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    experiments = [baseline_result, distilbert_result, bert_result]

    # 1. Build summary_metrics.csv
    summary_rows: list[dict[str, Any]] = []
    for exp in experiments:
        tm = exp["test_metrics"]
        em = exp["efficiency_metrics"]
        summary_rows.append(
            {
                "experiment_id": exp["experiment_id"],
                "model": exp["display_name"],
                "backbone": exp["model_name"],
                "strategy": exp["adaptation_strategy"],
                "accuracy": tm["accuracy"],
                "precision": tm["precision"],
                "recall": tm["recall"],
                "f1": tm["f1"],
                "total_parameters": em["total_parameters"],
                "trainable_parameters": em["trainable_parameters"],
                "trainable_pct": em["trainable_percentage"],
                "checkpoint_size_mb": em["checkpoint_size_mb"],
                "training_time_seconds": em["training_time_seconds"],
                "peak_vram_mb": em["peak_vram_mb"],
                "inference_total_seconds": em["inference_total_seconds"],
                "inference_ms_per_review": em["inference_ms_per_review"],
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_csv_path = out_dir / "summary_metrics.csv"
    summary_df.to_csv(summary_csv_path, index=False)
    logger.info("Saved summary metrics table to %s", summary_csv_path)

    # 2. Build error_analysis.csv
    base_preds = np.asarray(baseline_result["artifacts"]["TestPredictions"], dtype=int)
    distil_preds = np.asarray(distilbert_result["artifacts"]["TestPredictions"], dtype=int)
    distil_probs = np.asarray(distilbert_result["artifacts"]["PredConfidences"], dtype=float)
    bert_preds = np.asarray(bert_result["artifacts"]["TestPredictions"], dtype=int)
    bert_probs = np.asarray(bert_result["artifacts"]["PredConfidences"], dtype=float)

    categories: list[str] = []
    for y_true, d_pred, d_prob, b_pred, b_prob in zip(
        test_labels, distil_preds, distil_probs, bert_preds, bert_probs
    ):
        categories.append(
            classify_error_category(
                true_label=int(y_true),
                distilbert_pred=int(d_pred),
                distilbert_prob=float(d_prob),
                bert_pred=int(b_pred),
                bert_prob=float(b_prob),
            )
        )

    error_df = pd.DataFrame(
        {
            "review_text": test_texts,
            "true_label": test_labels,
            "baseline_pred": base_preds,
            "distilbert_pred": distil_preds,
            "distilbert_prob": np.round(distil_probs, 6),
            "bert_pred": bert_preds,
            "bert_prob": np.round(bert_probs, 6),
            "error_category": categories,
        }
    )
    error_csv_path = out_dir / "error_analysis.csv"
    error_df.to_csv(error_csv_path, index=False, encoding="utf-8")
    category_counts = dict(Counter(categories))
    logger.info("Saved error analysis CSV (%d rows) to %s", len(error_df), error_csv_path)
    logger.info("Error category distribution: %s", category_counts)

    # 3. Generate 300-DPI Matplotlib visualizations
    p1 = _plot_classification_comparison(experiments, plots_dir)
    p2 = _plot_efficiency_tradeoff(experiments, plots_dir)
    p3 = _plot_confusion_matrices(experiments, plots_dir)
    logger.info("Saved 300-DPI figures: %s, %s, %s", p1.name, p2.name, p3.name)

    # 4. Serialize comprehensive results.json (excluding raw NumPy prediction arrays)
    serializable_experiments: list[dict[str, Any]] = []
    for exp in experiments:
        exp_copy = {k: v for k, v in exp.items() if k != "artifacts"}
        exp_copy["saved_model_dir"] = exp["artifacts"]["ModelDir"]
        serializable_experiments.append(exp_copy)

    # Compute key deltas for quick inspection in results.json
    f1_gain_distil_over_base = round(
        distilbert_result["test_metrics"]["f1"] - baseline_result["test_metrics"]["f1"], 6
    )
    f1_gain_bert_over_distil = round(
        bert_result["test_metrics"]["f1"] - distilbert_result["test_metrics"]["f1"], 6
    )

    aggregated_payload: dict[str, Any] = {
        "project_title": (
            "Task-Specific Adaptation of Pretrained Language Models: "
            "Fine-Tuning and Performance Analysis on English Sentiment Classification"
        ),
        "config": config.to_dict(),
        "environment": environment_metadata,
        "dataset_summary": {
            "execution_mode": dataset_stats["execution_mode"],
            "overall_active_truncation_percentage": dataset_stats[
                "overall_active_truncation_percentage"
            ],
            "active_split_sizes": {
                split_name: info["num_examples"]
                for split_name, info in dataset_stats["active_splits"].items()
            },
        },
        "experiments": serializable_experiments,
        "comparative_highlights": {
            "f1_gain_finetuned_distilbert_vs_frozen_baseline": f1_gain_distil_over_base,
            "f1_gain_finetuned_bert_vs_finetuned_distilbert": f1_gain_bert_over_distil,
            "error_category_counts": category_counts,
        },
        "generated_files": {
            "summary_metrics_csv": str(summary_csv_path),
            "error_analysis_csv": str(error_csv_path),
            "plots": [str(p1), str(p2), str(p3)],
        },
    }

    results_json_path = out_dir / "results.json"
    with results_json_path.open("w", encoding="utf-8") as fp:
        json.dump(aggregated_payload, fp, indent=2)
    logger.info("Saved aggregated experiment results to %s", results_json_path)

    return aggregated_payload
