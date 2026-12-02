#!/usr/bin/env python3
"""CLI entrypoint orchestrating Phases 1–5 of the PLM sentiment adaptation study.

Must set CUDA_VISIBLE_DEVICES and HF_HUB_DISABLE_XET prior to importing PyTorch
or Hugging Face libraries so multi-GPU environments (e.g., Kaggle T4 x2) run on
a single GPU with unskewed wall-clock timing and peak VRAM measurements.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")

import argparse
import logging
import sys
import time

from src.baseline_experiment import run_baseline_experiment
from src.config import ExperimentConfig, log_environment_metadata, set_global_seed
from src.data_pipeline import load_and_prepare_data
from src.evaluation import compile_evaluation_artifacts
from src.finetune_trainer import finetune_and_evaluate_model


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line flags for smoke-testing and custom output directories."""
    parser = argparse.ArgumentParser(
        description=(
            "Task-Specific Adaptation of Pretrained Language Models: "
            "Fine-Tuning and Performance Analysis on English Sentiment Classification"
        )
    )
    parser.add_argument(
        "--smoke_test",
        action="store_true",
        help=(
            "Run rapid local validation (32 train / 16 val / 16 test samples, "
            "1 epoch, fp16=False) to verify end-to-end pipeline execution."
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs",
        help="Directory where checkpoints, JSON logs, CSV tables, and 300-DPI plots are saved.",
    )
    return parser.parse_args(argv)


def configure_logging() -> None:
    """Configure structured timestamped console logging."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    for noisy_logger in ("httpx", "httpx2", "httpcore", "httpcore2", "urllib3"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)


def main(argv: list[str] | None = None) -> int:
    """Run all five experimental phases sequentially."""
    configure_logging()
    logger = logging.getLogger("run_experiments")
    pipeline_start = time.perf_counter()

    args = parse_args(argv)
    config = ExperimentConfig(
        output_dir=args.output_dir,
        smoke_test=bool(args.smoke_test),
    )

    mode_banner = "SMOKE TEST (32/16/16, 1 epoch, fp16=False)" if config.smoke_test else "FULL BENCHMARK (IMDb 20k/5k/25k, 3 epochs)"
    logger.info("=" * 80)
    logger.info("Execution Mode : %s", mode_banner)
    logger.info("Output Dir     : %s", config.output_path.resolve())
    logger.info("=" * 80)

    # -------------------------------------------------------------------------
    # Phase 1: Reproducibility & Hardware Telemetry
    # -------------------------------------------------------------------------
    logger.info("[Phase 1/5] Enforcing global seed (%d) and logging environment metadata...", config.seed)
    set_global_seed(config.seed)
    env_metadata = log_environment_metadata(config.output_dir)
    logger.info(
        "Hardware detected: %s | PyTorch %s | Transformers %s | fp16=%s",
        env_metadata["gpu_device_name"],
        env_metadata["pytorch_version"],
        env_metadata["transformers_version"],
        config.fp16,
    )

    # -------------------------------------------------------------------------
    # Phase 2: Dataset Ingestion, HTML Cleaning & Stratified Splitting
    # -------------------------------------------------------------------------
    logger.info("[Phase 2/5] Preparing IMDb dataset splits and computing sanity checks...")
    splits = load_and_prepare_data(config)

    # -------------------------------------------------------------------------
    # Phase 3: Experiment 1 — Valid Non-Fine-Tuned Baseline
    # -------------------------------------------------------------------------
    logger.info("[Phase 3/5] Running Experiment 1: Frozen DistilBERT + LogisticRegression...")
    baseline_result = run_baseline_experiment(splits=splits, config=config)

    # -------------------------------------------------------------------------
    # Phase 4: Experiments 2 & 3 — Supervised End-to-End Fine-Tuning
    # -------------------------------------------------------------------------
    logger.info("[Phase 4/5] Running Experiment 2: Supervised Fine-Tuning of DistilBERT...")
    distilbert_result = finetune_and_evaluate_model(
        experiment_id="exp2_finetuned_distilbert",
        display_name="Fine-Tuned DistilBERT",
        model_name=config.distilbert_model_name,
        model_alias="distilbert_finetuned",
        splits=splits,
        config=config,
    )

    logger.info("[Phase 4/5] Running Experiment 3: Supervised Fine-Tuning of BERT-base...")
    bert_result = finetune_and_evaluate_model(
        experiment_id="exp3_finetuned_bert_base",
        display_name="Fine-Tuned BERT-base",
        model_name=config.bert_model_name,
        model_alias="bert_finetuned",
        splits=splits,
        config=config,
    )

    # -------------------------------------------------------------------------
    # Phase 5: Comparative Evaluation, Plotting & Error Analysis
    # -------------------------------------------------------------------------
    logger.info("[Phase 5/5] Aggregating metrics, rendering 300-DPI plots, and exporting error analysis...")
    compile_evaluation_artifacts(
        baseline_result=baseline_result,
        distilbert_result=distilbert_result,
        bert_result=bert_result,
        test_texts=list(splits.test["text"]),
        test_labels=[int(lbl) for lbl in splits.test["label"]],
        config=config,
        environment_metadata=env_metadata,
        dataset_stats=splits.stats,
    )

    elapsed = time.perf_counter() - pipeline_start
    logger.info("=" * 80)
    logger.info("All 5 phases completed successfully in %.2f seconds.", elapsed)
    logger.info("Artifacts written to: %s", config.output_path.resolve())
    logger.info("=" * 80)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
