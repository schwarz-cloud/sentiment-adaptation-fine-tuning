#!/usr/bin/env python3
"""Standalone runner for Experiment 4: Qwen/Qwen2.5-1.5B with LoRA (PEFT) on IMDb.

Designed to run independently (e.g., in a dedicated Kaggle GPU T4 session) without
re-running Experiments 1–3 while guaranteeing 100% identical train/validation/test
splits via ``ExperimentConfig(seed=42)`` and ``load_and_split_imdb``.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")

import argparse
import gc
import json
import logging
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import peft.import_utils as _peft_import_utils
import torch
import transformers
from peft import LoraConfig, TaskType, get_peft_model


def _guard_peft_optional_backends() -> None:
    """Prevent incompatible preinstalled Kaggle/Colab packages (e.g. torchao 0.10) from crashing PEFT."""
    for attr_name, submodule_path in (
        ("is_torchao_available", "peft.tuners.lora.torchao"),
        ("is_gptqmodel_available", "peft.tuners.lora.gptq"),
    ):
        orig_fn = getattr(_peft_import_utils, attr_name, None)
        if orig_fn is None:
            continue

        def _make_safe(fn: Any) -> Any:
            def _safe_check(*args: Any, **kwargs: Any) -> bool:
                try:
                    return bool(fn(*args, **kwargs))
                except ImportError:
                    return False

            return _safe_check

        safe_fn = _make_safe(orig_fn)
        setattr(_peft_import_utils, attr_name, safe_fn)
        try:
            submod = __import__(submodule_path, fromlist=[attr_name])
            if hasattr(submod, attr_name):
                setattr(submod, attr_name, safe_fn)
        except Exception:
            pass


_guard_peft_optional_backends()
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
)

from src.config import (
    ExperimentConfig,
    get_compute_device,
    log_environment_metadata,
    set_global_seed,
)
from src.data_pipeline import PreparedSplits, load_and_split_imdb
from src.finetune_trainer import (
    ResourceMonitor,
    _build_training_arguments,
    _instantiate_trainer,
    _tokenize_split_for_trainer,
)

QWEN_MODEL_NAME = "Qwen/Qwen2.5-1.5B"
QWEN_MODEL_ALIAS = "qwen2.5-1.5b-lora"
QWEN_TRAIN_BATCH_SIZE = 8
QWEN_EVAL_BATCH_SIZE = 8
QWEN_GRAD_ACCUM_STEPS = 2  # 8 * 2 = 16 effective batch size (matches Experiments 2 & 3)
QWEN_LEARNING_RATE = 1e-4


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for standalone Qwen2.5-1.5B LoRA execution."""
    parser = argparse.ArgumentParser(
        description="Experiment 4: Parameter-Efficient Fine-Tuning of Qwen/Qwen2.5-1.5B with LoRA on IMDb"
    )
    parser.add_argument(
        "--smoke_test",
        action="store_true",
        help=(
            "Run rapid local validation (32 train / 16 val / 16 test samples, "
            "1 epoch, fp16=False) to verify end-to-end LoRA pipeline execution."
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs",
        help="Directory where qwen_results.json, qwen_predictions.csv, and LoRA weights are saved.",
    )
    return parser.parse_args(argv)


def configure_logging() -> None:
    """Configure structured timestamped console logging and silence HTTP noise."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    for noisy_logger in ("httpx", "httpx2", "httpcore", "httpcore2", "urllib3"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)


def _load_qwen_sequence_classifier(
    model_name: str,
    cuda_active: bool,
) -> tuple[Any, torch.nn.Module]:
    """Load ``Qwen/Qwen2.5-1.5B`` tokenizer & classifier and attach LoRA adapters.

    Loads weights in uniform FP32 so PyTorch AMP (``fp16=True``) autocasts forward
    passes cleanly on GPU without ``Half != float`` dtype mismatches during non-AMP
    validation in ``ModulesToSaveWrapper`` (``score`` head). On CUDA, enables
    non-reentrant gradient checkpointing + ``enable_input_require_grads()`` so peak
    VRAM at ``batch_size=8, max_length=512`` stays comfortably around ~7.5 GB on a
    16 GB Kaggle T4 GPU.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    hf_ver_parts = tuple(int(p) for p in transformers.__version__.split(".")[:2] if p.isdigit())
    dtype_kwarg = "dtype" if hf_ver_parts >= (4, 46) else "torch_dtype"

    base_model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        low_cpu_mem_usage=True,
        **{dtype_kwarg: torch.float32},
    )

    if getattr(base_model.config, "pad_token_id", None) is None:
        base_model.config.pad_token_id = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        )
    base_model.config.use_cache = False

    if hasattr(base_model, "_weight_conversions"):
        base_model._weight_conversions = []

    if cuda_active:
        if hasattr(base_model, "activation_checkpointing_enable"):
            base_model.activation_checkpointing_enable(
                activation_checkpointing_kwargs={"use_reentrant": False}
            )
        else:
            base_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        base_model.enable_input_require_grads()

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.SEQ_CLS,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    peft_model = get_peft_model(base_model, lora_config)

    return tokenizer, peft_model


def run_qwen_lora_experiment(
    splits: PreparedSplits,
    config: ExperimentConfig,
    env_metadata: dict[str, Any],
) -> dict[str, Any]:
    """Train and evaluate ``Qwen/Qwen2.5-1.5B`` with LoRA on the identical IMDb splits."""
    logger = logging.getLogger("qwen_lora")
    set_global_seed(config.seed)
    device = get_compute_device()
    cuda_active = device.type == "cuda" and torch.cuda.is_available()
    fp16_active = bool(config.fp16 and cuda_active)

    logger.info(
        "Loading '%s' with LoRA (r=16, alpha=32, dropout=0.05) on %s | epochs=%d | bs=%d x %d | lr=%g | fp16=%s",
        QWEN_MODEL_NAME,
        device,
        config.epochs,
        QWEN_TRAIN_BATCH_SIZE,
        QWEN_GRAD_ACCUM_STEPS,
        QWEN_LEARNING_RATE,
        fp16_active,
    )

    tokenizer, model = _load_qwen_sequence_classifier(
        model_name=QWEN_MODEL_NAME,
        cuda_active=cuda_active,
    )

    monitor = ResourceMonitor(device=device, fp16=fp16_active)
    total_params, trainable_params = monitor.count_parameters(model)
    trainable_pct = round((trainable_params / max(total_params, 1)) * 100.0, 4)
    logger.info(
        "Qwen2.5-1.5B + LoRA parameter count: total=%d | trainable=%d (%.4f%%)",
        total_params,
        trainable_params,
        trainable_pct,
    )

    # On CPU-only smoke tests, cap sequence length at 64 tokens so 1.55B-parameter
    # forward/backward validation completes quickly; full & GPU runs use config.max_length (512).
    effective_max_length = 64 if (config.smoke_test and not cuda_active) else config.max_length
    tokenized_train = _tokenize_split_for_trainer(splits.train, tokenizer, effective_max_length)
    tokenized_val = _tokenize_split_for_trainer(splits.validation, tokenizer, effective_max_length)
    tokenized_test = _tokenize_split_for_trainer(splits.test, tokenizer, effective_max_length)

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")

    tmp_ckpt_dir = Path(config.output_dir) / "_trainer_work" / QWEN_MODEL_ALIAS
    if tmp_ckpt_dir.exists():
        shutil.rmtree(tmp_ckpt_dir, ignore_errors=True)

    training_args = _build_training_arguments(
        tmp_checkpoint_dir=tmp_ckpt_dir,
        config=config,
        num_train_examples=len(tokenized_train),
        cuda_active=cuda_active,
        per_device_train_batch_size=QWEN_TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=QWEN_EVAL_BATCH_SIZE,
        gradient_accumulation_steps=QWEN_GRAD_ACCUM_STEPS,
        learning_rate=QWEN_LEARNING_RATE,
        label_names=["labels"],
        gradient_checkpointing=cuda_active,
    )

    trainer = _instantiate_trainer(
        model=model,
        training_args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    monitor.start_training()
    trainer.train()
    monitor.stop_training()

    # Save best LoRA adapter + classification head and tokenizer.
    final_model_dir = Path(config.output_dir) / "models" / QWEN_MODEL_ALIAS
    if final_model_dir.exists():
        shutil.rmtree(final_model_dir, ignore_errors=True)
    final_model_dir.mkdir(parents=True, exist_ok=True)

    trainer.model.save_pretrained(str(final_model_dir))
    tokenizer.save_pretrained(str(final_model_dir))
    model_size_mb = monitor.measure_checkpoint_size_mb(final_model_dir)

    history_records: list[dict[str, Any]] = [
        dict(entry) for entry in trainer.state.log_history
    ]
    best_val_f1 = (
        float(trainer.state.best_metric) if trainer.state.best_metric is not None else 0.0
    )

    shutil.rmtree(tmp_ckpt_dir, ignore_errors=True)
    work_root = Path(config.output_dir) / "_trainer_work"
    if work_root.exists() and not any(work_root.iterdir()):
        work_root.rmdir()

    # Synchronized held-out test-set evaluation and latency profiling.
    test_features_only = tokenized_test.remove_columns(["labels"])
    test_loader = DataLoader(
        test_features_only,
        batch_size=QWEN_EVAL_BATCH_SIZE,
        shuffle=False,
        collate_fn=data_collator,
        pin_memory=cuda_active,
    )

    y_test = np.asarray(splits.test["label"], dtype=np.int64)
    test_preds, test_prob_matrix, infer_total_sec, infer_ms_per_review = (
        monitor.measure_test_inference(
            model=trainer.model,
            dataloader=test_loader,
            num_examples=len(y_test),
        )
    )
    pred_confidences = np.max(test_prob_matrix, axis=1)

    acc = round(float(accuracy_score(y_test, test_preds)), 6)
    prec = round(float(precision_score(y_test, test_preds, pos_label=1, zero_division=0)), 6)
    rec = round(float(recall_score(y_test, test_preds, pos_label=1, zero_division=0)), 6)
    f1 = round(float(f1_score(y_test, test_preds, pos_label=1, zero_division=0)), 6)
    cm = confusion_matrix(y_test, test_preds, labels=[0, 1]).tolist()

    training_time_sec = round(monitor.training_time_seconds, 4)
    infer_total_sec_rounded = round(infer_total_sec, 4)
    infer_ms_rounded = round(infer_ms_per_review, 4)

    logger.info(
        "Experiment 4 (Qwen2.5-1.5B LoRA) Test Results — Acc: %.4f | Prec: %.4f | Rec: %.4f | F1: %.4f | Train: %.2fs | VRAM: %.1f MB | Latency: %.3f ms/review",
        acc,
        prec,
        rec,
        f1,
        training_time_sec,
        monitor.peak_vram_mb,
        infer_ms_rounded,
    )

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Export per-example test predictions CSV.
    predictions_df = pd.DataFrame(
        {
            "review_text": list(splits.test["text"]),
            "true_label": [int(lbl) for lbl in y_test],
            "qwen_pred": [int(p) for p in test_preds],
            "qwen_prob": np.round(pred_confidences, 6),
        }
    )
    predictions_csv_path = out_dir / "qwen_predictions.csv"
    predictions_df.to_csv(predictions_csv_path, index=False, encoding="utf-8")
    logger.info("Saved Qwen test predictions (%d rows) to %s", len(predictions_df), predictions_csv_path)

    # Export structured qwen_results.json with both flat required keys and schema-aligned blocks.
    results_payload: dict[str, Any] = {
        "experiment_id": "exp4_qwen2_5_1_5b_lora",
        "display_name": "Qwen2.5-1.5B (LoRA)",
        "model_name": QWEN_MODEL_NAME,
        "model_alias": QWEN_MODEL_ALIAS,
        "adaptation_strategy": "Parameter-Efficient Fine-Tuning (LoRA r=16, alpha=32, q/k/v/o_proj)",
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "confusion_matrix": cm,
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "trainable_percentage": trainable_pct,
        "model_size_mb": model_size_mb,
        "training_time_sec": training_time_sec,
        "peak_vram_mb": monitor.peak_vram_mb,
        "inference_total_sec": infer_total_sec_rounded,
        "inference_ms_per_review": infer_ms_rounded,
        "lora_hyperparameters": {
            "r": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.05,
            "bias": "none",
            "task_type": "SEQ_CLS",
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
            "per_device_train_batch_size": QWEN_TRAIN_BATCH_SIZE,
            "per_device_eval_batch_size": QWEN_EVAL_BATCH_SIZE,
            "gradient_accumulation_steps": QWEN_GRAD_ACCUM_STEPS,
            "effective_train_batch_size": QWEN_TRAIN_BATCH_SIZE * QWEN_GRAD_ACCUM_STEPS,
            "learning_rate": QWEN_LEARNING_RATE,
            "weight_decay": config.weight_decay,
            "warmup_ratio": config.warmup_ratio,
            "epochs": config.epochs,
            "max_length": config.max_length,
            "fp16": fp16_active,
            "seed": config.seed,
        },
        "metrics": {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "confusion_matrix": cm,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "trainable_percentage": trainable_pct,
            "model_size_mb": model_size_mb,
            "training_time_sec": training_time_sec,
            "peak_vram_mb": monitor.peak_vram_mb,
            "inference_total_sec": infer_total_sec_rounded,
            "inference_ms_per_review": infer_ms_rounded,
        },
        "validation_metrics": {
            "best_f1": round(best_val_f1, 6),
        },
        "test_metrics": {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "confusion_matrix": cm,
        },
        "efficiency_metrics": {
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "trainable_percentage": trainable_pct,
            "checkpoint_size_mb": model_size_mb,
            "training_time_seconds": training_time_sec,
            "peak_vram_mb": monitor.peak_vram_mb,
            "inference_total_seconds": infer_total_sec_rounded,
            "inference_ms_per_review": infer_ms_rounded,
        },
        "training_history": history_records,
        "environment": env_metadata,
        "saved_model_dir": str(final_model_dir),
        "predictions_csv": str(predictions_csv_path),
    }

    results_json_path = out_dir / "qwen_results.json"
    with results_json_path.open("w", encoding="utf-8") as fp:
        json.dump(results_payload, fp, indent=2)
    logger.info("Saved Qwen experiment results to %s", results_json_path)

    del trainer, model
    gc.collect()
    if cuda_active:
        torch.cuda.empty_cache()

    return results_payload


def main(argv: list[str] | None = None) -> int:
    """Entry point orchestrating standalone Experiment 4 execution."""
    configure_logging()
    logger = logging.getLogger("run_qwen_experiment")
    start_wall = time.perf_counter()

    args = parse_args(argv)
    config = ExperimentConfig(
        output_dir=args.output_dir,
        smoke_test=bool(args.smoke_test),
    )

    mode_str = (
        "SMOKE TEST (32/16/16, 1 epoch, fp16=False)"
        if config.smoke_test
        else "FULL BENCHMARK (IMDb 20k/5k/25k, 3 epochs)"
    )
    logger.info("=" * 80)
    logger.info("Experiment 4   : Qwen/Qwen2.5-1.5B + LoRA Sequence Classification")
    logger.info("Execution Mode : %s", mode_str)
    logger.info("Output Dir     : %s", config.output_path.resolve())
    logger.info("=" * 80)

    set_global_seed(config.seed)
    env_metadata = log_environment_metadata(config.output_dir)
    splits = load_and_split_imdb(config)
    run_qwen_lora_experiment(splits=splits, config=config, env_metadata=env_metadata)

    elapsed = time.perf_counter() - start_wall
    logger.info("=" * 80)
    logger.info("Experiment 4 completed successfully in %.2f seconds.", elapsed)
    logger.info("Artifacts written to: %s", config.output_path.resolve())
    logger.info("=" * 80)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
