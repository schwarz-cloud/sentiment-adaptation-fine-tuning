"""Experiments 2 & 3: Supervised end-to-end fine-tuning of DistilBERT and BERT-base."""

from __future__ import annotations

import gc
import inspect
import logging
import math
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import Dataset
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
    EvalPrediction,
    Trainer,
    TrainingArguments,
)

from src.config import ExperimentConfig, get_compute_device, set_global_seed
from src.data_pipeline import PreparedSplits

logger = logging.getLogger(__name__)


@dataclass
class ResourceMonitor:
    """Tracks parameter counts, checkpoint size, training wall-clock time, VRAM, and latency."""

    device: torch.device
    fp16: bool = False
    _train_start_time: float = 0.0
    training_time_seconds: float = 0.0
    peak_vram_mb: float = 0.0

    @property
    def cuda_active(self) -> bool:
        """Return True when monitoring an active CUDA device."""
        return self.device.type == "cuda" and torch.cuda.is_available()

    @staticmethod
    def count_parameters(model: torch.nn.Module) -> tuple[int, int]:
        """Return ``(total_parameters, trainable_parameters)`` for ``model``."""
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return int(total), int(trainable)

    def start_training(self) -> None:
        """Reset peak CUDA memory counters (if available) and start wall-clock timer."""
        if self.cuda_active:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
        self._train_start_time = time.perf_counter()

    def stop_training(self) -> None:
        """Synchronize device, stop training timer, and record peak allocated GPU memory."""
        if self.cuda_active:
            torch.cuda.synchronize(self.device)
            self.peak_vram_mb = round(
                torch.cuda.max_memory_allocated(self.device) / (1024 ** 2), 2
            )
        else:
            self.peak_vram_mb = 0.0
        self.training_time_seconds = time.perf_counter() - self._train_start_time

    @staticmethod
    def measure_checkpoint_size_mb(checkpoint_dir: str | Path) -> float:
        """Compute total disk usage in megabytes across all files in ``checkpoint_dir``."""
        folder = Path(checkpoint_dir)
        if not folder.exists():
            return 0.0
        total_bytes = sum(
            item.stat().st_size for item in folder.rglob("*") if item.is_file()
        )
        return round(total_bytes / (1024 ** 2), 2)

    @torch.no_grad()
    def measure_test_inference(
        self,
        model: torch.nn.Module,
        dataloader: DataLoader,
        num_examples: int,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Run warm-up pass followed by synchronized test-set inference and softmax scoring.

        Args:
            model: Fine-tuned sequence classification model.
            dataloader: Dynamically padded ``DataLoader`` over the held-out test set.
            num_examples: Total number of test examples.

        Returns:
            Tuple of ``(predictions, softmax_probabilities, total_seconds, ms_per_review)``.
        """
        model.eval()
        model.to(self.device)

        # Warm-up pass on a single batch to initialize CUDA kernels / allocator caches.
        warmup_batch = next(iter(dataloader))
        warmup_inputs = {
            k: v.to(self.device)
            for k, v in warmup_batch.items()
            if k in {"input_ids", "attention_mask", "token_type_ids"}
        }
        with torch.amp.autocast("cuda", enabled=(self.cuda_active and self.fp16)):
            _ = model(**warmup_inputs)

        if self.cuda_active:
            torch.cuda.synchronize(self.device)

        all_probs: list[np.ndarray] = []
        start_infer = time.perf_counter()
        for batch in dataloader:
            model_inputs = {
                k: v.to(self.device)
                for k, v in batch.items()
                if k in {"input_ids", "attention_mask", "token_type_ids"}
            }
            with torch.amp.autocast("cuda", enabled=(self.cuda_active and self.fp16)):
                logits = model(**model_inputs).logits
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            all_probs.append(probs)

        if self.cuda_active:
            torch.cuda.synchronize(self.device)
        total_seconds = time.perf_counter() - start_infer

        prob_matrix = np.vstack(all_probs)
        preds = np.argmax(prob_matrix, axis=1).astype(np.int64)
        ms_per_review = (total_seconds * 1000.0) / max(num_examples, 1)
        return preds, prob_matrix, total_seconds, ms_per_review


def _compute_classification_metrics(eval_pred: EvalPrediction) -> dict[str, float]:
    """Compute validation metrics for Hugging Face ``Trainer`` best-checkpoint selection."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, pos_label=1, zero_division=0)),
        "recall": float(recall_score(labels, preds, pos_label=1, zero_division=0)),
        "f1": float(f1_score(labels, preds, pos_label=1, zero_division=0)),
    }


def _tokenize_split_for_trainer(
    dataset: Dataset,
    tokenizer: Any,
    max_length: int,
) -> Dataset:
    """Tokenize a dataset split with truncation and dynamic padding deferred to collator."""

    def _encode(batch: dict[str, list[Any]]) -> dict[str, Any]:
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            padding=False,
        )

    tokenized = dataset.map(_encode, batched=True, remove_columns=["text"], desc="Tokenizing")
    tokenized = tokenized.rename_column("label", "labels")
    return tokenized


def _build_training_arguments(
    tmp_checkpoint_dir: Path,
    config: ExperimentConfig,
    num_train_examples: int,
    cuda_active: bool,
    per_device_train_batch_size: int | None = None,
    per_device_eval_batch_size: int | None = None,
    gradient_accumulation_steps: int = 1,
    learning_rate: float | None = None,
    label_names: list[str] | None = None,
    gradient_checkpointing: bool = False,
) -> TrainingArguments:
    """Construct ``TrainingArguments`` compatibly across Transformers v4.x and v5.x."""
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    eval_key = "eval_strategy" if "eval_strategy" in ta_params else "evaluation_strategy"

    train_bs = per_device_train_batch_size or config.batch_size
    eval_bs = per_device_eval_batch_size or config.batch_size
    lr = learning_rate if learning_rate is not None else config.learning_rate

    micro_batches_per_epoch = max(1, math.ceil(num_train_examples / train_bs))
    steps_per_epoch = max(1, math.ceil(micro_batches_per_epoch / gradient_accumulation_steps))
    total_steps = steps_per_epoch * config.epochs
    warmup_steps = int(round(total_steps * config.warmup_ratio))

    kwargs: dict[str, Any] = {
        "output_dir": str(tmp_checkpoint_dir),
        "num_train_epochs": config.epochs,
        "per_device_train_batch_size": train_bs,
        "per_device_eval_batch_size": eval_bs,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "learning_rate": lr,
        "weight_decay": config.weight_decay,
        "optim": "adamw_torch",
        eval_key: "epoch",
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "f1",
        "greater_is_better": True,
        "fp16": bool(config.fp16 and cuda_active),
        "logging_strategy": "steps" if not config.smoke_test else "epoch",
        "logging_steps": 50,
        "seed": config.seed,
        "data_seed": config.seed,
        "report_to": "none",
        "dataloader_pin_memory": cuda_active,
    }
    if gradient_checkpointing:
        if "activation_checkpointing" in ta_params:
            kwargs["activation_checkpointing"] = True
            if "activation_checkpointing_kwargs" in ta_params:
                kwargs["activation_checkpointing_kwargs"] = {"use_reentrant": False}
        elif "gradient_checkpointing" in ta_params:
            kwargs["gradient_checkpointing"] = True
            if "gradient_checkpointing_kwargs" in ta_params:
                kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    if label_names is not None and "label_names" in ta_params:
        kwargs["label_names"] = label_names

    # Transformers >=5.0 deprecates warmup_ratio in favor of warmup_steps; compute exact steps.
    if "warmup_steps" in ta_params:
        kwargs["warmup_steps"] = warmup_steps
    elif "warmup_ratio" in ta_params:
        kwargs["warmup_ratio"] = config.warmup_ratio

    return TrainingArguments(**kwargs)


def _instantiate_trainer(
    model: torch.nn.Module,
    training_args: TrainingArguments,
    train_dataset: Dataset,
    eval_dataset: Dataset,
    tokenizer: Any,
    data_collator: DataCollatorWithPadding,
) -> Trainer:
    """Instantiate ``Trainer`` using ``processing_class`` (v4.46+/v5) or ``tokenizer`` (legacy)."""
    trainer_params = inspect.signature(Trainer.__init__).parameters
    kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "data_collator": data_collator,
        "compute_metrics": _compute_classification_metrics,
    }
    if "processing_class" in trainer_params:
        kwargs["processing_class"] = tokenizer
    else:
        kwargs["tokenizer"] = tokenizer
    return Trainer(**kwargs)


def finetune_and_evaluate_model(
    experiment_id: str,
    display_name: str,
    model_name: str,
    model_alias: str,
    splits: PreparedSplits,
    config: ExperimentConfig,
) -> dict[str, Any]:
    """Fine-tune a pretrained Transformer sequence classifier and evaluate on the held-out test set.

    Args:
        experiment_id: Canonical identifier for structured JSON outputs.
        display_name: Human-readable label for summary tables and figures.
        model_name: Hugging Face pretrained checkpoint identifier.
        model_alias: Subdirectory name under ``<output_dir>/models/<model_alias>/``.
        splits: Prepared train, validation, and test datasets.
        config: Global experiment configuration.

    Returns:
        Dictionary with validation/test classification metrics, efficiency telemetry,
        epoch-level training history, and per-example test predictions/probabilities.
    """
    set_global_seed(config.seed)
    device = get_compute_device()
    cuda_active = device.type == "cuda" and torch.cuda.is_available()

    logger.info(
        "Starting %s ('%s') on %s | epochs=%d | batch_size=%d | fp16=%s",
        display_name,
        model_name,
        device,
        config.epochs,
        config.batch_size,
        bool(config.fp16 and cuda_active),
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenized_train = _tokenize_split_for_trainer(splits.train, tokenizer, config.max_length)
    tokenized_val = _tokenize_split_for_trainer(splits.validation, tokenizer, config.max_length)
    tokenized_test = _tokenize_split_for_trainer(splits.test, tokenizer, config.max_length)

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    # Prevent Transformers 5.x from reverting LayerNorm weight/bias back to legacy
    # TensorFlow gamma/beta names during intermediate Trainer checkpoint saves,
    # ensuring load_best_model_at_end=True reloads every LayerNorm tensor cleanly.
    if hasattr(model, "_weight_conversions"):
        model._weight_conversions = []

    monitor = ResourceMonitor(device=device, fp16=bool(config.fp16 and cuda_active))
    total_params, trainable_params = monitor.count_parameters(model)

    tmp_ckpt_dir = Path(config.output_dir) / "_trainer_work" / model_alias
    if tmp_ckpt_dir.exists():
        shutil.rmtree(tmp_ckpt_dir, ignore_errors=True)

    training_args = _build_training_arguments(
        tmp_checkpoint_dir=tmp_ckpt_dir,
        config=config,
        num_train_examples=len(tokenized_train),
        cuda_active=cuda_active,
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

    # Save best fine-tuned model (loaded automatically via load_best_model_at_end=True) & tokenizer.
    final_model_dir = Path(config.output_dir) / "models" / model_alias
    if final_model_dir.exists():
        shutil.rmtree(final_model_dir, ignore_errors=True)
    final_model_dir.mkdir(parents=True, exist_ok=True)

    trainer.save_model(str(final_model_dir))
    tokenizer.save_pretrained(str(final_model_dir))
    checkpoint_size_mb = monitor.measure_checkpoint_size_mb(final_model_dir)

    # Extract clean epoch-level training & validation history before cleaning temp checkpoints.
    history_records: list[dict[str, Any]] = [
        dict(entry) for entry in trainer.state.log_history
    ]
    best_val_f1 = float(trainer.state.best_metric) if trainer.state.best_metric is not None else 0.0

    # Clean intermediate Trainer checkpoint folder to conserve disk space.
    shutil.rmtree(tmp_ckpt_dir, ignore_errors=True)

    # Prepare held-out test DataLoader (stripping labels prior to forward pass) for timed inference.
    test_features_only = tokenized_test.remove_columns(["labels"])
    test_loader = DataLoader(
        test_features_only,
        batch_size=config.batch_size,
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
    pos_probabilities = test_prob_matrix[:, 1]

    acc = float(accuracy_score(y_test, test_preds))
    prec = float(precision_score(y_test, test_preds, pos_label=1, zero_division=0))
    rec = float(recall_score(y_test, test_preds, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_test, test_preds, pos_label=1, zero_division=0))
    cm = confusion_matrix(y_test, test_preds, labels=[0, 1]).tolist()

    logger.info(
        "%s Test Results — Acc: %.4f | Prec: %.4f | Rec: %.4f | F1: %.4f | Train: %.2fs | VRAM: %.1f MB | Latency: %.3f ms/review",
        display_name,
        acc,
        prec,
        rec,
        f1,
        monitor.training_time_seconds,
        monitor.peak_vram_mb,
        infer_ms_per_review,
    )

    # Clean empty _trainer_work directory if no remaining files exist.
    work_root = Path(config.output_dir) / "_trainer_work"
    if work_root.exists() and not any(work_root.iterdir()):
        work_root.rmdir()

    del trainer, model
    gc.collect()
    if cuda_active:
        torch.cuda.empty_cache()

    return {
        "experiment_id": experiment_id,
        "display_name": display_name,
        "model_name": model_name,
        "model_alias": model_alias,
        "adaptation_strategy": "End-to-End Supervised Fine-Tuning (AdamW)",
        "validation_metrics": {
            "best_f1": round(best_val_f1, 6),
        },
        "test_metrics": {
            "accuracy": round(acc, 6),
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1": round(f1, 6),
            "confusion_matrix": cm,
        },
        "efficiency_metrics": {
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "trainable_percentage": round((trainable_params / total_params) * 100.0, 4),
            "checkpoint_size_mb": checkpoint_size_mb,
            "training_time_seconds": round(monitor.training_time_seconds, 4),
            "peak_vram_mb": monitor.peak_vram_mb,
            "inference_total_seconds": round(infer_total_sec, 4),
            "inference_ms_per_review": round(infer_ms_per_review, 4),
        },
        "training_history": history_records,
        "artifacts": {
            "TestPredictions": test_preds,
            "PredConfidences": pred_confidences,
            "PositiveProbabilities": pos_probabilities,
            "SoftmaxProbabilities": test_prob_matrix,
            "ModelDir": str(final_model_dir),
        },
    }
