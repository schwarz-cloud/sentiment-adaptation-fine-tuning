"""Experiment 1: Frozen DistilBERT mean-pooled embeddings + Logistic Regression baseline."""

from __future__ import annotations

import gc
import logging
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, DataCollatorWithPadding

from src.config import ExperimentConfig, get_compute_device, set_global_seed
from src.data_pipeline import PreparedSplits

logger = logging.getLogger(__name__)


def attention_mask_mean_pooling(
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute attention-mask-weighted mean pooling across non-padding tokens.

    Args:
        last_hidden_state: Contextual token embeddings of shape ``(batch, seq_len, hidden_dim)``.
        attention_mask: Binary mask of shape ``(batch, seq_len)`` (1 for real tokens, 0 for pad).

    Returns:
        Sentence embedding tensor of shape ``(batch, hidden_dim)``.
    """
    mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
    sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
    return sum_embeddings / sum_mask


def _build_tokenized_dataloader(
    texts: list[str],
    tokenizer: Any,
    max_length: int,
    batch_size: int,
    pin_memory: bool,
) -> DataLoader:
    """Tokenize texts with truncation and wrap in a dynamically padded ``DataLoader``."""
    encoded = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding=False,
        return_attention_mask=True,
    )
    records = [
        {
            "input_ids": encoded["input_ids"][i],
            "attention_mask": encoded["attention_mask"][i],
        }
        for i in range(len(texts))
    ]
    collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")
    return DataLoader(
        records,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
        pin_memory=pin_memory,
    )


@torch.no_grad()
def extract_mean_pooled_embeddings(
    encoder: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    """Extract frozen contextual embeddings with attention-mask-weighted mean pooling."""
    encoder.eval()
    all_embeddings: list[np.ndarray] = []

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        outputs = encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = attention_mask_mean_pooling(outputs.last_hidden_state, attention_mask)
        all_embeddings.append(pooled.cpu().numpy())

    return np.vstack(all_embeddings)


def run_baseline_experiment(
    splits: PreparedSplits,
    config: ExperimentConfig,
) -> dict[str, Any]:
    """Execute Experiment 1: Frozen ``distilbert-base-uncased`` + Scikit-learn ``LogisticRegression``.

    All Transformer parameters are frozen (``requires_grad=False``, ``eval()`` mode) so no
    untrained random classification head is used. Mean-pooled features are extracted from the
    training split to fit a regularized ``LogisticRegression(max_iter=1000, random_state=42)``
    classifier, which is then evaluated on the untouched test split with synchronized latency
    instrumentation.

    Args:
        splits: Cleaned and stratified dataset splits.
        config: Global experiment configuration.

    Returns:
        Dictionary containing classification metrics, confusion matrix, efficiency telemetry,
        and per-example test predictions/probabilities.
    """
    set_global_seed(config.seed)
    device = get_compute_device()
    cuda_active = device.type == "cuda"

    logger.info(
        "Starting Experiment 1 (Frozen '%s' + LogisticRegression) on %s...",
        config.distilbert_model_name,
        device,
    )

    tokenizer = AutoTokenizer.from_pretrained(config.distilbert_model_name)
    encoder = AutoModel.from_pretrained(config.distilbert_model_name)

    # Strictly freeze all pretrained encoder parameters and set eval() mode.
    for param in encoder.parameters():
        param.requires_grad = False
    encoder.eval()
    encoder.to(device)

    encoder_params = sum(p.numel() for p in encoder.parameters())

    train_texts = list(splits.train["text"])
    y_train = np.asarray(splits.train["label"], dtype=np.int64)
    val_texts = list(splits.validation["text"])
    y_val = np.asarray(splits.validation["label"], dtype=np.int64)
    test_texts = list(splits.test["text"])
    y_test = np.asarray(splits.test["label"], dtype=np.int64)

    train_loader = _build_tokenized_dataloader(
        train_texts, tokenizer, config.max_length, config.batch_size, pin_memory=cuda_active
    )
    val_loader = _build_tokenized_dataloader(
        val_texts, tokenizer, config.max_length, config.batch_size, pin_memory=cuda_active
    )
    test_loader = _build_tokenized_dataloader(
        test_texts, tokenizer, config.max_length, config.batch_size, pin_memory=cuda_active
    )

    if cuda_active:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    train_start = time.perf_counter()
    logger.info("Extracting frozen mean-pooled embeddings for %d training reviews...", len(train_texts))
    x_train = extract_mean_pooled_embeddings(encoder, train_loader, device)

    clf = LogisticRegression(max_iter=1000, random_state=config.seed)
    clf.fit(x_train, y_train)

    if cuda_active:
        torch.cuda.synchronize(device)
    training_time_seconds = time.perf_counter() - train_start
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
        if cuda_active
        else 0.0
    )

    # Optional validation check for completeness (without refitting on validation data).
    x_val = extract_mean_pooled_embeddings(encoder, val_loader, device)
    val_preds = clf.predict(x_val)
    val_f1 = float(f1_score(y_val, val_preds, pos_label=1, zero_division=0))
    logger.info("Baseline validation F1: %.4f", val_f1)

    # Save linear probe artifact and measure disk footprint.
    probe_dir = Path(config.output_dir) / "models" / "baseline_frozen_distilbert"
    probe_dir.mkdir(parents=True, exist_ok=True)
    probe_path = probe_dir / "logistic_regression_probe.joblib"
    joblib.dump(clf, probe_path)
    checkpoint_size_mb = round(probe_path.stat().st_size / (1024 ** 2), 4)

    linear_trainable_params = int(clf.coef_.size + clf.intercept_.size)
    total_params = int(encoder_params + linear_trainable_params)

    # Warm-up pass prior to synchronized test-set inference latency measurement.
    warmup_batch = next(iter(test_loader))
    with torch.no_grad():
        w_ids = warmup_batch["input_ids"].to(device)
        w_mask = warmup_batch["attention_mask"].to(device)
        w_out = encoder(input_ids=w_ids, attention_mask=w_mask)
        w_emb = attention_mask_mean_pooling(w_out.last_hidden_state, w_mask).cpu().numpy()
        _ = clf.predict_proba(w_emb)

    if cuda_active:
        torch.cuda.synchronize(device)

    infer_start = time.perf_counter()
    x_test = extract_mean_pooled_embeddings(encoder, test_loader, device)
    test_proba_matrix = clf.predict_proba(x_test)
    test_preds = np.argmax(test_proba_matrix, axis=1).astype(np.int64)
    if cuda_active:
        torch.cuda.synchronize(device)
    infer_total_seconds = time.perf_counter() - infer_start
    infer_ms_per_review = (infer_total_seconds * 1000.0) / max(len(y_test), 1)

    pred_confidences = np.max(test_proba_matrix, axis=1)
    pos_probabilities = test_proba_matrix[:, 1]

    acc = float(accuracy_score(y_test, test_preds))
    prec = float(precision_score(y_test, test_preds, pos_label=1, zero_division=0))
    rec = float(recall_score(y_test, test_preds, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_test, test_preds, pos_label=1, zero_division=0))
    cm = confusion_matrix(y_test, test_preds, labels=[0, 1]).tolist()

    logger.info(
        "Experiment 1 Test Results — Acc: %.4f | Prec: %.4f | Rec: %.4f | F1: %.4f | Latency: %.3f ms/review",
        acc,
        prec,
        rec,
        f1,
        infer_ms_per_review,
    )

    del encoder
    gc.collect()
    if cuda_active:
        torch.cuda.empty_cache()

    return {
        "experiment_id": "exp1_baseline_frozen_distilbert",
        "display_name": "Frozen DistilBERT + LogReg",
        "model_name": config.distilbert_model_name,
        "adaptation_strategy": "Frozen Encoder (Mean Pooling) + LogisticRegression",
        "validation_metrics": {
            "f1": round(val_f1, 6),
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
            "trainable_parameters": linear_trainable_params,
            "trainable_percentage": round((linear_trainable_params / total_params) * 100.0, 6),
            "checkpoint_size_mb": checkpoint_size_mb,
            "training_time_seconds": round(training_time_seconds, 4),
            "peak_vram_mb": peak_vram_mb,
            "inference_total_seconds": round(infer_total_seconds, 4),
            "inference_ms_per_review": round(infer_ms_per_review, 4),
        },
        "training_history": [],
        "artifacts": {
            "TestPredictions": test_preds,
            "PredConfidences": pred_confidences,
            "PositiveProbabilities": pos_probabilities,
            "ModelDir": str(probe_dir),
        },
    }
