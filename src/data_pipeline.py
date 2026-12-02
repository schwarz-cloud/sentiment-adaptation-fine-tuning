"""IMDb dataset loading, HTML tag cleaning, stratified splitting, and sanity checks."""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from datasets import Dataset, DatasetDict, load_dataset
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

from src.config import ExperimentConfig

logger = logging.getLogger(__name__)

_BR_TAG_RE = re.compile(r"<br\s*/?>", flags=re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"</?[a-zA-Z][^>]*>")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


@dataclass
class PreparedSplits:
    """Container holding cleaned and stratified train, validation, and test datasets."""

    train: Dataset
    validation: Dataset
    test: Dataset
    stats: dict[str, Any]


def strip_html_tags(text: str) -> str:
    """Strip residual HTML tags (such as ``<br />``) without altering punctuation or casing.

    Line-break tags are replaced with a single space so adjacent words separated only
    by ``<br />`` do not concatenate; remaining HTML markup tags are removed cleanly.

    Args:
        text: Raw movie review string.

    Returns:
        Cleaned review string preserving original casing and punctuation.
    """
    cleaned = _BR_TAG_RE.sub(" ", text)
    cleaned = _HTML_TAG_RE.sub("", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    return cleaned.strip()


def _stratified_subsample(dataset: Dataset, n_samples: int, seed: int) -> Dataset:
    """Select an exact stratified subsample of size ``n_samples`` from ``dataset``."""
    labels = np.asarray(dataset["label"])
    indices = np.arange(len(dataset))
    selected_idx, _ = train_test_split(
        indices,
        train_size=n_samples,
        random_state=seed,
        stratify=labels,
    )
    selected_idx = np.sort(selected_idx)
    return dataset.select(selected_idx.tolist())


def _compute_split_stats(
    dataset: Dataset,
    tokenizer: Any,
    max_length: int,
) -> dict[str, Any]:
    """Compute exact class balance and truncation rate at ``max_length`` for a split."""
    labels = list(dataset["label"])
    counts = Counter(labels)
    total = len(labels)
    neg_count = int(counts.get(0, 0))
    pos_count = int(counts.get(1, 0))

    texts = list(dataset["text"])
    encoded = tokenizer(
        texts,
        add_special_tokens=True,
        truncation=False,
        padding=False,
        return_attention_mask=False,
        return_token_type_ids=False,
        verbose=False,
    )
    lengths = [len(ids) for ids in encoded["input_ids"]]
    truncated_count = sum(1 for length in lengths if length > max_length)
    truncated_pct = round((truncated_count / total) * 100.0, 4) if total > 0 else 0.0

    return {
        "num_examples": total,
        "class_counts": {
            "negative_0": neg_count,
            "positive_1": pos_count,
        },
        "class_ratios": {
            "negative_0": round(neg_count / total, 6) if total > 0 else 0.0,
            "positive_1": round(pos_count / total, 6) if total > 0 else 0.0,
        },
        "token_length_summary": {
            "mean_tokens": round(float(np.mean(lengths)), 2) if lengths else 0.0,
            "median_tokens": round(float(np.median(lengths)), 2) if lengths else 0.0,
            "p95_tokens": round(float(np.percentile(lengths, 95)), 2) if lengths else 0.0,
            "max_tokens": int(max(lengths)) if lengths else 0,
        },
        "truncated_at_max_length": {
            "max_length": max_length,
            "truncated_count": truncated_count,
            "truncated_percentage": truncated_pct,
        },
    }


def load_and_split_imdb(config: ExperimentConfig) -> PreparedSplits:
    """Load ``stanfordnlp/imdb``, clean HTML markup, perform 80/20 stratified split, and log stats.

    The original 25,000-example ``train`` split is partitioned via a stratified 80/20
    split (``random_state=42``) into 20,000 training and 5,000 validation reviews.
    The 25,000-example ``test`` split remains strictly untouched until final evaluation.
    When ``config.smoke_test`` is enabled, stratified subsamples of 32/16/16 are drawn
    from the prepared train/validation/test splits for rapid end-to-end verification.

    Args:
        config: Experiment configuration object.

    Returns:
        ``PreparedSplits`` containing ``train``, ``validation``, ``test`` datasets and logged stats.
    """
    logger.info("Loading dataset '%s'...", config.dataset_name)
    raw_datasets = load_dataset(
        config.dataset_name,
        split={"train": "train", "test": "test"},
    )

    raw_train: Dataset = raw_datasets["train"]
    raw_test: Dataset = raw_datasets["test"]
    logger.info(
        "Loaded raw IMDb splits — train: %d, test: %d",
        len(raw_train),
        len(raw_test),
    )

    # Stratified 80/20 split on original 25,000 train set BEFORE any model training.
    all_train_indices = np.arange(len(raw_train))
    all_train_labels = np.asarray(raw_train["label"])
    train_idx, val_idx = train_test_split(
        all_train_indices,
        test_size=config.val_split,
        random_state=config.seed,
        stratify=all_train_labels,
    )

    full_train_split = raw_train.select(train_idx.tolist())
    full_val_split = raw_train.select(val_idx.tolist())
    full_test_split = raw_test

    full_split_counts = {
        "train": {
            "total": len(full_train_split),
            "negative_0": int(Counter(full_train_split["label"])[0]),
            "positive_1": int(Counter(full_train_split["label"])[1]),
        },
        "validation": {
            "total": len(full_val_split),
            "negative_0": int(Counter(full_val_split["label"])[0]),
            "positive_1": int(Counter(full_val_split["label"])[1]),
        },
        "test": {
            "total": len(full_test_split),
            "negative_0": int(Counter(full_test_split["label"])[0]),
            "positive_1": int(Counter(full_test_split["label"])[1]),
        },
    }

    if config.smoke_test:
        logger.info(
            "Smoke-test mode active: drawing stratified subsets (%d train / %d val / %d test).",
            config.smoke_train_samples,
            config.smoke_val_samples,
            config.smoke_test_samples,
        )
        active_train = _stratified_subsample(
            full_train_split, config.smoke_train_samples, config.seed
        )
        active_val = _stratified_subsample(
            full_val_split, config.smoke_val_samples, config.seed
        )
        active_test = _stratified_subsample(
            full_test_split, config.smoke_test_samples, config.seed
        )
    else:
        active_train = full_train_split
        active_val = full_val_split
        active_test = full_test_split

    logger.info("Stripping residual HTML tags while preserving punctuation and casing...")
    clean_fn = lambda batch: {"text": [strip_html_tags(t) for t in batch["text"]]}
    active_train = active_train.map(clean_fn, batched=True, desc="Cleaning train HTML")
    active_val = active_val.map(clean_fn, batched=True, desc="Cleaning val HTML")
    active_test = active_test.map(clean_fn, batched=True, desc="Cleaning test HTML")

    # Compute exact class balance and WordPiece truncation percentage at max_length=512.
    logger.info(
        "Computing class balance and WordPiece truncation statistics (max_length=%d)...",
        config.max_length,
    )
    tokenizer = AutoTokenizer.from_pretrained(config.bert_model_name)
    # Prevent spurious length warnings while measuring untruncated sequence lengths.
    tokenizer.model_max_length = 1_000_000

    split_stats = {
        "train": _compute_split_stats(active_train, tokenizer, config.max_length),
        "validation": _compute_split_stats(active_val, tokenizer, config.max_length),
        "test": _compute_split_stats(active_test, tokenizer, config.max_length),
    }

    total_active = sum(s["num_examples"] for s in split_stats.values())
    total_truncated = sum(
        s["truncated_at_max_length"]["truncated_count"] for s in split_stats.values()
    )
    overall_truncated_pct = (
        round((total_truncated / total_active) * 100.0, 4) if total_active > 0 else 0.0
    )

    dataset_stats: dict[str, Any] = {
        "dataset_name": config.dataset_name,
        "execution_mode": "smoke_test" if config.smoke_test else "full",
        "seed": config.seed,
        "val_split_ratio": config.val_split,
        "max_length": config.max_length,
        "tokenizer_for_length_check": config.bert_model_name,
        "full_stratified_split_counts": full_split_counts,
        "active_splits": split_stats,
        "overall_active_truncation_percentage": overall_truncated_pct,
    }

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats_path = out_dir / "dataset_stats.json"
    with stats_path.open("w", encoding="utf-8") as fp:
        json.dump(dataset_stats, fp, indent=2)
    logger.info("Saved dataset sanity checks to %s", stats_path)

    return PreparedSplits(
        train=active_train,
        validation=active_val,
        test=active_test,
        stats=dataset_stats,
    )


# Backward-compatible alias used by run_experiments.py (Experiments 1–3).
load_and_prepare_data = load_and_split_imdb
