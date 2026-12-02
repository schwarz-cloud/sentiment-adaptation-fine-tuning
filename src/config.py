"""Configuration, reproducibility seeding, and hardware/software metadata logging."""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")

import json
import platform
import random
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import accelerate
import datasets
import numpy as np
import sklearn
import torch
import transformers
from transformers import set_seed as hf_set_seed

try:
    import peft
except ImportError:  # pragma: no cover
    peft = None  # type: ignore[assignment]


@dataclass
class ExperimentConfig:
    """Central configuration holding hyperparameters and execution settings.

    Attributes:
        seed: Global random seed enforced across all libraries.
        max_length: Maximum WordPiece sequence length for truncation/padding.
        val_split: Fraction of original IMDb training split held out for validation.
        batch_size: Per-device mini-batch size for training and evaluation.
        learning_rate: Peak learning rate for AdamW during supervised fine-tuning.
        weight_decay: Decoupled weight decay coefficient for AdamW.
        warmup_ratio: Fraction of total training steps used for linear LR warmup.
        epochs: Number of fine-tuning epochs (overridden to 1 in smoke-test mode).
        output_dir: Root directory where checkpoints, plots, and tables are saved.
        smoke_test: Whether to run rapid validation on small stratified subsets.
        fp16: Mixed-precision training flag (auto-enabled on CUDA in full mode).
        smoke_train_samples: Number of training samples used when ``smoke_test=True``.
        smoke_val_samples: Number of validation samples used when ``smoke_test=True``.
        smoke_test_samples: Number of test samples used when ``smoke_test=True``.
        dataset_name: Hugging Face Hub dataset identifier.
        distilbert_model_name: Hugging Face model checkpoint for DistilBERT.
        bert_model_name: Hugging Face model checkpoint for BERT-base.
    """

    seed: int = 42
    max_length: int = 512
    val_split: float = 0.2
    batch_size: int = 16
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    epochs: int = 3
    output_dir: str = "outputs"
    smoke_test: bool = False
    fp16: bool = field(default=False)
    smoke_train_samples: int = 32
    smoke_val_samples: int = 16
    smoke_test_samples: int = 16
    dataset_name: str = "stanfordnlp/imdb"
    distilbert_model_name: str = "distilbert-base-uncased"
    bert_model_name: str = "bert-base-uncased"

    def __post_init__(self) -> None:
        """Adjust mode-dependent execution flags consistently after initialization."""
        if self.smoke_test:
            self.epochs = 1
            self.fp16 = False
        else:
            self.fp16 = bool(torch.cuda.is_available())

    @property
    def output_path(self) -> Path:
        """Resolved ``Path`` object for ``output_dir``."""
        return Path(self.output_dir)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration fields into a JSON-compatible dictionary."""
        return asdict(self)


def set_global_seed(seed: int = 42) -> None:
    """Enforce deterministic random seeds across Python, NumPy, PyTorch, CUDA, and Transformers.

    Args:
        seed: Integer random seed to apply globally.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if not torch.cuda.is_available() and os.cpu_count():
        torch.set_num_threads(os.cpu_count())
    hf_set_seed(seed)


def get_compute_device() -> torch.device:
    """Return ``cuda:0`` when CUDA is available, otherwise ``cpu``."""
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def log_environment_metadata(output_dir: str | Path) -> dict[str, Any]:
    """Record software versions and GPU hardware specifications to ``environment.json``.

    Args:
        output_dir: Target directory where ``environment.json`` will be written.

    Returns:
        Dictionary containing the captured environment metadata.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    cuda_available = bool(torch.cuda.is_available())
    if cuda_available:
        gpu_name = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        vram_bytes = int(props.total_memory)
        vram_mb = round(vram_bytes / (1024 ** 2), 2)
        vram_gb = round(vram_bytes / (1024 ** 3), 2)
    else:
        gpu_name = "CPU (CUDA unavailable)"
        vram_mb = 0.0
        vram_gb = 0.0

    metadata: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "pytorch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "datasets_version": datasets.__version__,
        "peft_version": getattr(peft, "__version__", None),
        "scikit_learn_version": sklearn.__version__,
        "accelerate_version": accelerate.__version__,
        "numpy_version": np.__version__,
        "cuda_available": cuda_available,
        "cuda_version": torch.version.cuda if cuda_available else None,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "hf_hub_disable_xet": os.environ.get("HF_HUB_DISABLE_XET", ""),
        "gpu_device_name": gpu_name,
        "gpu_vram_mb": vram_mb,
        "gpu_vram_gb": vram_gb,
    }

    env_file = out_path / "environment.json"
    with env_file.open("w", encoding="utf-8") as fp:
        json.dump(metadata, fp, indent=2)

    return metadata
