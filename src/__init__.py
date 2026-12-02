"""Task-Specific Adaptation of Pretrained Language Models on English Sentiment Classification.

Environment variables for single-GPU determinism and Hugging Face Hub stability
are pinned at package import time prior to loading PyTorch or Transformers.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")

__all__ = ["__version__"]
__version__ = "1.0.0"
