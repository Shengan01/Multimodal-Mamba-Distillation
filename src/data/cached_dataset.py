"""
Cached Distillation Dataset — loads precomputed teacher logits from disk.

After running `cache_teacher_outputs.py`, this dataset reads the cached
top-K teacher logits instead of running the teacher model during training.
This eliminates the biggest bottleneck (~90% of step time) from the
training loop.

Each cached file contains (text_len = tokens after the image block):
    - format_version:       int
    - teacher_topk_values:  (text_len, top_k)  float16
    - teacher_topk_indices: (text_len, top_k)  int32
    - teacher_vocab_size:   int
    - student_pixel_values: (3, 224, 224)      float32
    - student_input_ids:    (text_len,)        long
    - labels:               (text_len,)        long, -100 outside the response

Row i of the teacher arrays belongs to student text position i.
"""

from pathlib import Path

import torch
from torch.utils.data import Dataset

from src.data.encoding import IGNORE_INDEX, pad_right

# Bumped whenever the meaning of the cached tensors changes
CACHE_FORMAT_VERSION = 2


class CachedDistillationDataset(Dataset):
    """
    Dataset that loads precomputed teacher logits from disk.

    Args:
        cache_dir:  Path to directory containing cached .pt files
                    (output of cache_teacher_outputs.py).
        limit:      Limit dataset size (for debugging).
    """

    def __init__(self, cache_dir: str, limit: int = None):
        self.cache_dir = Path(cache_dir)
        if not self.cache_dir.exists():
            raise FileNotFoundError(
                f"Cache directory not found: {cache_dir}\n"
                f"Run `python cache_teacher_outputs.py` first."
            )

        # Discover all cached files, sorted by index
        self.cache_files = sorted(self.cache_dir.glob("sample_*.pt"))
        if len(self.cache_files) == 0:
            raise FileNotFoundError(
                f"No cached files found in {cache_dir}\n"
                f"Run `python cache_teacher_outputs.py` first."
            )

        if limit is not None:
            self.cache_files = self.cache_files[:limit]

        print(f"📦 Loaded {len(self.cache_files)} cached teacher outputs from {cache_dir}")

    def __len__(self) -> int:
        return len(self.cache_files)

    def __getitem__(self, idx: int) -> dict:
        cache_data = torch.load(self.cache_files[idx], weights_only=True)

        if cache_data.get("format_version") != CACHE_FORMAT_VERSION:
            raise ValueError(
                f"{self.cache_files[idx]} was written by an older, misaligned cache script. "
                "Delete the cache directory and run cache_teacher_outputs.py again."
            )

        return {
            # Teacher outputs (sparse top-K)
            "teacher_topk_values": cache_data["teacher_topk_values"],    # (text_len, top_k) fp16
            "teacher_topk_indices": cache_data["teacher_topk_indices"],  # (text_len, top_k) int32
            "teacher_vocab_size": cache_data["teacher_vocab_size"],      # int
            # Student inputs
            "student_pixel_values": cache_data["student_pixel_values"],  # (3, 224, 224)
            "student_input_ids": cache_data["student_input_ids"],        # (text_len,)
            "labels": cache_data["labels"],                              # (text_len,)
        }


class CachedDistillationCollator:
    """
    Custom collator for cached distillation batches.

    Handles stacking tensors and converting the scalar teacher_vocab_size
    into a consistent batch-level value.
    """

    def __call__(self, batch: list[dict]) -> dict:
        # teacher_vocab_size is the same for all samples
        teacher_vocab_size = batch[0]["teacher_vocab_size"]

        def padded(key, value):
            return pad_right([s[key] for s in batch], value)

        return {
            "teacher_topk_values": padded("teacher_topk_values", 0),
            "teacher_topk_indices": padded("teacher_topk_indices", 0),
            "teacher_vocab_size": teacher_vocab_size,
            "student_pixel_values": torch.stack([s["student_pixel_values"] for s in batch]),
            "student_input_ids": padded("student_input_ids", 0),
            "labels": padded("labels", IGNORE_INDEX),
        }
