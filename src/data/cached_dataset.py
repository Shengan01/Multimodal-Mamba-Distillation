"""
Cached Distillation Dataset — loads precomputed teacher logits from disk.

After running `cache_teacher_outputs.py`, this dataset reads the cached
top-K teacher logits instead of running the teacher model during training.
This eliminates the biggest bottleneck (~90% of step time) from the
training loop.

Each cached file contains:
    - teacher_topk_values:  (seq_len, top_k)  float16
    - teacher_topk_indices: (seq_len, top_k)  int32
    - teacher_vocab_size:   int
    - student_pixel_values: (3, 224, 224)     float32
    - student_input_ids:    (seq_len,)        long
    - labels:               (seq_len,)        long

The sparse top-K logits are reconstructed into a dense tensor on-the-fly
during the loss computation (filled with -inf for non-top-K positions).
"""

import os
from pathlib import Path

import torch
from torch.utils.data import Dataset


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

        return {
            # Teacher outputs (sparse top-K)
            "teacher_topk_values": cache_data["teacher_topk_values"],    # (seq_len, top_k) fp16
            "teacher_topk_indices": cache_data["teacher_topk_indices"],  # (seq_len, top_k) int32
            "teacher_vocab_size": cache_data["teacher_vocab_size"],      # int
            # Student inputs
            "student_pixel_values": cache_data["student_pixel_values"],  # (3, 224, 224)
            "student_input_ids": cache_data["student_input_ids"],        # (seq_len,)
            "labels": cache_data["labels"],                              # (seq_len,)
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

        return {
            "teacher_topk_values": torch.stack([s["teacher_topk_values"] for s in batch]),
            "teacher_topk_indices": torch.stack([s["teacher_topk_indices"] for s in batch]),
            "teacher_vocab_size": teacher_vocab_size,
            "student_pixel_values": torch.stack([s["student_pixel_values"] for s in batch]),
            "student_input_ids": torch.stack([s["student_input_ids"] for s in batch]),
            "labels": torch.stack([s["labels"] for s in batch]),
        }
