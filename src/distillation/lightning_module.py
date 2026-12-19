"""
PyTorch Lightning Module for Cross-Architecture Multimodal Distillation.

Supports two modes:
    1. Online distillation (mode='real'/'synthetic'):
        - Loads both teacher and student
        - Runs teacher forward pass on every step
        - Slower but no disk space needed

    2. Offline/cached distillation (mode='cached'):
        - Loads ONLY the student (no teacher in VRAM!)
        - Reads precomputed teacher logits from disk
        - 5-10x faster on repeated experiments

References:
    Hinton et al., "Distilling the Knowledge in a Neural Network", 2015.
    Gu & Dao, "Mamba: Linear-Time Sequence Modeling", arXiv:2312.00752.
    Zhu et al., "Vision Mamba", arXiv:2401.09417.
"""

import math

import torch
import pytorch_lightning as pl
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from src.models.student import StudentMultimodalMamba
from src.distillation.losses import (
    CombinedDistillationLoss,
    gather_teacher_rows,
    select_target_positions,
)


def warmup_cosine(step: int, warmup_steps: int, max_steps: int, min_ratio: float = 0.01) -> float:
    """
    LR multiplier: linear warm-up to 1, then cosine decay to min_ratio.

    Warm-up is capped at half the run so that short runs still reach the peak.
    After max_steps the multiplier stays at min_ratio.
    """
    warmup_steps = min(warmup_steps, max_steps // 2)
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, max_steps - warmup_steps))
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))


class MambaDistillationModule(pl.LightningModule):
    """
    Lightning module for Transformer-to-Mamba multimodal distillation.

    In online mode, the teacher is frozen and loaded in 4-bit to save VRAM.
    In cached mode, the teacher is not loaded at all — logits come from disk.
    Only the student's parameters receive gradients in both modes.

    Args:
        teacher_model_id:  HuggingFace ID for the teacher MLLM.
        vim_config:        Vision Mamba variant ("vim-tiny", "vim-small", "vim-base").
        mamba_model_id:    HuggingFace ID for the student's Mamba backbone.
        temperature:       KL-divergence temperature for soft distillation.
        alpha:             Weight for soft loss vs hard loss (1.0 = pure soft).
        lr:                Learning rate for AdamW.
        weight_decay:      Weight decay for AdamW.
        warmup_steps:      Linear warmup steps before cosine decay (at most max_steps // 2).
        max_steps:         Total training steps (for cosine schedule).
        cached_mode:       If True, skip loading teacher; expect cached logits in batch.
        compile_student:   If True, apply torch.compile() to the student for speedup.
    """

    def __init__(
        self,
        teacher_model_id: str = "llava-hf/llava-1.5-7b-hf",
        vim_config: str = "vim-tiny",
        mamba_model_id: str = "state-spaces/mamba-130m",
        temperature: float = 4.0,
        alpha: float = 0.7,
        lr: float = 1e-4,
        weight_decay: float = 0.01,
        warmup_steps: int = 100,
        max_steps: int = 10000,
        cached_mode: bool = False,
        compile_student: bool = False,
    ):
        super().__init__()
        self.save_hyperparameters()
        self._cached_mode = cached_mode

        # Teacher — only loaded in online mode
        if not cached_mode:
            from src.models.teacher import TeacherLLaVA
            self.teacher = TeacherLLaVA(
                model_id=teacher_model_id,
                load_in_4bit=True,
            )
        else:
            self.teacher = None
            print("⚡ Cached mode: teacher NOT loaded (reading logits from disk)")

        # Student — trainable
        self.student = StudentMultimodalMamba(
            vim_config=vim_config,
            mamba_model_id=mamba_model_id,
            tokenizer_id=teacher_model_id,
        )

        # Optional: torch.compile for ~20-30% speedup
        if compile_student:
            print("Compiling student model with torch.compile()...")
            self.student = torch.compile(self.student)

        # One loss for both modes; it takes dense or top-K teacher logits
        self.criterion = CombinedDistillationLoss(temperature=temperature, alpha=alpha)

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.LongTensor,
    ) -> torch.Tensor:
        """Forward pass through the student only (for inference)."""
        return self.student(pixel_values, input_ids)

    def _student_targets(self, batch: dict):
        """Run the student and keep the rows that predict a response token."""
        student_logits = self.student(
            pixel_values=batch["student_pixel_values"],
            input_ids=batch["student_input_ids"],
        )
        return select_target_positions(student_logits, batch["labels"])

    def _compute_loss_online(self, batch: dict) -> tuple[torch.Tensor, dict]:
        """
        Online distillation: run teacher + student on each step.

        Args:
            batch: dict with keys: pixel_values, input_ids, attention_mask,
                   teacher_text_start, student_pixel_values, student_input_ids, labels.
        """
        # Teacher forward (frozen, no grad)
        with torch.no_grad():
            teacher_logits, _ = self.teacher(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                pixel_values=batch["pixel_values"],
            )

        logits, targets, mask = self._student_targets(batch)
        teacher_rows = gather_teacher_rows(teacher_logits, batch["teacher_text_start"], mask)

        loss, loss_dict = self.criterion(logits, targets, teacher_logits=teacher_rows)
        loss_dict["loss"] = loss.detach()
        return loss, loss_dict

    def _compute_loss_cached(self, batch: dict) -> tuple[torch.Tensor, dict]:
        """
        Offline/cached distillation: student forward + cached teacher logits.

        Args:
            batch: dict with keys: teacher_topk_values, teacher_topk_indices,
                   teacher_vocab_size, student_pixel_values, student_input_ids, labels.
        """
        logits, targets, mask = self._student_targets(batch)

        if logits.size(-1) != batch["teacher_vocab_size"]:
            raise ValueError(
                f"Vocabulary mismatch: student {logits.size(-1)} vs cached teacher "
                f"{batch['teacher_vocab_size']}"
            )

        # Cached rows line up with student text positions; drop the last, as the
        # next-token shift does
        teacher_topk = (
            batch["teacher_topk_values"][:, :-1][mask],
            batch["teacher_topk_indices"][:, :-1][mask],
        )

        loss, loss_dict = self.criterion(logits, targets, teacher_topk=teacher_topk)
        loss_dict["loss"] = loss.detach()
        return loss, loss_dict

    def _compute_loss(self, batch: dict) -> tuple[torch.Tensor, dict]:
        """Route to the correct loss computation based on mode."""
        if self._cached_mode:
            return self._compute_loss_cached(batch)
        else:
            return self._compute_loss_online(batch)

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        loss, loss_dict = self._compute_loss(batch)
        for key, value in loss_dict.items():
            self.log(f"train/{key}", value, prog_bar=(key == "loss"))
        return loss

    def validation_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        loss, loss_dict = self._compute_loss(batch)
        for key, value in loss_dict.items():
            self.log(f"val/{key}", value, prog_bar=(key == "loss"), sync_dist=True)
        return loss

    def configure_optimizers(self):
        """
        AdamW optimizer with cosine annealing + linear warmup.
        Only the student's parameters are optimized.
        """
        optimizer = AdamW(
            self.student.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
            betas=(0.9, 0.95),
        )

        scheduler = LambdaLR(
            optimizer,
            lambda step: warmup_cosine(step, self.hparams.warmup_steps, self.hparams.max_steps),
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }
