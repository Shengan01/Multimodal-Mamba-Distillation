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

import torch
import pytorch_lightning as pl
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.models.student import StudentMultimodalMamba
from src.distillation.losses import (
    SoftDistillationLoss,
    CombinedDistillationLoss,
    SparseSoftDistillationLoss,
    SparseCombinedDistillationLoss,
)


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
        warmup_steps:      Linear warmup steps before cosine decay.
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
        )

        # Optional: torch.compile for ~20-30% speedup
        if compile_student:
            print("Compiling student model with torch.compile()...")
            self.student = torch.compile(self.student)

        # Loss function — choose sparse variant for cached mode
        if cached_mode:
            if alpha < 1.0:
                self.criterion = SparseCombinedDistillationLoss(
                    temperature=temperature,
                    alpha=alpha,
                )
                self._use_combined_loss = True
            else:
                self.criterion = SparseSoftDistillationLoss(temperature=temperature)
                self._use_combined_loss = False
        else:
            if alpha < 1.0:
                self.criterion = CombinedDistillationLoss(
                    temperature=temperature,
                    alpha=alpha,
                )
                self._use_combined_loss = True
            else:
                self.criterion = SoftDistillationLoss(temperature=temperature)
                self._use_combined_loss = False

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.LongTensor,
    ) -> torch.Tensor:
        """Forward pass through the student only (for inference)."""
        return self.student(pixel_values, input_ids)

    def _compute_loss_online(self, batch: dict) -> tuple[torch.Tensor, dict]:
        """
        Online distillation: run teacher + student on each step.

        Args:
            batch: dict with keys: pixel_values, input_ids, attention_mask,
                   student_pixel_values, student_input_ids, labels.
        """
        # Teacher forward (frozen, no grad)
        with torch.no_grad():
            teacher_logits, _ = self.teacher(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                pixel_values=batch["pixel_values"],
            )

        # Student forward
        student_logits = self.student(
            pixel_values=batch["student_pixel_values"],
            input_ids=batch["student_input_ids"],
        )

        # Align sequence lengths
        min_seq = min(student_logits.size(1), teacher_logits.size(1))
        student_logits_full = student_logits[:, -min_seq:, :]
        teacher_logits_aligned = teacher_logits[:, -min_seq:, :]

        # Align vocabulary sizes
        min_vocab = min(student_logits_full.size(-1), teacher_logits_aligned.size(-1))
        student_logits_aligned = student_logits_full[:, :, :min_vocab]
        teacher_logits_aligned = teacher_logits_aligned[:, :, :min_vocab]

        # Compute loss
        if self._use_combined_loss:
            labels = batch.get("labels", None)
            if labels is not None:
                labels_aligned = labels[:, -min_seq:]
            else:
                labels_aligned = torch.full(
                    (student_logits_full.size(0), min_seq),
                    fill_value=-100,
                    device=student_logits_full.device,
                    dtype=torch.long,
                )
            loss, loss_dict = self.criterion(
                student_logits_full=student_logits_full,
                student_logits_aligned=student_logits_aligned,
                teacher_logits_aligned=teacher_logits_aligned,
                labels=labels_aligned,
            )
        else:
            loss = self.criterion(student_logits_aligned, teacher_logits_aligned)
            loss_dict = {"loss_soft": loss.detach()}

        loss_dict["loss"] = loss.detach()
        return loss, loss_dict

    def _compute_loss_cached(self, batch: dict) -> tuple[torch.Tensor, dict]:
        """
        Offline/cached distillation: student forward + cached teacher logits.

        Args:
            batch: dict with keys: teacher_topk_values, teacher_topk_indices,
                   teacher_vocab_size, student_pixel_values, student_input_ids, labels.
        """
        # Student forward
        student_logits = self.student(
            pixel_values=batch["student_pixel_values"],
            input_ids=batch["student_input_ids"],
        )

        # Get cached teacher data
        teacher_topk_values = batch["teacher_topk_values"]   # (B, teacher_seq, top_k)
        teacher_topk_indices = batch["teacher_topk_indices"]  # (B, teacher_seq, top_k)
        teacher_vocab_size = batch["teacher_vocab_size"]      # int

        # Align sequence lengths (student may have vision tokens prepended)
        teacher_seq = teacher_topk_values.size(1)
        student_seq = student_logits.size(1)
        min_seq = min(teacher_seq, student_seq)

        student_logits_aligned = student_logits[:, -min_seq:, :]
        teacher_topk_values = teacher_topk_values[:, -min_seq:, :]
        teacher_topk_indices = teacher_topk_indices[:, -min_seq:, :]

        labels = batch.get("labels", None)
        if labels is not None:
            labels_aligned = labels[:, -min_seq:]
        else:
            labels_aligned = torch.full(
                (student_logits_aligned.size(0), min_seq),
                fill_value=-100,
                device=student_logits_aligned.device,
                dtype=torch.long,
            )

        # Compute loss
        if self._use_combined_loss:
            loss, loss_dict = self.criterion(
                student_logits=student_logits_aligned,
                teacher_topk_values=teacher_topk_values,
                teacher_topk_indices=teacher_topk_indices,
                teacher_vocab_size=teacher_vocab_size,
                labels=labels_aligned,
            )
        else:
            loss = self.criterion(
                student_logits_aligned,
                teacher_topk_values,
                teacher_topk_indices,
                teacher_vocab_size,
            )
            loss_dict = {"loss_soft": loss.detach()}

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

        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=self.hparams.max_steps - self.hparams.warmup_steps,
            eta_min=self.hparams.lr * 0.01,
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }
