"""
Soft-Distillation Loss Functions.

Implements the core knowledge distillation loss used to transfer
knowledge from the Transformer teacher to the Mamba student.

Soft-distillation uses temperature-scaled softmax outputs to
capture the "dark knowledge" — the relative probabilities the teacher
assigns to non-top-1 tokens reveal structural relationships between
concepts that hard labels completely miss.

Reference:
    Hinton et al., "Distilling the Knowledge in a Neural Network",
    NIPS Workshop, 2015.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftDistillationLoss(nn.Module):
    """
    KL-Divergence loss between temperature-scaled teacher and student logits.

    The loss is computed as:
        L_KD = T^2 * KL( softmax(student_logits / T) || softmax(teacher_logits / T) )

    The T^2 scaling compensates for the reduced gradient magnitudes that
    result from dividing logits by T before softmax.

    Args:
        temperature: Softmax temperature. Higher T -> softer distributions,
                     revealing more "dark knowledge". Typical values: 2-10.
                     Default 4.0 following Hinton et al.
        reduction:   How to aggregate the loss ('batchmean' or 'sum').
    """

    def __init__(self, temperature: float = 4.0, reduction: str = "batchmean"):
        super().__init__()
        self.temperature = temperature
        self.reduction = reduction

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute the soft-distillation loss.

        Args:
            student_logits: (B, seq_len, vocab_size) from the student model.
            teacher_logits: (B, seq_len, vocab_size) from the frozen teacher.

        Returns:
            Scalar loss tensor.
        """
        T = self.temperature

        # Temperature-scaled log-softmax for the student (log space for KL input)
        student_log_probs = F.log_softmax(student_logits / T, dim=-1)

        # Temperature-scaled softmax for the teacher (probability space for KL target)
        teacher_probs = F.softmax(teacher_logits / T, dim=-1)

        # KL divergence: KL(student || teacher) = sum(teacher * log(teacher / student))
        loss = F.kl_div(
            student_log_probs,
            teacher_probs,
            reduction=self.reduction,
        )

        # Scale by T^2 to compensate for the gradient magnitude reduction
        return loss * (T ** 2)


class CombinedDistillationLoss(nn.Module):
    """
    Combined loss for multimodal distillation:
        L_total = alpha * L_soft + (1 - alpha) * L_hard

    Where:
        L_soft = SoftDistillationLoss (KL divergence with temperature scaling)
        L_hard = CrossEntropyLoss on ground-truth tokens (standard LM objective)

    The hard loss ensures the student can still generate correct tokens,
    while the soft loss transfers the teacher's rich distributional knowledge.

    Args:
        temperature: Temperature for the soft loss.
        alpha:       Weight for soft loss. alpha=1.0 means pure soft-distillation.
                     Typical range: 0.5-0.9.
    """

    def __init__(self, temperature: float = 4.0, alpha: float = 0.7):
        super().__init__()
        self.alpha = alpha
        self.soft_loss = SoftDistillationLoss(temperature=temperature)
        self.hard_loss = nn.CrossEntropyLoss(ignore_index=-100)

    def forward(
        self,
        student_logits_full: torch.Tensor,
        student_logits_aligned: torch.Tensor,
        teacher_logits_aligned: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Compute combined distillation loss.

        Args:
            student_logits_full:    (B, seq_len, full_vocab_size)
            student_logits_aligned: (B, seq_len, min_vocab_size)
            teacher_logits_aligned: (B, seq_len, min_vocab_size)
            labels:                 (B, seq_len) ground-truth token IDs, -100 for padding.

        Returns:
            total_loss: Weighted combination of soft and hard losses.
            loss_dict:  Dictionary with individual loss components for logging.
        """
        # Soft loss: match teacher's probability distribution
        l_soft = self.soft_loss(student_logits_aligned, teacher_logits_aligned)

        # Hard loss: standard cross-entropy on ground truth using full vocabulary
        # Reshape for cross_entropy: (B*seq_len, vocab_size) vs (B*seq_len,)
        B, S, V = student_logits_full.shape
        l_hard = self.hard_loss(
            student_logits_full.reshape(B * S, V),
            labels.reshape(B * S),
        )

        total = self.alpha * l_soft + (1 - self.alpha) * l_hard

        loss_dict = {
            "loss_total": total.detach(),
            "loss_soft": l_soft.detach(),
            "loss_hard": l_hard.detach(),
        }
        return total, loss_dict


class SparseSoftDistillationLoss(nn.Module):
    """
    KL-Divergence loss using sparse top-K teacher logits (from cached outputs).

    Instead of storing full (seq_len, vocab_size) teacher logits on disk,
    we only store the top-K logit values and their indices. This class
    reconstructs a dense teacher probability distribution from the sparse
    representation, then computes KL divergence against the student.

    The reconstruction works by:
        1. Creating a dense teacher logit tensor filled with -inf
        2. Scattering the top-K values into the correct positions
        3. Applying temperature-scaled softmax

    This is mathematically equivalent to full-logit KL-div when K is
    large enough (K >= 32 captures >99.9% of the probability mass
    for typical LLM distributions).

    Args:
        temperature: Softmax temperature for distillation.
        reduction:   KL-div reduction method.
    """

    def __init__(self, temperature: float = 4.0, reduction: str = "batchmean"):
        super().__init__()
        self.temperature = temperature
        self.reduction = reduction

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_topk_values: torch.Tensor,
        teacher_topk_indices: torch.Tensor,
        teacher_vocab_size: int,
    ) -> torch.Tensor:
        """
        Compute soft-distillation loss from sparse teacher logits.

        Args:
            student_logits:        (B, seq_len, student_vocab_size)
            teacher_topk_values:   (B, seq_len, top_k) float16
            teacher_topk_indices:  (B, seq_len, top_k) int32
            teacher_vocab_size:    int — original teacher vocab size

        Returns:
            Scalar loss tensor.
        """
        T = self.temperature
        B, S, _ = student_logits.shape

        # Determine the common vocab size
        min_vocab = min(student_logits.size(-1), teacher_vocab_size)

        # Filter out teacher top-K entries that exceed the common vocab
        mask = teacher_topk_indices < min_vocab
        # We need to handle variable number of valid entries per position.
        # Instead, reconstruct dense teacher logits over min_vocab dims.
        teacher_dense = torch.full(
            (B, S, min_vocab),
            fill_value=float("-inf"),
            device=student_logits.device,
            dtype=student_logits.dtype,
        )

        # Clamp indices to valid range (masked entries will be overwritten with -inf anyway)
        valid_indices = teacher_topk_indices.long().clamp(0, min_vocab - 1).to(student_logits.device)
        valid_values = teacher_topk_values.to(dtype=student_logits.dtype, device=student_logits.device)

        # Scatter top-K values into the dense tensor
        teacher_dense.scatter_(2, valid_indices, valid_values)

        # Mask out entries that were out of vocab range
        out_of_range = teacher_topk_indices >= min_vocab
        if out_of_range.any():
            # Re-set those positions to -inf (they were clamped above)
            invalid_indices = valid_indices.clone()
            invalid_indices[~out_of_range] = 0
            fill_vals = torch.where(
                out_of_range.to(student_logits.device),
                torch.tensor(float("-inf"), device=student_logits.device, dtype=student_logits.dtype),
                torch.zeros(1, device=student_logits.device, dtype=student_logits.dtype),
            )
            teacher_dense.scatter_(2, invalid_indices.to(student_logits.device), fill_vals)

        # Temperature-scaled softmax
        student_log_probs = F.log_softmax(student_logits[:, :, :min_vocab] / T, dim=-1)
        teacher_probs = F.softmax(teacher_dense / T, dim=-1)

        loss = F.kl_div(student_log_probs, teacher_probs, reduction=self.reduction)
        return loss * (T ** 2)


class SparseCombinedDistillationLoss(nn.Module):
    """
    Combined loss for cached/offline distillation using sparse top-K teacher logits.

        L_total = alpha * L_soft_sparse + (1 - alpha) * L_hard

    Same as CombinedDistillationLoss, but the soft loss uses sparse
    teacher representations from the cache instead of full logits.

    Args:
        temperature: Temperature for the soft loss.
        alpha:       Weight for soft loss vs hard loss.
    """

    def __init__(self, temperature: float = 4.0, alpha: float = 0.7):
        super().__init__()
        self.alpha = alpha
        self.soft_loss = SparseSoftDistillationLoss(temperature=temperature)
        self.hard_loss = nn.CrossEntropyLoss(ignore_index=-100)

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_topk_values: torch.Tensor,
        teacher_topk_indices: torch.Tensor,
        teacher_vocab_size: int,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Compute combined distillation loss with sparse teacher logits.

        Args:
            student_logits:        (B, seq_len, student_vocab_size)
            teacher_topk_values:   (B, seq_len, top_k)
            teacher_topk_indices:  (B, seq_len, top_k)
            teacher_vocab_size:    int
            labels:                (B, seq_len) ground truth, -100 for padding

        Returns:
            total_loss, loss_dict
        """
        l_soft = self.soft_loss(
            student_logits, teacher_topk_values,
            teacher_topk_indices, teacher_vocab_size,
        )

        B, S, V = student_logits.shape
        l_hard = self.hard_loss(
            student_logits.reshape(B * S, V),
            labels.reshape(B * S),
        )

        total = self.alpha * l_soft + (1 - self.alpha) * l_hard

        loss_dict = {
            "loss_total": total.detach(),
            "loss_soft": l_soft.detach(),
            "loss_hard": l_hard.detach(),
        }
        return total, loss_dict
