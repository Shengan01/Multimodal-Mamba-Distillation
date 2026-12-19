"""
Distillation losses, computed per target token.

Every function here works on already-aligned rows of shape (N, ...), where N is
the number of target tokens in the batch. Selecting those rows (next-token
shift, teacher/student pairing, dropping padding) is done by
`select_target_positions` and `gather_teacher_rows`.

    L = alpha * T^2 * KL(teacher_T || student_T) + (1 - alpha) * CE

Both terms are means over the same N tokens, so alpha is a real mixing weight.

Reference:
    Hinton et al., "Distilling the Knowledge in a Neural Network", 2015.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.encoding import IGNORE_INDEX


def select_target_positions(
    student_logits: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Pick the student rows that predict a target token.

    Args:
        student_logits: (B, num_visual + text_len, V); text is at the end.
        labels:         (B, text_len) unshifted, IGNORE_INDEX outside the response.

    Returns:
        logits:  (N, V) the rows at the position *before* each target.
        targets: (N,)   the token each row should predict.
        mask:    (B, text_len - 1) which text positions were picked.
    """
    text_len = labels.size(1)
    text_logits = student_logits[:, -text_len:, :]
    targets = labels[:, 1:]  # position i predicts token i + 1
    mask = targets != IGNORE_INDEX
    return text_logits[:, :-1, :][mask], targets[mask], mask


def gather_teacher_rows(
    teacher_logits: torch.Tensor,
    text_start: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """
    Teacher rows for the same tokens as the student rows chosen by `mask`.

    Args:
        teacher_logits: (B, teacher_len, V)
        text_start:     (B,) teacher position of student text position 0.
        mask:           (B, text_len - 1) from select_target_positions.

    Returns:
        (N, V), in the same order as the student rows.
    """
    batch_idx, text_idx = mask.nonzero(as_tuple=True)
    return teacher_logits[batch_idx, text_start[batch_idx] + text_idx]


class SoftDistillationLoss(nn.Module):
    """
    T^2 * KL(teacher || student), averaged over tokens, from full teacher logits.

    Args:
        temperature: Softmax temperature. The T^2 factor keeps gradient size
                     comparable to the hard loss.
    """

    def __init__(self, temperature: float = 4.0):
        super().__init__()
        self.temperature = temperature

    def forward(self, student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
        """Both inputs: (N, V) over the same vocabulary."""
        if student_logits.size(-1) != teacher_logits.size(-1):
            raise ValueError(
                f"Vocabulary mismatch: student {student_logits.size(-1)} vs teacher "
                f"{teacher_logits.size(-1)}. Token IDs must mean the same thing in both."
            )
        T = self.temperature
        student_log_probs = F.log_softmax(student_logits.float() / T, dim=-1)
        teacher_log_probs = F.log_softmax(teacher_logits.float() / T, dim=-1)
        total = F.kl_div(student_log_probs, teacher_log_probs, reduction="sum", log_target=True)
        return total / max(student_logits.size(0), 1) * T**2


class SparseSoftDistillationLoss(nn.Module):
    """
    Same, from cached top-K teacher logits.

    The teacher distribution is renormalised over its K tokens, which drops the
    tail. This is a poor approximation at high temperature: on 71 LLaVA target
    tokens the top 64 held 99.6% of the probability at T=1 but only 5.5% at T=4.
    """

    def __init__(self, temperature: float = 4.0):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        student_logits: torch.Tensor,
        topk_values: torch.Tensor,
        topk_indices: torch.Tensor,
    ) -> torch.Tensor:
        """student_logits: (N, V); topk_values and topk_indices: (N, K)."""
        T = self.temperature
        student_log_probs = F.log_softmax(student_logits.float() / T, dim=-1)
        student_at_topk = student_log_probs.gather(-1, topk_indices.long())
        teacher_log_probs = F.log_softmax(topk_values.float() / T, dim=-1)
        total = (teacher_log_probs.exp() * (teacher_log_probs - student_at_topk)).sum()
        return total / max(student_logits.size(0), 1) * T**2


class CombinedDistillationLoss(nn.Module):
    """
    alpha * soft + (1 - alpha) * hard, both per target token.

    Args:
        temperature: Temperature for the soft loss.
        alpha:       Weight of the soft loss (1.0 = pure distillation).
    """

    def __init__(self, temperature: float = 4.0, alpha: float = 0.7):
        super().__init__()
        self.alpha = alpha
        self.dense = SoftDistillationLoss(temperature)
        self.sparse = SparseSoftDistillationLoss(temperature)

    def forward(
        self,
        student_logits: torch.Tensor,
        targets: torch.Tensor,
        teacher_logits: torch.Tensor | None = None,
        teacher_topk: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Args:
            student_logits: (N, V)
            targets:        (N,)
            teacher_logits: (N, V), or
            teacher_topk:   (values, indices), each (N, K).
        """
        if (teacher_logits is None) == (teacher_topk is None):
            raise ValueError("Pass exactly one of teacher_logits or teacher_topk")

        if teacher_logits is not None:
            l_soft = self.dense(student_logits, teacher_logits)
        else:
            l_soft = self.sparse(student_logits, *teacher_topk)

        l_hard = F.cross_entropy(student_logits.float(), targets, reduction="sum")
        l_hard = l_hard / max(targets.numel(), 1)

        total = self.alpha * l_soft + (1 - self.alpha) * l_hard
        loss_dict = {
            "loss_total": total.detach(),
            "loss_soft": l_soft.detach(),
            "loss_hard": l_hard.detach(),
        }
        return total, loss_dict
