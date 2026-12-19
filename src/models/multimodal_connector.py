"""
Multimodal Projector — the bridge between Vision and Language.

This is the critical component you asked about. In any Multimodal LLM,
the vision encoder and the language model operate in different embedding
spaces (different dimensionalities, different learned representations).
The projector bridges this gap by learning a mapping:

    vision_features (B, num_patches, vision_dim)
        -> projected_features (B, num_patches, lm_dim)

These projected visual tokens are then concatenated with the text token
embeddings before being fed into the language model, so the LM can
"see" the image.

Architecture choices (from the literature):
    1. Linear:    Single nn.Linear (LLaVA v1 uses this)
    2. MLP:       Two-layer MLP with GELU (LLaVA v1.5 uses this)
    3. C-Abstractor: Convolutional resampler (reduces token count)

We default to the two-layer MLP, matching LLaVA v1.5's design, since
it is simple yet effective and well-validated.

Reference:
    Liu et al., "Improved Baselines with Visual Instruction Tuning"
    (LLaVA v1.5), arXiv:2310.03744, 2023.
"""

import torch
import torch.nn as nn


class MultimodalProjector(nn.Module):
    """
    Two-layer MLP that projects vision encoder outputs into the
    language model's embedding space.

    Architecture:
        Linear(vision_dim -> lm_dim) -> GELU -> Linear(lm_dim -> lm_dim)

    Args:
        vision_dim: Output dimension of the vision encoder (e.g., 192 for Vim-Tiny).
        lm_dim:     Input dimension of the language model (e.g., 768 for Mamba-130M).
    """

    def __init__(self, vision_dim: int, lm_dim: int):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(vision_dim, lm_dim),
            nn.GELU(),
            nn.Linear(lm_dim, lm_dim),
        )

    def forward(self, vision_features: torch.Tensor) -> torch.Tensor:
        """
        Project vision features into the language model's embedding space.

        Args:
            vision_features: (B, num_patches, vision_dim)

        Returns:
            (B, num_patches, lm_dim) — ready to concatenate with text embeddings.
        """
        return self.projector(vision_features)
