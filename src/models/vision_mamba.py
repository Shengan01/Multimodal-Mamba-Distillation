"""
Vision Mamba (Vim) Encoder — Bidirectional SSM for visual representation.

Uses the standard `mamba_ssm.Mamba` block from PyPI and implements
bidirectional scanning at the model level by running pairs of layers
in forward and backward directions and summing the results.

This is a simplification of the Vim paper, which scans in both directions
inside each block and gates the two results.

Reference:
    Zhu et al., "Vision Mamba: Efficient Visual Representation Learning
    with Bidirectional State Space Model", ICML 2024, arXiv:2401.09417.

Dependencies:
    - mamba-ssm (PyPI): provides the core Mamba block
    - timm: provides DropPath, to_2tuple, weight init utilities
"""

import math
from functools import partial
from typing import Optional

import torch
import torch.nn as nn
from timm.models.layers import DropPath, to_2tuple, trunc_normal_, lecun_normal_
from mamba_ssm import Mamba  # Standard Mamba block from PyPI

try:
    from mamba_ssm.ops.triton.layer_norm import RMSNorm, layer_norm_fn, rms_norm_fn
except ImportError:
    RMSNorm, layer_norm_fn, rms_norm_fn = None, None, None


# ─── Building blocks ────────────────────────────────────────────────


class PatchEmbed(nn.Module):
    """Convert 2D image into a sequence of flattened patch embeddings."""

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        stride: int = 16,
        in_chans: int = 3,
        embed_dim: int = 192,
        norm_layer=None,
        flatten: bool = True,
    ):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = (
            (img_size[0] - patch_size[0]) // stride + 1,
            (img_size[1] - patch_size[1]) // stride + 1,
        )
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.flatten = flatten
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=stride)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        if self.flatten:
            x = x.flatten(2).transpose(1, 2)  # (B, C, H, W) -> (B, N, C)
        x = self.norm(x)
        return x


class VimBlock(nn.Module):
    """
    Single Vim block: LayerNorm/RMSNorm -> Mamba SSM -> residual add.

    Uses a pre-norm structure with fused add+norm when RMSNorm is available.
    The Mamba mixer is the standard `mamba_ssm.Mamba` block from PyPI.
    """

    def __init__(
        self,
        dim: int,
        mixer_cls,
        norm_cls=nn.LayerNorm,
        fused_add_norm: bool = False,
        residual_in_fp32: bool = False,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.residual_in_fp32 = residual_in_fp32
        self.fused_add_norm = fused_add_norm
        self.mixer = mixer_cls(dim)
        self.norm = norm_cls(dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        if self.fused_add_norm:
            assert RMSNorm is not None, "RMSNorm import failed; cannot use fused_add_norm"
            assert isinstance(self.norm, (nn.LayerNorm, RMSNorm))

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.fused_add_norm:
            if residual is None:
                residual = hidden_states
            else:
                residual = residual + self.drop_path(hidden_states)
            hidden_states = self.norm(residual.to(dtype=self.norm.weight.dtype))
            if self.residual_in_fp32:
                residual = residual.to(torch.float32)
        else:
            fused_fn = rms_norm_fn if isinstance(self.norm, RMSNorm) else layer_norm_fn
            if residual is None:
                hidden_states, residual = fused_fn(
                    hidden_states,
                    self.norm.weight,
                    self.norm.bias,
                    residual=residual,
                    prenorm=True,
                    residual_in_fp32=self.residual_in_fp32,
                    eps=self.norm.eps,
                )
            else:
                hidden_states, residual = fused_fn(
                    self.drop_path(hidden_states),
                    self.norm.weight,
                    self.norm.bias,
                    residual=residual,
                    prenorm=True,
                    residual_in_fp32=self.residual_in_fp32,
                    eps=self.norm.eps,
                )
        hidden_states = self.mixer(hidden_states)
        return hidden_states, residual


# ─── Factory + init helpers ─────────────────────────────────────────


def _create_vim_block(
    d_model: int,
    d_state: int = 16,
    d_conv: int = 4,
    expand: int = 2,
    ssm_cfg: Optional[dict] = None,
    norm_epsilon: float = 1e-5,
    drop_path: float = 0.0,
    rms_norm: bool = False,
    residual_in_fp32: bool = False,
    fused_add_norm: bool = False,
    layer_idx: Optional[int] = None,
    device=None,
    dtype=None,
) -> VimBlock:
    """Factory: create a VimBlock using the standard mamba_ssm.Mamba mixer."""
    if ssm_cfg is None:
        ssm_cfg = {}
    factory_kwargs = {"device": device, "dtype": dtype}

    # Only pass arguments that the standard Mamba block actually accepts
    mixer_cls = partial(
        Mamba,
        d_state=d_state,
        d_conv=d_conv,
        expand=expand,
        layer_idx=layer_idx,
        **ssm_cfg,
        **factory_kwargs,
    )
    norm_cls = partial(
        nn.LayerNorm if not rms_norm else RMSNorm,
        eps=norm_epsilon,
        **factory_kwargs,
    )
    block = VimBlock(
        d_model,
        mixer_cls,
        norm_cls=norm_cls,
        drop_path=drop_path,
        fused_add_norm=fused_add_norm,
        residual_in_fp32=residual_in_fp32,
    )
    block.layer_idx = layer_idx
    return block


def _init_vim_weights(module, n_layer, initializer_range=0.02, rescale_prenorm_residual=True):
    """Weight initialization following GPT-2 / S4 conventions."""
    if isinstance(module, nn.Linear):
        if module.bias is not None:
            if not getattr(module.bias, "_no_reinit", False):
                nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, std=initializer_range)

    if rescale_prenorm_residual:
        for name, p in module.named_parameters():
            if name in ["out_proj.weight", "fc2.weight"]:
                nn.init.kaiming_uniform_(p, a=math.sqrt(5))
                with torch.no_grad():
                    p /= math.sqrt(n_layer)


def _segm_init_weights(m):
    """Initialization for patch embedding and classification head."""
    if isinstance(m, nn.Linear):
        trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.Conv2d):
        lecun_normal_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm2d)):
        nn.init.zeros_(m.bias)
        nn.init.ones_(m.weight)


# ─── Main encoder ───────────────────────────────────────────────────


class VisionMambaEncoder(nn.Module):
    """
    Vision Mamba (Vim) — Bidirectional SSM encoder for images.

    Converts an image into a sequence of patch tokens, processes them
    through stacked Mamba blocks with bidirectional scanning, and returns
    the full sequence of hidden states for the multimodal projector.

    Bidirectional scanning is implemented at the model level:
    layers are processed in pairs — one forward, one on the flipped
    sequence — and their mixer outputs are summed onto one shared residual.
    (The Vim paper instead does both directions inside each block.)

    Architecture:
        Image -> PatchEmbed -> [CLS] + pos_embed -> Bi-Mamba blocks -> Norm -> features

    Args:
        img_size:       Input image resolution.
        patch_size:     Patch size for PatchEmbed.
        depth:          Number of Vim blocks.
        embed_dim:      Hidden dimension (Vim-Tiny=192, Small=384, Base=768).
        d_state:        SSM state expansion factor.
        drop_path_rate: Stochastic depth rate.
    """

    # Standard Vim configurations from the paper (Table 1, arXiv:2401.09417)
    CONFIGS = {
        "vim-tiny": {"embed_dim": 192, "depth": 24, "d_state": 16},
        "vim-small": {"embed_dim": 384, "depth": 24, "d_state": 16},
        "vim-base": {"embed_dim": 768, "depth": 24, "d_state": 16},
    }

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        depth: int = 24,
        embed_dim: int = 192,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        ssm_cfg: Optional[dict] = None,
        drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
        norm_epsilon: float = 1e-5,
        rms_norm: bool = True,
        fused_add_norm: bool = True,
        residual_in_fp32: bool = True,
        if_cls_token: bool = True,
        use_middle_cls_token: bool = True,
        if_abs_pos_embed: bool = True,
        device=None,
        dtype=None,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()

        self.embed_dim = embed_dim
        self.if_cls_token = if_cls_token
        self.use_middle_cls_token = use_middle_cls_token
        self.if_abs_pos_embed = if_abs_pos_embed
        self.fused_add_norm = fused_add_norm
        self.residual_in_fp32 = residual_in_fp32
        self.num_tokens = 1 if if_cls_token else 0

        # Patch embedding
        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
        )
        num_patches = self.patch_embed.num_patches

        # CLS token
        if if_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # Positional embedding
        if if_abs_pos_embed:
            self.pos_embed = nn.Parameter(
                torch.zeros(1, num_patches + self.num_tokens, embed_dim)
            )
            self.pos_drop = nn.Dropout(p=drop_rate)

        # Stochastic depth schedule
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        inter_dpr = [0.0] + dpr
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity()

        # Mamba blocks (standard mamba_ssm.Mamba from PyPI)
        self.layers = nn.ModuleList([
            _create_vim_block(
                d_model=embed_dim,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                ssm_cfg=ssm_cfg,
                norm_epsilon=norm_epsilon,
                rms_norm=rms_norm,
                residual_in_fp32=residual_in_fp32,
                fused_add_norm=fused_add_norm,
                layer_idx=i,
                drop_path=inter_dpr[i],
                **factory_kwargs,
            )
            for i in range(depth)
        ])

        # Final normalization
        self.norm_f = (nn.LayerNorm if not rms_norm else RMSNorm)(
            embed_dim, eps=norm_epsilon, **factory_kwargs
        )

        # Weight initialization
        self.patch_embed.apply(_segm_init_weights)
        if if_abs_pos_embed:
            trunc_normal_(self.pos_embed, std=0.02)
        if if_cls_token:
            trunc_normal_(self.cls_token, std=0.02)
        self.apply(partial(_init_vim_weights, n_layer=depth))

    @property
    def num_patches(self) -> int:
        return self.patch_embed.num_patches

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Extract visual features from an image.

        Args:
            pixel_values: (B, C, H, W) input images.

        Returns:
            (B, num_patches, embed_dim) — the full sequence of patch hidden states.
            The CLS token is stripped so that only spatial patch tokens remain;
            these are what the multimodal projector maps into the LM's space.
        """
        x = self.patch_embed(pixel_values)
        B, M, _ = x.shape

        # Insert CLS token in the middle of the sequence (Vim default)
        if self.if_cls_token:
            cls_token = self.cls_token.expand(B, -1, -1)
            if self.use_middle_cls_token:
                mid = M // 2
                x = torch.cat((x[:, :mid, :], cls_token, x[:, mid:, :]), dim=1)
            else:
                x = torch.cat((cls_token, x), dim=1)

        # Add positional embedding
        if self.if_abs_pos_embed:
            x = x + self.pos_embed
            x = self.pos_drop(x)

        # ── Bidirectional Mamba scanning ──────────────────────────
        # Process layers in pairs: one sees the forward sequence,
        # the other sees the flipped (backward) sequence.
        # Their mixer outputs are summed, which gives bidirectional
        # context without modifying the Mamba block.
        residual = None
        hidden_states = x
        for i in range(len(self.layers) // 2):
            hidden_states_f, residual_f = self.layers[i * 2](
                hidden_states, residual
            )
            hidden_states_b, residual_b = self.layers[i * 2 + 1](
                hidden_states.flip([1]),
                None if residual is None else residual.flip([1]),
            )
            hidden_states = hidden_states_f + hidden_states_b.flip([1])
            # Both branches carry the same incoming residual, so average
            # them (they differ only by drop path). Adding would double the
            # residual at every pair.
            residual = (residual_f + residual_b.flip([1])) / 2

        # Handle odd number of layers
        if len(self.layers) % 2 == 1:
            hidden_states, residual = self.layers[-1](hidden_states, residual)

        # Final normalization
        if not self.fused_add_norm:
            if residual is None:
                residual = hidden_states
            else:
                residual = residual + self.drop_path(hidden_states)
            hidden_states = self.norm_f(residual.to(dtype=self.norm_f.weight.dtype))
        else:
            fused_fn = rms_norm_fn if isinstance(self.norm_f, RMSNorm) else layer_norm_fn
            hidden_states = fused_fn(
                self.drop_path(hidden_states),
                self.norm_f.weight,
                self.norm_f.bias,
                eps=self.norm_f.eps,
                residual=residual,
                prenorm=False,
                residual_in_fp32=self.residual_in_fp32,
            )

        # Strip the CLS token — return only patch tokens for the projector
        if self.if_cls_token:
            if self.use_middle_cls_token:
                mid = M // 2
                hidden_states = torch.cat(
                    (hidden_states[:, :mid, :], hidden_states[:, mid + 1 :, :]),
                    dim=1,
                )
            else:
                hidden_states = hidden_states[:, 1:, :]

        return hidden_states
