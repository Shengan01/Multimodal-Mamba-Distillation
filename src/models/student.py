"""
Student Multimodal Mamba — the full student MLLM architecture.

Combines three components:
    1. Vision Mamba (Vim) encoder  — extracts image features with O(N) complexity
    2. Multimodal Projector (MLP)  — bridges vision->language embedding spaces
    3. Mamba Language Model         — processes the combined multimodal sequence

The forward pass works as follows:
    Image -> Vim -> Projector -> [visual_tokens, text_tokens] -> Mamba LM -> logits

References:
    Vim:    Zhu et al., arXiv:2401.09417, 2024.
    Mamba:  Gu & Dao, arXiv:2312.00752, 2023.
    Mamba-2: Dao & Gu, "Transformers are SSMs", ICML 2024.
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel

from src.models.vision_mamba import VisionMambaEncoder
from src.models.multimodal_connector import MultimodalProjector
from src.models.vocab_transplant import transplant_embeddings

# Tokenizer the pretrained state-spaces Mamba checkpoints were trained with
PRETRAINED_TOKENIZER_ID = "EleutherAI/gpt-neox-20b"


class StudentMultimodalMamba(nn.Module):
    """
    Complete student MLLM using Vim (vision) + Mamba (language).

    Args:
        vim_config:     str key from VisionMambaEncoder.CONFIGS (e.g., "vim-tiny").
        mamba_model_id: HuggingFace model ID for the pretrained Mamba LM backbone.
                        Options: "state-spaces/mamba-130m",
                                 "state-spaces/mamba-370m",
                                 "state-spaces/mamba-790m",
                                 "state-spaces/mamba-1.4b",
                                 "state-spaces/mamba2-130m", etc.
        img_size:       Input image resolution for the vision encoder.
        tokenizer_id:   Tokenizer shared with the teacher. The pretrained
                        embeddings are moved onto its vocabulary.
        vocab_size:     Size of the teacher's logits.
    """

    def __init__(
        self,
        vim_config: str = "vim-tiny",
        mamba_model_id: str = "state-spaces/mamba-130m",
        img_size: int = 224,
        tokenizer_id: str = "llava-hf/llava-1.5-7b-hf",
        vocab_size: int = 32064,
    ):
        super().__init__()

        # 1. Vision Encoder — Vision Mamba (Vim)
        vim_cfg = VisionMambaEncoder.CONFIGS[vim_config]
        self.vision_encoder = VisionMambaEncoder(
            img_size=img_size,
            embed_dim=vim_cfg["embed_dim"],
            depth=vim_cfg["depth"],
            d_state=vim_cfg["d_state"],
        )

        # 2. Language Model — Pretrained Mamba from state-spaces
        self.language_model = MambaLMHeadModel.from_pretrained(
            mamba_model_id,
            dtype=torch.float32,
            device="cpu",  # We move to GPU later via Lightning
        )
        lm_dim = self.language_model.config.d_model

        # 3. Multimodal Projector — bridges vision_dim -> lm_dim
        vision_dim = vim_cfg["embed_dim"]
        self.projector = MultimodalProjector(
            vision_dim=vision_dim,
            lm_dim=lm_dim,
        )

        # 4. Switch to the teacher's vocabulary so token IDs mean the same thing
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
        self._use_vocabulary(vocab_size, lm_dim)

        # Store dimensions for external access
        self._lm_dim = lm_dim

    def _use_vocabulary(self, vocab_size: int, lm_dim: int) -> None:
        """Replace the embedding table and LM head (kept tied, as pretrained)."""
        weight = transplant_embeddings(
            source_weight=self.language_model.backbone.embedding.weight.detach(),
            source_tokenizer=AutoTokenizer.from_pretrained(PRETRAINED_TOKENIZER_ID),
            target_tokenizer=self.tokenizer,
            target_vocab_size=vocab_size,
        )
        embedding = nn.Embedding(vocab_size, lm_dim)
        lm_head = nn.Linear(lm_dim, vocab_size, bias=False)
        embedding.weight = nn.Parameter(weight)
        lm_head.weight = embedding.weight
        self.language_model.backbone.embedding = embedding
        self.language_model.lm_head = lm_head
        self.language_model.config.vocab_size = vocab_size

    @property
    def hidden_size(self) -> int:
        """Hidden dimension of the language model backbone."""
        return self._lm_dim

    @property
    def vocab_size(self) -> int:
        """Vocabulary size of the language model."""
        return self.language_model.config.vocab_size

    def get_text_embeddings(self, input_ids: torch.LongTensor) -> torch.Tensor:
        """
        Look up token embeddings from the Mamba LM's embedding table.

        Args:
            input_ids: (B, text_seq_len)

        Returns:
            (B, text_seq_len, lm_dim)
        """
        return self.language_model.backbone.embedding(input_ids)

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.LongTensor,
    ) -> torch.Tensor:
        """
        Full multimodal forward pass.

        Args:
            pixel_values: (B, C, H, W) preprocessed images.
            input_ids:    (B, text_seq_len) tokenized text.

        Returns:
            logits: (B, total_seq_len, vocab_size)
                    where total_seq_len = num_image_patches + text_seq_len.
        """
        # Step 1: Extract visual features via Vim
        # (B, num_patches, vision_dim)
        vision_features = self.vision_encoder(pixel_values)

        # Step 2: Project visual features into the LM's embedding space
        # (B, num_patches, lm_dim)
        visual_tokens = self.projector(vision_features)

        # Step 3: Get text embeddings from the Mamba LM's embedding table
        # (B, text_seq_len, lm_dim)
        text_embeddings = self.get_text_embeddings(input_ids)

        # Step 4: Concatenate visual tokens + text embeddings
        # This is the multimodal sequence: [IMAGE_TOKENS | TEXT_TOKENS]
        # (B, num_patches + text_seq_len, lm_dim)
        multimodal_embeds = torch.cat([visual_tokens, text_embeddings], dim=1)

        # Step 5: Pass through Mamba backbone (bypassing its own embedding layer)
        # MambaLMHeadModel.backbone expects hidden_states when we use .backbone directly
        hidden_states = multimodal_embeds
        residual = None
        for layer in self.language_model.backbone.layers:
            hidden_states, residual = layer(hidden_states, residual)

        # Step 6: Apply final norm and LM head to get logits
        # We manually add the residual and apply norm_f to avoid raw Triton segfaults
        residual = (hidden_states + residual) if residual is not None else hidden_states
        hidden_states = self.language_model.backbone.norm_f(
            residual.to(dtype=self.language_model.backbone.norm_f.weight.dtype)
        )
            
        logits = self.language_model.lm_head(hidden_states)

        return logits
