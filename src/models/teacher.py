"""
Teacher Model Wrapper: LLaVA-1.5 7B (Transformer-based MLLM)

Loads LLaVA-1.5 in 4-bit quantization to fit within 16GB VRAM.
The teacher is always frozen during distillation — we only extract
its logits and hidden states as supervision signals for the student.

Reference:
    Liu et al., "Visual Instruction Tuning", NeurIPS 2023.
    HuggingFace model: llava-hf/llava-1.5-7b-hf
"""

import torch
import torch.nn as nn
from transformers import (
    LlavaForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig,
)


class TeacherLLaVA(nn.Module):
    """
    Frozen LLaVA-1.5 7B teacher model loaded in 4-bit quantization.

    During distillation, this model produces:
        - logits:        (B, seq_len, vocab_size) — output token probabilities
        - hidden_states: tuple of (B, seq_len, hidden_dim) per layer

    These are used as soft targets for the Mamba student.
    """

    MODEL_ID = "llava-hf/llava-1.5-7b-hf"

    def __init__(
        self,
        model_id: str = MODEL_ID,
        load_in_4bit: bool = True,
        device_map: str = "auto",
    ):
        super().__init__()
        self.model_id = model_id

        quantization_config = None
        if load_in_4bit:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )

        self.model = LlavaForConditionalGeneration.from_pretrained(
            model_id,
            quantization_config=quantization_config,
            device_map=device_map,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
        )
        self.processor = AutoProcessor.from_pretrained(model_id)

        # Freeze all teacher parameters — no gradients ever flow through here
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

    @property
    def hidden_size(self) -> int:
        """Hidden dimension of the teacher's language model."""
        return self.model.config.text_config.hidden_size

    @property
    def vocab_size(self) -> int:
        """Vocabulary size of the teacher's tokenizer."""
        return self.model.config.text_config.vocab_size

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """
        Run a frozen forward pass and return logits + all hidden states.

        Args:
            input_ids:      (B, seq_len) tokenized text with <image> placeholder.
            attention_mask: (B, seq_len) attention mask.
            pixel_values:   (B, C, H, W) preprocessed images.

        Returns:
            logits:        (B, seq_len, vocab_size)
            hidden_states: tuple of tensors, one per transformer layer.
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            output_hidden_states=True,
        )
        return outputs.logits, outputs.hidden_states

    def preprocess(self, images, text_prompts: list[str]) -> dict:
        """
        Use the LLaVA processor to prepare inputs for forward().

        Args:
            images:       list of PIL.Image or a single image.
            text_prompts: list of text strings (one per image).

        Returns:
            dict with keys: input_ids, attention_mask, pixel_values.
        """
        inputs = self.processor(
            text=text_prompts,
            images=images,
            return_tensors="pt",
            padding=True,
        )
        return inputs
