"""
Multimodal Dataset for Knowledge Distillation.

Handles the key challenge of distillation data loading: we need to prepare
inputs for TWO different models simultaneously in each batch:

    Teacher (LLaVA-1.5):
        - pixel_values:   (B, 3, 336, 336) via LLaVA's CLIP processor
        - input_ids:      tokenized with LLaVA's tokenizer (Vicuna/Llama format)
        - attention_mask:  matching attention mask

    Student (Vim + Mamba):
        - student_pixel_values: (B, 3, 224, 224) via standard ImageNet normalization
        - student_input_ids:    tokenized with GPT-NeoX tokenizer

Both models see the SAME image and text, but preprocessed differently
to match their respective architectures.

We support two data sources:
    1. LLaVA-Instruct-150K (JSON + COCO images) — for full training
    2. A synthetic/dummy mode for local prototyping on 16GB VRAM

Reference:
    Liu et al., "Visual Instruction Tuning", NeurIPS 2023.
    Dataset: liuhaotian/LLaVA-Instruct-150K on HuggingFace.
"""

import json
import os
from pathlib import Path
from typing import Optional

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from transformers import AutoProcessor, AutoTokenizer


# Standard ImageNet normalization for the student's Vim encoder
STUDENT_IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

# LLaVA prompt template — the <image> token tells the processor
# where to inject visual tokens
LLAVA_PROMPT_TEMPLATE = "USER: <image>\n{instruction}\nASSISTANT: {response}"


class MultimodalDistillationDataset(Dataset):
    """
    Dataset that produces dual-preprocessed samples for teacher and student.

    Each sample contains:
        - teacher_pixel_values:  Image for LLaVA (336x336, CLIP normalization)
        - teacher_input_ids:     Text tokenized for LLaVA
        - teacher_attention_mask: Attention mask for LLaVA
        - student_pixel_values:  Image for Vim (224x224, ImageNet normalization)
        - student_input_ids:     Text tokenized for Mamba (GPT-NeoX tokenizer)
        - labels:                Ground truth token IDs for hard loss (optional)

    Args:
        json_path:      Path to the LLaVA-Instruct-150K JSON file.
        images_dir:     Path to directory containing the images.
        teacher_model_id: HuggingFace model ID for the teacher's processor.
        student_tokenizer_id: HuggingFace tokenizer ID for the student.
        max_length:     Maximum token sequence length.
        limit:          Limit the dataset size (useful for debugging).
    """

    def __init__(
        self,
        json_path: str,
        images_dir: str,
        teacher_model_id: str = "llava-hf/llava-1.5-7b-hf",
        student_tokenizer_id: str = "EleutherAI/gpt-neox-20b",
        max_length: int = 512,
        limit: Optional[int] = None,
    ):
        self.images_dir = Path(images_dir)
        self.max_length = max_length

        # Load conversation data
        with open(json_path, "r") as f:
            self.data = json.load(f)

        if limit is not None:
            self.data = self.data[:limit]

        # Teacher preprocessing (LLaVA processor handles image + text jointly)
        self.teacher_processor = AutoProcessor.from_pretrained(teacher_model_id)
        self.teacher_processor.tokenizer.padding_side = "left"

        # Student preprocessing
        self.student_tokenizer = AutoTokenizer.from_pretrained(student_tokenizer_id)
        if self.student_tokenizer.pad_token is None:
            self.student_tokenizer.pad_token = self.student_tokenizer.eos_token
        self.student_image_transform = STUDENT_IMAGE_TRANSFORM

    def __len__(self) -> int:
        return len(self.data)

    def _extract_conversation(self, item: dict) -> tuple[str, str]:
        """
        Extract the first human instruction and GPT response from
        the LLaVA-Instruct conversation format.

        The JSON structure is:
            {"id": ..., "image": ..., "conversations": [
                {"from": "human", "value": "..."},
                {"from": "gpt", "value": "..."},
                ...
            ]}
        """
        conversations = item.get("conversations", [])
        instruction = ""
        response = ""
        for turn in conversations:
            if turn["from"] == "human":
                # Strip the <image>\n prefix that LLaVA-Instruct prepends
                instruction = turn["value"].replace("<image>\n", "").replace("<image>", "").strip()
            elif turn["from"] == "gpt":
                response = turn["value"].strip()
                break  # Take only the first Q&A pair
        return instruction, response

    def __getitem__(self, idx: int) -> dict:
        item = self.data[idx]

        # Load image
        image_filename = item.get("image", "")
        image_path = self.images_dir / image_filename
        image = Image.open(image_path).convert("RGB")

        # Extract text
        instruction, response = self._extract_conversation(item)
        full_text = LLAVA_PROMPT_TEMPLATE.format(
            instruction=instruction,
            response=response,
        )

        # --- Teacher preprocessing ---
        teacher_prompt = f"USER: <image>\n{instruction}\nASSISTANT: {response}"
        teacher_inputs = self.teacher_processor(
            text=teacher_prompt,
            images=image,
            return_tensors="pt",
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
        )

        # --- Student preprocessing ---
        # Image: standard torchvision transform for Vim (224x224)
        student_pixel_values = self.student_image_transform(image)

        # Text: tokenize with GPT-NeoX tokenizer for Mamba
        student_text = f"{instruction} {response}"
        student_tokens = self.student_tokenizer(
            student_text,
            return_tensors="pt",
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
        )

        # Build labels for hard loss (shift by 1 for next-token prediction)
        labels = student_tokens["input_ids"].clone().squeeze(0)
        # Mask padding tokens with -100 so CrossEntropyLoss ignores them
        labels[labels == self.student_tokenizer.pad_token_id] = -100

        return {
            "pixel_values": teacher_inputs["pixel_values"].squeeze(0),
            "input_ids": teacher_inputs["input_ids"].squeeze(0),
            "attention_mask": teacher_inputs["attention_mask"].squeeze(0),
            "student_pixel_values": student_pixel_values,
            "student_input_ids": student_tokens["input_ids"].squeeze(0),
            "labels": labels,
        }


class SyntheticDistillationDataset(Dataset):
    """
    Synthetic dataset for local prototyping without real data.

    Generates random images and dummy text tokens to verify that:
        1. The full pipeline (teacher + student) fits in VRAM.
        2. Gradients flow correctly through the student.
        3. The loss decreases over training steps.

    Args:
        num_samples:     Number of synthetic samples.
        teacher_seq_len: Sequence length for teacher input_ids.
        student_seq_len: Sequence length for student input_ids.
        teacher_vocab_size: Vocab size of the teacher tokenizer.
        student_vocab_size: Vocab size of the student tokenizer.
    """

    def __init__(
        self,
        num_samples: int = 100,
        teacher_seq_len: int = 1024,
        student_seq_len: int = 1024,
        teacher_vocab_size: int = 32000,
        student_vocab_size: int = 50254,
    ):
        self.num_samples = num_samples
        self.teacher_seq_len = teacher_seq_len
        self.student_seq_len = student_seq_len
        self.teacher_vocab_size = teacher_vocab_size
        self.student_vocab_size = student_vocab_size

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict:
        # LLaVA requires exactly 576 <image> tokens (32000) when 336x336 pixel_values are provided
        teacher_input_ids = torch.randint(0, self.teacher_vocab_size, (self.teacher_seq_len,))
        teacher_input_ids[:576] = 32000
        
        return {
            # Teacher inputs
            "pixel_values": torch.randn(3, 336, 336),
            "input_ids": teacher_input_ids,
            "attention_mask": torch.ones(self.teacher_seq_len, dtype=torch.long),
            # Student inputs
            "student_pixel_values": torch.randn(3, 224, 224),
            "student_input_ids": torch.randint(0, self.student_vocab_size, (self.student_seq_len,)),
            # Labels
            "labels": torch.randint(0, self.student_vocab_size, (self.student_seq_len,)),
        }


class DistillationCollator:
    """
    Custom collator that stacks all tensor fields into batches.

    This is needed because we have heterogeneous tensor shapes
    (teacher images are 336x336, student images are 224x224).
    """

    def __call__(self, batch: list[dict]) -> dict:
        collated = {}
        keys = batch[0].keys()
        for key in keys:
            collated[key] = torch.stack([sample[key] for sample in batch])
        return collated
