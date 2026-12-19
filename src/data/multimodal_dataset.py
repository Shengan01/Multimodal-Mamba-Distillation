"""
Multimodal Dataset for Knowledge Distillation.

Handles the key challenge of distillation data loading: we need to prepare
inputs for TWO different models simultaneously in each batch:

    Teacher (LLaVA-1.5):
        - pixel_values:   (B, 3, 336, 336) via LLaVA's CLIP processor
        - input_ids:      tokenized with LLaVA's tokenizer, right-padded
        - attention_mask: matching attention mask

    Student (Vim + Mamba):
        - student_pixel_values: (B, 3, 224, 224) via standard ImageNet normalization
        - student_input_ids:    the teacher's tokens after the image block

Both models see the SAME image and the SAME text tokens (see encoding.py).

We support two data sources:
    1. LLaVA-Instruct-150K (JSON + COCO images) — for full training
    2. A synthetic/dummy mode for local prototyping on 16GB VRAM

Reference:
    Liu et al., "Visual Instruction Tuning", NeurIPS 2023.
    Dataset: liuhaotian/LLaVA-Instruct-150K on HuggingFace.
"""

import json
from pathlib import Path
from typing import Optional

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from transformers import AutoProcessor

from src.data.encoding import IGNORE_INDEX, encode_conversation, pad_right


# Standard ImageNet normalization for the student's Vim encoder
STUDENT_IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

class MultimodalDistillationDataset(Dataset):
    """
    Dataset that produces dual-preprocessed samples for teacher and student.

    Each sample contains:
        - pixel_values:          Image for LLaVA (336x336, CLIP normalization)
        - input_ids:             Teacher tokens, padded to max_length
        - attention_mask:        Attention mask for LLaVA
        - teacher_text_start:    Teacher position of the first token after the image
        - student_pixel_values:  Image for Vim (224x224, ImageNet normalization)
        - student_input_ids:     Text tokens shared with the teacher (unpadded)
        - labels:                Response token IDs, -100 elsewhere (unshifted)

    Args:
        json_path:      Path to the LLaVA-Instruct-150K JSON file.
        images_dir:     Path to directory containing the images.
        teacher_model_id: HuggingFace model ID for the teacher's processor.
        max_length:     Maximum token sequence length.
        limit:          Limit the dataset size (useful for debugging).
    """

    def __init__(
        self,
        json_path: str,
        images_dir: str,
        teacher_model_id: str = "llava-hf/llava-1.5-7b-hf",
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

        # One tokenizer for both models, taken from the teacher
        self.teacher_processor = AutoProcessor.from_pretrained(teacher_model_id)
        self.pad_token_id = self.teacher_processor.tokenizer.pad_token_id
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
        sample = encode_conversation(
            self.teacher_processor, image, instruction, response, self.max_length
        )

        # Pad the teacher on the right so that text_start stays valid
        ids = sample["teacher_input_ids"]
        input_ids = torch.full((self.max_length,), self.pad_token_id, dtype=torch.long)
        input_ids[: len(ids)] = ids
        attention_mask = torch.zeros(self.max_length, dtype=torch.long)
        attention_mask[: len(ids)] = 1

        return {
            "pixel_values": sample["teacher_pixel_values"],
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "teacher_text_start": torch.tensor(sample["text_start"]),
            "student_pixel_values": self.student_image_transform(image),
            "student_input_ids": sample["student_input_ids"],
            "labels": sample["labels"],
        }


class SyntheticDistillationDataset(Dataset):
    """
    Random tokens laid out like real samples. Checks shapes, VRAM and gradient
    flow only: a falling loss here says nothing about learning.

    Args:
        num_samples:    Number of synthetic samples.
        teacher_length: Teacher sequence length after padding.
        text_len:       Text tokens after the image block.
        response_len:   How many of those are response (target) tokens.
        vocab_size:     Range to draw ordinary token IDs from.
    """

    IMAGE_TOKEN_ID = 32000
    PAD_TOKEN_ID = 32001
    NUM_IMAGE_TOKENS = 576  # LLaVA-1.5 at 336x336

    def __init__(
        self,
        num_samples: int = 100,
        teacher_length: int = 1024,
        text_len: int = 128,
        response_len: int = 64,
        vocab_size: int = 32000,
    ):
        self.num_samples = num_samples
        self.teacher_length = teacher_length
        self.text_len = text_len
        self.response_len = response_len
        self.vocab_size = vocab_size

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict:
        text = torch.randint(3, self.vocab_size, (self.text_len,))
        text_start = 1 + self.NUM_IMAGE_TOKENS  # BOS + image tokens
        end = text_start + self.text_len

        input_ids = torch.full((self.teacher_length,), self.PAD_TOKEN_ID, dtype=torch.long)
        input_ids[0] = 1
        input_ids[1:text_start] = self.IMAGE_TOKEN_ID
        input_ids[text_start:end] = text
        attention_mask = torch.zeros(self.teacher_length, dtype=torch.long)
        attention_mask[:end] = 1

        labels = text.clone()
        labels[: -self.response_len] = IGNORE_INDEX

        return {
            "pixel_values": torch.randn(3, 336, 336),
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "teacher_text_start": torch.tensor(text_start),
            "student_pixel_values": torch.randn(3, 224, 224),
            "student_input_ids": text,
            "labels": labels,
        }


class DistillationCollator:
    """
    Stacks tensors into batches. Student text has a different length per sample,
    so it is right-padded to the longest in the batch.
    """

    PAD_VALUES = {"student_input_ids": 0, "labels": IGNORE_INDEX}

    def __call__(self, batch: list[dict]) -> dict:
        collated = {}
        for key in batch[0]:
            values = [sample[key] for sample in batch]
            if key in self.PAD_VALUES:
                collated[key] = pad_right(values, self.PAD_VALUES[key])
            else:
                collated[key] = torch.stack(values)
        return collated
