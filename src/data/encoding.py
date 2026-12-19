"""
Shared tokenisation for teacher and student.

Both models use the teacher's (Llama) tokenizer and see the same text:

    Teacher: [BOS "USER: "] [576 image tokens] [text ...........]
    Student:                [196 visual tokens] [text ...........]

The student's text is exactly the teacher's tokens after the image block, so
student text position i and teacher position `text_start + i` hold the same token.

`labels` marks which text tokens are training targets (the response and EOS).
It is NOT shifted here; the loss does the next-token shift.
"""

import torch

IGNORE_INDEX = -100


def build_sequences(
    prompt_ids: list[int],
    response_ids: list[int],
    image_token_id: int,
    eos_token_id: int,
    max_length: int,
) -> dict:
    """
    Args:
        prompt_ids:   teacher prompt up to "ASSISTANT:", with image tokens expanded.
        response_ids: response tokens without special tokens.

    Returns:
        teacher_ids: unpadded teacher sequence, truncated to max_length.
        text_start:  index in teacher_ids of the first token after the image block.
        student_ids: teacher_ids[text_start:].
        labels:      same length as student_ids; IGNORE_INDEX outside the response.
    """
    teacher_ids = (list(prompt_ids) + list(response_ids) + [eos_token_id])[:max_length]

    image_positions = [i for i, t in enumerate(prompt_ids) if t == image_token_id]
    if not image_positions:
        raise ValueError("prompt_ids contains no image tokens")
    text_start = image_positions[-1] + 1
    if text_start >= len(teacher_ids):
        raise ValueError(f"max_length={max_length} leaves no room for text after the image")

    student_ids = teacher_ids[text_start:]
    response_start = len(prompt_ids) - text_start
    labels = [t if i >= response_start else IGNORE_INDEX for i, t in enumerate(student_ids)]

    return {
        "teacher_ids": teacher_ids,
        "text_start": text_start,
        "student_ids": student_ids,
        "labels": labels,
    }


def encode_conversation(processor, image, instruction: str, response: str, max_length: int) -> dict:
    """Tokenise one sample with the teacher's processor. Returns unpadded tensors."""
    tokenizer = processor.tokenizer
    prompt = processor(
        text=f"USER: <image>\n{instruction}\nASSISTANT:",
        images=image,
        return_tensors="pt",
    )
    seqs = build_sequences(
        prompt_ids=prompt["input_ids"][0].tolist(),
        response_ids=tokenizer(response, add_special_tokens=False)["input_ids"],
        image_token_id=tokenizer.convert_tokens_to_ids("<image>"),
        eos_token_id=tokenizer.eos_token_id,
        max_length=max_length,
    )
    return {
        "teacher_input_ids": torch.tensor(seqs["teacher_ids"], dtype=torch.long),
        "teacher_pixel_values": prompt["pixel_values"][0],
        "text_start": seqs["text_start"],
        "student_input_ids": torch.tensor(seqs["student_ids"], dtype=torch.long),
        "labels": torch.tensor(seqs["labels"], dtype=torch.long),
    }


def pad_right(tensors: list[torch.Tensor], value: int | float) -> torch.Tensor:
    """Stack tensors that differ only in their first dimension, padding on the right."""
    return torch.nn.utils.rnn.pad_sequence(tensors, batch_first=True, padding_value=value)
