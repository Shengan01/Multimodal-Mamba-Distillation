"""
Offline Teacher Output Caching for Distillation.

This script runs the frozen teacher model (LLaVA-1.5 7B) over the
entire dataset ONCE, and saves the top-K logits to disk. During
training, the student reads these cached logits instead of running
the teacher — eliminating the biggest bottleneck (~90% of step time).

Usage:
    # Cache the full LLaVA-Instruct-150K dataset:
    python cache_teacher_outputs.py \
        --json_path src/data/llava_instruct_150k.json \
        --images_dir src/data/coco2017/train2017 \
        --cache_dir ./teacher_cache \
        --top_k 64 \
        --batch_size 1

    # Cache a small subset for testing:
    python cache_teacher_outputs.py \
        --json_path src/data/llava_instruct_150k.json \
        --images_dir src/data/coco2017/train2017 \
        --cache_dir ./teacher_cache \
        --top_k 64 \
        --limit 100

Disk usage estimate (150K samples, seq_len=1024):
    top_k=32:  ~20 GB
    top_k=64:  ~40 GB
    top_k=128: ~78 GB

Reference:
    Hinton et al., "Distilling the Knowledge in a Neural Network", 2015.
    "Offline distillation" — pre-compute teacher outputs to decouple
    teacher inference from student training.
"""

import argparse
import json
import os
import time
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
from transformers import AutoProcessor, AutoTokenizer

from src.models.teacher import TeacherLLaVA


# Same transform used by the student's Vim encoder
STUDENT_IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def parse_args():
    parser = argparse.ArgumentParser(
        description="Cache teacher (LLaVA-1.5) logits to disk for offline distillation."
    )
    parser.add_argument("--json_path", type=str, required=True,
                        help="Path to LLaVA-Instruct-150K JSON.")
    parser.add_argument("--images_dir", type=str, required=True,
                        help="Path to image directory (e.g., COCO train2017).")
    parser.add_argument("--cache_dir", type=str, default="./teacher_cache",
                        help="Directory to save cached teacher outputs.")
    parser.add_argument("--teacher_model_id", type=str,
                        default="llava-hf/llava-1.5-7b-hf",
                        help="HuggingFace ID for the teacher model.")
    parser.add_argument("--top_k", type=int, default=64,
                        help="Number of top logits to save per token position. "
                             "Higher = more faithful but larger files.")
    parser.add_argument("--max_length", type=int, default=1024,
                        help="Max token sequence length for the teacher.")
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Batch size for teacher inference (keep 1 for 16GB VRAM).")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit number of samples to cache (for testing).")
    parser.add_argument("--resume", action="store_true",
                        help="Skip samples that already have cached files.")
    return parser.parse_args()


def extract_conversation(item: dict) -> tuple[str, str]:
    """Extract first human instruction and GPT response from LLaVA format."""
    conversations = item.get("conversations", [])
    instruction = ""
    response = ""
    for turn in conversations:
        if turn["from"] == "human":
            instruction = turn["value"].replace("<image>\n", "").replace("<image>", "").strip()
        elif turn["from"] == "gpt":
            response = turn["value"].strip()
            break
    return instruction, response


def main():
    args = parse_args()

    # Setup
    torch.set_float32_matmul_precision("high")
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset metadata
    print(f"📂 Loading dataset from {args.json_path}")
    with open(args.json_path, "r") as f:
        data = json.load(f)
    if args.limit is not None:
        data = data[:args.limit]
    print(f"   {len(data)} samples to process")

    # Load teacher model
    print(f"🧠 Loading teacher: {args.teacher_model_id} (4-bit)")
    teacher = TeacherLLaVA(
        model_id=args.teacher_model_id,
        load_in_4bit=True,
    )
    teacher_processor = AutoProcessor.from_pretrained(args.teacher_model_id)
    teacher_processor.tokenizer.padding_side = "left"

    # Load student tokenizer (we also cache student_input_ids + labels)
    student_tokenizer = AutoTokenizer.from_pretrained("EleutherAI/gpt-neox-20b")
    if student_tokenizer.pad_token is None:
        student_tokenizer.pad_token = student_tokenizer.eos_token

    images_dir = Path(args.images_dir)

    # Track statistics
    cached_count = 0
    skipped_count = 0
    error_count = 0
    start_time = time.time()

    print(f"💾 Caching to: {cache_dir}")
    print(f"   Top-K: {args.top_k}")
    print(f"   Max length: {args.max_length}")
    print(f"   Resume: {args.resume}")
    print("=" * 60)

    for idx in tqdm(range(len(data)), desc="Caching teacher outputs"):
        item = data[idx]
        cache_path = cache_dir / f"sample_{idx:06d}.pt"

        # Skip if already cached (resume mode)
        if args.resume and cache_path.exists():
            skipped_count += 1
            continue

        try:
            # Load image
            image_filename = item.get("image", "")
            image_path = images_dir / image_filename
            if not image_path.exists():
                error_count += 1
                continue
            image = Image.open(image_path).convert("RGB")

            # Extract text
            instruction, response = extract_conversation(item)

            # --- Teacher preprocessing ---
            teacher_prompt = f"USER: <image>\n{instruction}\nASSISTANT: {response}"
            teacher_inputs = teacher_processor(
                text=teacher_prompt,
                images=image,
                return_tensors="pt",
                max_length=args.max_length,
                truncation=True,
                padding="max_length",
            )

            # Move to GPU
            teacher_inputs = {
                k: v.cuda() if isinstance(v, torch.Tensor) else v
                for k, v in teacher_inputs.items()
            }

            # Teacher forward pass
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
                teacher_logits, _ = teacher(
                    input_ids=teacher_inputs["input_ids"],
                    attention_mask=teacher_inputs["attention_mask"],
                    pixel_values=teacher_inputs["pixel_values"],
                )

            # Extract top-K logits (sparse representation)
            # teacher_logits shape: (1, seq_len, vocab_size)
            logits = teacher_logits.squeeze(0).float()  # (seq_len, vocab_size)
            topk_values, topk_indices = torch.topk(logits, k=args.top_k, dim=-1)
            # topk_values:  (seq_len, top_k) — float16 to save space
            # topk_indices: (seq_len, top_k) — int32

            # --- Student preprocessing ---
            student_pixel_values = STUDENT_IMAGE_TRANSFORM(image)
            student_text = f"{instruction} {response}"
            student_tokens = student_tokenizer(
                student_text,
                return_tensors="pt",
                max_length=args.max_length,
                truncation=True,
                padding="max_length",
            )
            student_input_ids = student_tokens["input_ids"].squeeze(0)
            labels = student_input_ids.clone()
            labels[labels == student_tokenizer.pad_token_id] = -100

            # Save everything to disk
            cache_data = {
                # Teacher outputs (sparse top-K)
                "teacher_topk_values": topk_values.half().cpu(),     # (seq_len, top_k)
                "teacher_topk_indices": topk_indices.int().cpu(),    # (seq_len, top_k)
                "teacher_vocab_size": logits.size(-1),               # scalar
                # Student inputs
                "student_pixel_values": student_pixel_values.cpu(),  # (3, 224, 224)
                "student_input_ids": student_input_ids.cpu(),        # (seq_len,)
                "labels": labels.cpu(),                              # (seq_len,)
            }
            torch.save(cache_data, cache_path)
            cached_count += 1

        except Exception as e:
            error_count += 1
            if error_count <= 5:
                tqdm.write(f"⚠️  Error on sample {idx}: {e}")
            elif error_count == 6:
                tqdm.write("⚠️  Suppressing further error messages...")

    # Summary
    elapsed = time.time() - start_time
    total_size_bytes = sum(
        f.stat().st_size for f in cache_dir.glob("*.pt") if f.is_file()
    )
    total_size_gb = total_size_bytes / (1024 ** 3)

    print("=" * 60)
    print("✅ Caching complete!")
    print(f"   Cached:  {cached_count}")
    print(f"   Skipped: {skipped_count} (already existed)")
    print(f"   Errors:  {error_count}")
    print(f"   Time:    {elapsed / 60:.1f} min")
    print(f"   Size:    {total_size_gb:.2f} GB")
    print(f"   Dir:     {cache_dir.resolve()}")
    print("=" * 60)
    print()
    print("Next step: run training with cached outputs:")
    print(f"  python train.py --mode cached --cache_dir {cache_dir} --max_steps 10000")


if __name__ == "__main__":
    main()
