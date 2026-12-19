"""
Training entry point for Multimodal Mamba Knowledge Distillation.

Supports three data modes:
    1. synthetic — random data for local prototyping
    2. real     — full LLaVA-Instruct-150K with online teacher inference
    3. cached   — precomputed teacher logits from disk (5-10x faster)

Usage:
    # Local prototyping with synthetic data (16GB GPU):
    python train.py --mode synthetic --max_steps 50

    # Full training with LLaVA-Instruct-150K (online teacher):
    python train.py --mode real \
        --json_path /path/to/llava_instruct_150k.json \
        --images_dir /path/to/coco/train2017 \
        --max_steps 10000

    # FAST training with cached teacher outputs (recommended):
    # Step 1: Cache teacher outputs once (~2-3h)
    #   python cache_teacher_outputs.py --json_path ... --images_dir ... --cache_dir ./teacher_cache
    # Step 2: Train student using cache (~1-2h per experiment)
    python train.py --mode cached \
        --cache_dir ./teacher_cache \
        --batch_size 4 \
        --max_steps 10000

    # Cluster training with larger models:
    python train.py --mode cached \
        --cache_dir ./teacher_cache \
        --vim_config vim-small \
        --mamba_model_id state-spaces/mamba-370m \
        --batch_size 4 \
        --max_steps 50000 \
        --precision bf16-mixed \
        --use_wandb
"""

import argparse

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    LearningRateMonitor,
    TQDMProgressBar,
)
from pytorch_lightning.loggers import WandbLogger, CSVLogger
from torch.utils.data import DataLoader

from src.data.multimodal_dataset import (
    MultimodalDistillationDataset,
    SyntheticDistillationDataset,
    DistillationCollator,
)
from src.distillation.lightning_module import MambaDistillationModule


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cross-Architecture Multimodal Knowledge Distillation: Transformer → Mamba"
    )

    # Data
    parser.add_argument(
        "--mode",
        type=str,
        choices=["synthetic", "real", "cached"],
        default="synthetic",
        help="'synthetic' for prototyping, 'real' for online teacher, 'cached' for offline (fastest).",
    )
    parser.add_argument("--json_path", type=str, default=None, help="Path to LLaVA-Instruct JSON.")
    parser.add_argument("--images_dir", type=str, default=None, help="Path to image directory.")
    parser.add_argument("--cache_dir", type=str, default="./teacher_cache",
                        help="Directory with cached teacher outputs (for mode='cached').")
    parser.add_argument("--data_limit", type=int, default=None, help="Limit dataset size.")
    parser.add_argument("--max_length", type=int, default=1024, help="Max token sequence length.")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader workers.")

    # Model
    parser.add_argument(
        "--teacher_model_id",
        type=str,
        default="llava-hf/llava-1.5-7b-hf",
        help="HuggingFace ID for the teacher MLLM.",
    )
    parser.add_argument(
        "--vim_config",
        type=str,
        default="vim-tiny",
        choices=["vim-tiny", "vim-small", "vim-base"],
        help="Vision Mamba variant.",
    )
    parser.add_argument(
        "--mamba_model_id",
        type=str,
        default="state-spaces/mamba-130m",
        help="HuggingFace ID for the student Mamba backbone.",
    )

    # Distillation
    parser.add_argument("--temperature", type=float, default=4.0, help="KL-div temperature.")
    parser.add_argument("--alpha", type=float, default=0.7, help="Soft loss weight (1.0 = pure soft).")

    # Training
    parser.add_argument("--batch_size", type=int, default=1, help="Per-device batch size.")
    parser.add_argument("--accumulate_grad_batches", type=int, default=16, help="Gradient accumulation.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate.")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="AdamW weight decay.")
    parser.add_argument("--max_steps", type=int, default=10000, help="Total training steps.")
    parser.add_argument("--warmup_steps", type=int, default=100, help="LR warmup steps (at most max_steps // 2).")
    parser.add_argument("--val_check_interval", type=float, default=0.25, help="Validation frequency.")
    parser.add_argument(
        "--precision",
        type=str,
        default="bf16-mixed",  # 16-mixed overflows fp16 in the student's first Mamba layer and gives NaNs
        choices=["32", "16-mixed", "bf16-mixed"],
        help="Training precision.",
    )
    parser.add_argument("--compile", action="store_true",
                        help="Apply torch.compile() to student model for ~20-30%% speedup.")

    # Logging & Checkpointing
    parser.add_argument("--project_name", type=str, default="mamba-distill", help="W&B project name.")
    parser.add_argument("--run_name", type=str, default=None, help="W&B run name.")
    parser.add_argument("--output_dir", type=str, default="./checkpoints", help="Checkpoint directory.")
    parser.add_argument("--use_wandb", action="store_true", help="Enable Weights & Biases logging.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")

    return parser.parse_args()


def main():
    args = parse_args()

    # Enable Tensor Core utilization on Ampere+ GPUs
    torch.set_float32_matmul_precision("high")

    pl.seed_everything(args.seed)

    # ── Data ──────────────────────────────────────────────────────────
    cached_mode = False

    if args.mode == "synthetic":
        print("🔧 Using SYNTHETIC data for local prototyping")
        train_dataset = SyntheticDistillationDataset(num_samples=200)
        val_dataset = SyntheticDistillationDataset(num_samples=50)
        collator = DistillationCollator()

    elif args.mode == "real":
        if args.json_path is None or args.images_dir is None:
            raise ValueError("--json_path and --images_dir are required for mode='real'")
        print(f"📦 Loading real data from {args.json_path}")
        train_dataset = MultimodalDistillationDataset(
            json_path=args.json_path,
            images_dir=args.images_dir,
            teacher_model_id=args.teacher_model_id,
            max_length=args.max_length,
            limit=args.data_limit,
        )
        # Use last 5% as validation
        total = len(train_dataset)
        val_size = max(1, int(total * 0.05))
        train_size = total - val_size
        train_dataset, val_dataset = torch.utils.data.random_split(
            train_dataset, [train_size, val_size]
        )
        collator = DistillationCollator()

    elif args.mode == "cached":
        from src.data.cached_dataset import CachedDistillationDataset, CachedDistillationCollator
        print(f"⚡ Using CACHED teacher outputs from {args.cache_dir}")
        full_dataset = CachedDistillationDataset(
            cache_dir=args.cache_dir,
            limit=args.data_limit,
        )
        # Split: last 5% as validation
        total = len(full_dataset)
        val_size = max(1, int(total * 0.05))
        train_size = total - val_size
        train_dataset, val_dataset = torch.utils.data.random_split(
            full_dataset, [train_size, val_size]
        )
        collator = CachedDistillationCollator()
        cached_mode = True

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collator,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collator,
        pin_memory=True,
    )

    # ── Model ─────────────────────────────────────────────────────────
    model = MambaDistillationModule(
        teacher_model_id=args.teacher_model_id,
        vim_config=args.vim_config,
        mamba_model_id=args.mamba_model_id,
        temperature=args.temperature,
        alpha=args.alpha,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        max_steps=args.max_steps,
        cached_mode=cached_mode,
        compile_student=args.compile,
    )

    # ── Logging ───────────────────────────────────────────────────────
    loggers = [CSVLogger(save_dir=args.output_dir, name="csv_logs")]
    if args.use_wandb:
        loggers.append(
            WandbLogger(
                project=args.project_name,
                name=args.run_name,
                save_dir=args.output_dir,
            )
        )

    # ── Callbacks ─────────────────────────────────────────────────────
    callbacks = [
        ModelCheckpoint(
            dirpath=f"{args.output_dir}/checkpoints",
            filename="mamba-distill-{step:06d}-{val/loss:.4f}",
            monitor="val/loss",
            mode="min",
            save_top_k=3,
            every_n_train_steps=500,
        ),
        LearningRateMonitor(logging_interval="step"),
        TQDMProgressBar(refresh_rate=1),
    ]

    # Calculate max epochs to fix progress bar displays
    batches_per_epoch = len(train_loader)
    steps_per_epoch = max(1, batches_per_epoch // args.accumulate_grad_batches)
    max_epochs = (args.max_steps + steps_per_epoch - 1) // steps_per_epoch

    # ── Trainer ───────────────────────────────────────────────────────
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        max_steps=args.max_steps,
        accumulate_grad_batches=args.accumulate_grad_batches,
        precision=args.precision,
        gradient_clip_val=1.0,
        val_check_interval=args.val_check_interval,
        logger=loggers,
        callbacks=callbacks,
        enable_checkpointing=True,
        deterministic=False,
        log_every_n_steps=10,
    )

    # ── Train ─────────────────────────────────────────────────────────
    mode_label = "CACHED (offline)" if cached_mode else "ONLINE (teacher in loop)"
    print("=" * 60)
    print("🚀 Starting Cross-Architecture Multimodal Distillation")
    print(f"   Mode:        {mode_label}")
    if not cached_mode:
        print(f"   Teacher:     {args.teacher_model_id}")
    print(f"   Student Vim: {args.vim_config}")
    print(f"   Student LM:  {args.mamba_model_id}")
    print(f"   Temperature: {args.temperature}")
    print(f"   Alpha:       {args.alpha}")
    print(f"   Precision:   {args.precision}")
    print(f"   Batch:       {args.batch_size} × {args.accumulate_grad_batches} accum")
    print(f"   Max Steps:   {args.max_steps}")
    if args.compile:
        print("   Compiled:    ✅ torch.compile()")
    print("=" * 60)

    trainer.fit(model, train_loader, val_loader)

    print("✅ Training complete!")
    print(f"   Best checkpoint: {trainer.checkpoint_callback.best_model_path}")


if __name__ == "__main__":
    import torch.utils.data
    main()
