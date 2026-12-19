# Multimodal Mamba Knowledge Distillation

Prototype of cross-architecture knowledge distillation: a frozen LLaVA-1.5 7B teacher supervises a much smaller Mamba-based student (Vision Mamba encoder + Mamba language model). The aim is a linear-time multimodal model; nothing here targets mobile devices yet, and the student has not been benchmarked.

## Status

Experimental. The pipeline is implemented; there are no trained-model results yet.

- **Teacher:** LLaVA-1.5 7B (`llava-hf/llava-1.5-7b-hf`), loaded in 4-bit.
- **Student:** Vision Mamba (Vim) encoder, a projector, and a pretrained Mamba language model (`state-spaces/mamba-130m` by default).
- **Loss:** KL divergence between teacher and student logits plus cross-entropy, averaged over target tokens (`src/distillation/losses.py`). There is no hidden-state alignment.

## Layout

- `cache_teacher_outputs.py`: precomputes teacher outputs.
- `train.py`: trains the student (see the usage notes at the top of the file).
- `src/`: data, models and distillation code.
- `tests/test_distillation.py`: tests.
- History: the first commit is the original prototype; the second one fixes the loss, the vision encoder and the data encoding (`git log -p` shows exactly what changed).

## Setup and usage

Needs Python 3.10, a CUDA GPU (developed on 16 GB) and `mamba-ssm` with `causal-conv1d`.

```bash
uv sync
# data (not in the repo): LLaVA-Instruct-150K JSON and COCO train2017 images
python train.py --mode synthetic --max_steps 50        # random data, checks the pipeline
python train.py --mode real --json_path llava_instruct_150k.json --images_dir coco/train2017
python -m tests.test_distillation                       # 13 small tests
```

`train.py` also supports a `cached` mode that reads precomputed teacher logits; see its docstring.

## Known limitations

- No trained-model results, no benchmark and no latency measurement yet. The first planned experiment is the same student trained with and without the KL term.
- The default precision is `bf16-mixed`; `16-mixed` overflows inside the first Mamba layer.
- Cached mode stores the top 64 logits, which hold only a small share of the teacher's probability at temperature 4.
- The vision encoder alternates forward and flipped layers instead of running both directions inside each block, as in the Vim paper.
- Validation is split by sample, so the same image can be in both train and validation.
