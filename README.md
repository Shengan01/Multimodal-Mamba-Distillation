# Multimodal Mamba Knowledge Distillation

Prototype of cross-architecture knowledge distillation: a frozen LLaVA-1.5 7B teacher supervises a
smaller Mamba-based student (Vision Mamba encoder + Mamba language model).

This is the first version of the code. The next commit fixes the loss, the vision encoder residual,
the vocabulary mismatch between teacher and student, and the data encoding, and adds tests.
