"""
Move a pretrained LM's embeddings onto a different tokenizer.

Logit distillation needs teacher and student to share token IDs. The pretrained
Mamba LM uses GPT-NeoX and the teacher uses Llama. The Mamba blocks are kept;
each Llama token's embedding starts as the mean of the NeoX embeddings of the
pieces that spell the same string.

This is an initialisation heuristic. Training still has to adapt to it.
"""

import re

import torch

_BYTE_TOKEN = re.compile(r"^<0x([0-9A-F]{2})>$")


def token_to_text(token: str, special_tokens: set[str]) -> str:
    """The string a Llama token stands for, or "" if it has none on its own."""
    if token in special_tokens:
        return ""
    byte = _BYTE_TOKEN.match(token)
    if byte:
        value = int(byte.group(1), 16)
        return chr(value) if value < 128 else ""
    return token.replace("▁", " ")


def transplant_embeddings(
    source_weight: torch.Tensor,
    source_tokenizer,
    target_tokenizer,
    target_vocab_size: int,
) -> torch.Tensor:
    """
    Args:
        source_weight:     (source_vocab, dim) pretrained embedding table.
        target_vocab_size: rows of the new table (may exceed len(tokenizer)).

    Returns:
        (target_vocab_size, dim). EOS copies the source EOS. Rows with no source
        string get the mean source embedding: random rows would outscore real
        tokens through the tied LM head, because typical logits are negative.
    """
    new = source_weight.mean(dim=0).repeat(target_vocab_size, 1)

    ids = list(range(min(len(target_tokenizer), target_vocab_size)))
    special = set(target_tokenizer.all_special_tokens) | {"<image>", "<pad>"}
    texts = [token_to_text(t, special) for t in target_tokenizer.convert_ids_to_tokens(ids)]

    rows = [i for i, text in zip(ids, texts) if text]
    pieces = source_tokenizer([texts[i] for i in rows], add_special_tokens=False)["input_ids"]
    for row, source_ids in zip(rows, pieces):
        if source_ids:
            new[row] = source_weight[source_ids].mean(dim=0)

    new[target_tokenizer.eos_token_id] = source_weight[source_tokenizer.eos_token_id]
    return new
