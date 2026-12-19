"""
Tiny-tensor tests for the distillation signal (shared vocabulary, teacher/student
alignment, next-token shift, loss averaging), the Vim residual and the LR
schedule. No GPU or model downloads.

Run with pytest, or directly: python -m tests.test_distillation
"""

import torch
import torch.nn.functional as F

from src.data.encoding import IGNORE_INDEX, build_sequences, pad_right
from src.distillation.lightning_module import warmup_cosine
from src.distillation.losses import (
    CombinedDistillationLoss,
    SoftDistillationLoss,
    SparseSoftDistillationLoss,
    gather_teacher_rows,
    select_target_positions,
)
from src.models.vision_mamba import VisionMambaEncoder
from src.models.vocab_transplant import transplant_embeddings

IMAGE, EOS, V = 9, 2, 12


def make_sequences(response=(6, 7)):
    # BOS, one word, 3 image tokens, then the question
    return build_sequences([1, 3, IMAGE, IMAGE, IMAGE, 4, 5], list(response), IMAGE, EOS, 64)


def test_student_text_is_the_teachers_tokens_after_the_image():
    s = make_sequences()
    assert s["text_start"] == 5
    assert s["student_ids"] == [4, 5, 6, 7, EOS]
    assert s["labels"] == [IGNORE_INDEX, IGNORE_INDEX, 6, 7, EOS]


def test_truncation_keeps_labels_aligned():
    s = build_sequences([1, IMAGE, 4, 5], [6, 7, 8], IMAGE, EOS, max_length=6)
    assert s["student_ids"] == [4, 5, 6, 7]
    assert s["labels"] == [IGNORE_INDEX, IGNORE_INDEX, 6, 7]


def test_rows_are_shifted_and_paired_by_token():
    """Each row carries the token at its position, so pairing can be read off."""
    samples = [make_sequences((6, 7)), make_sequences((8,))]
    ids = pad_right([torch.tensor(s["student_ids"]) for s in samples], 0)
    labels = pad_right([torch.tensor(s["labels"]) for s in samples], IGNORE_INDEX)
    starts = torch.tensor([s["text_start"] for s in samples])

    num_visual = 2
    visual = torch.zeros(2, num_visual, V)
    student = torch.cat([visual, F.one_hot(ids, V).float()], dim=1)
    teacher = torch.zeros(2, 16, V)
    for b, s in enumerate(samples):
        teacher[b, : len(s["teacher_ids"])] = F.one_hot(torch.tensor(s["teacher_ids"]), V).float()

    rows, targets, mask = select_target_positions(student, labels)
    teacher_rows = gather_teacher_rows(teacher, starts, mask)

    # Targets are the response tokens and EOS, padding excluded
    assert targets.tolist() == [6, 7, EOS, 8, EOS]
    # The predicting row sits on the token just before the target
    assert rows.argmax(-1).tolist() == [5, 6, 7, 5, 8]
    # Teacher and student rows describe the same token
    assert torch.equal(rows, teacher_rows)


def test_copying_the_input_is_penalised():
    s = make_sequences()
    ids = torch.tensor([s["student_ids"]])
    labels = torch.tensor([s["labels"]])
    criterion = CombinedDistillationLoss(temperature=1.0, alpha=0.0)

    def loss_for(logits):
        rows, targets, _ = select_target_positions(logits, labels)
        return criterion(rows, targets, teacher_logits=torch.zeros_like(rows))[0].item()

    copier = F.one_hot(ids, V).float() * 30
    predictor = F.one_hot(torch.roll(ids, -1, dims=1), V).float() * 30
    assert loss_for(predictor) < 1e-4
    assert loss_for(copier) > 10


def test_both_terms_are_per_token_means():
    torch.manual_seed(0)
    student, teacher = torch.randn(5, V), torch.randn(5, V)
    targets = torch.randint(0, V, (5,))
    criterion = CombinedDistillationLoss(temperature=4.0, alpha=0.7)

    _, once = criterion(student, targets, teacher_logits=teacher)
    _, thrice = criterion(
        student.repeat(3, 1), targets.repeat(3), teacher_logits=teacher.repeat(3, 1)
    )
    for key in once:
        assert torch.isclose(once[key], thrice[key]), key
    assert torch.isclose(once["loss_total"], 0.7 * once["loss_soft"] + 0.3 * once["loss_hard"])


def test_kl_matches_definition_and_is_zero_for_identical_logits():
    torch.manual_seed(0)
    s, t, T = torch.randn(4, V), torch.randn(4, V), 4.0
    p, q = F.softmax(t / T, -1), F.softmax(s / T, -1)
    expected = (p * (p / q).log()).sum(-1).mean() * T**2
    assert torch.isclose(SoftDistillationLoss(T)(s, t), expected, rtol=1e-4)
    assert SoftDistillationLoss(T)(t, t).abs() < 1e-5


def test_sparse_equals_dense_when_k_is_the_whole_vocabulary():
    torch.manual_seed(0)
    s, t = torch.randn(4, V), torch.randn(4, V)
    values, indices = torch.topk(t, k=V, dim=-1)
    assert torch.isclose(
        SparseSoftDistillationLoss(4.0)(s, values, indices),
        SoftDistillationLoss(4.0)(s, t),
        rtol=1e-4,
    )


def test_vocabulary_mismatch_is_an_error():
    try:
        SoftDistillationLoss()(torch.zeros(2, V + 1), torch.zeros(2, V))
    except ValueError:
        return
    raise AssertionError("mismatched vocabularies were accepted")


def test_no_targets_gives_zero_not_nan():
    empty = torch.zeros(0, V, requires_grad=True)
    loss, _ = CombinedDistillationLoss()(
        empty, torch.zeros(0, dtype=torch.long), teacher_logits=torch.zeros(0, V)
    )
    assert loss.item() == 0.0


class FakeTokenizer:
    eos_token_id = 0

    def __init__(self, tokens):
        self.tokens = tokens
        self.all_special_tokens = [tokens[0]]

    def __len__(self):
        return len(self.tokens)

    def convert_ids_to_tokens(self, ids):
        return [self.tokens[i] for i in ids]

    def __call__(self, texts, add_special_tokens=False):
        lookup = {t: i for i, t in enumerate(self.tokens)}
        return {"input_ids": [[lookup[w] for w in [text] if w in lookup] for text in texts]}


def test_embeddings_follow_the_string_not_the_id():
    source = FakeTokenizer(["<eos>", " the", " dog"])
    target = FakeTokenizer(["</s>", "▁dog", "▁the"])
    weight = torch.arange(12.0).view(3, 4)
    new = transplant_embeddings(weight, source, target, target_vocab_size=5)
    assert torch.equal(new[1], weight[2])  # "dog"
    assert torch.equal(new[2], weight[1])  # "the"
    assert torch.equal(new[0], weight[0])  # EOS
    assert new.shape == (5, 4)
    # Rows with no source token take the mean, never random values
    assert torch.equal(new[3:], weight.mean(0).expand(2, 4))


class Zero(torch.nn.Module):
    def forward(self, x):
        return torch.zeros_like(x)


def test_vim_residual_does_not_grow_with_depth():
    """With silent mixers, the residual reaching the final norm is the input."""
    torch.manual_seed(0)
    encoder = VisionMambaEncoder(
        img_size=32, embed_dim=8, depth=8, drop_path_rate=0.0,
        rms_norm=False, fused_add_norm=False,  # the fused kernels need a GPU
    ).eval()
    for layer in encoder.layers:
        layer.mixer = Zero()

    seen = {}
    encoder.layers[0].register_forward_pre_hook(lambda m, args: seen.update(first=args[0]))
    encoder.norm_f.register_forward_pre_hook(lambda m, args: seen.update(last=args[0]))
    with torch.no_grad():
        encoder(torch.randn(2, 3, 32, 32))
    assert torch.allclose(seen["last"], seen["first"])


def test_lr_warms_up_then_decays_and_never_rises_again():
    lr = [warmup_cosine(s, warmup_steps=100, max_steps=1000) for s in range(1200)]
    assert abs(lr[0] - 0.01) < 1e-9 and abs(lr[99] - 1.0) < 1e-9
    assert all(a < b for a, b in zip(lr[:99], lr[1:100]))
    assert all(a >= b for a, b in zip(lr[100:], lr[101:]))
    assert abs(lr[1000] - 0.01) < 1e-9 and abs(lr[-1] - 0.01) < 1e-9


def test_short_run_still_reaches_peak_lr():
    lr = [warmup_cosine(s, warmup_steps=100, max_steps=50) for s in range(51)]
    assert max(lr) == 1.0 and lr.index(1.0) == 24 and abs(lr[50] - 0.01) < 1e-9


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, test in tests:
        test()
        print("PASS", name)
    print(f"{len(tests)} passed")
