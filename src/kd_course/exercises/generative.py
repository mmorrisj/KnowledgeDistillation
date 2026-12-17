"""Module 6 exercises: distilling a model that writes, one token at a time."""

from __future__ import annotations

from collections import Counter

from kd_course.exercises._core import Exercise, register


def _logits() -> list[tuple]:
    import torch

    generator = torch.Generator().manual_seed(11)
    peaked = torch.tensor([[4.0, 3.0, 0.5, 0.0, -1.0, -2.0]], dtype=torch.float64)
    spread = torch.randn(3, 9, generator=generator, dtype=torch.float64) * 2
    return [(peaked, 2), (peaked, 3), (spread, 4), (spread, 1)]


def _top_k(logits, k, renormalise=True, largest=True):
    import torch

    top = torch.softmax(logits, dim=-1).topk(k, dim=-1, largest=largest)
    values = top.values / top.values.sum(dim=-1, keepdim=True) if renormalise else top.values
    return top.indices, values


def _batch_renormalised(logits, k):
    indices, values = _top_k(logits, k, renormalise=False)
    return indices, values / values.sum()


register(
    Exercise(
        name="top_k_targets",
        cases=_logits,
        reference=_top_k,
        success="The teacher's k favourite tokens and how it splits its belief among them.",
        fallback="Take the softmax over the vocabulary, keep the k largest probabilities in "
        "each row with their token ids, and divide each row by its sum. Return (ids, "
        "probabilities).",
        mistakes={
            "The kept probabilities do not add up to 1. After dropping the other tokens, "
            "divide each row by its sum.": lambda logits, k: _top_k(logits, k, renormalise=False),
            "You returned logits, not probabilities. Apply softmax first.": lambda logits, k: (
                logits.topk(k, dim=-1).indices,
                logits.topk(k, dim=-1).values,
            ),
            "Those are the k least likely tokens. Keep the k largest.": (
                lambda logits, k: _top_k(logits, k, largest=False)
            ),
            "You divided by the sum over the whole batch. Each row is one position: divide "
            "each row by its own sum.": _batch_renormalised,
            "The two results are in the wrong order. Return (ids, probabilities).": (
                lambda logits, k: _top_k(logits, k)[::-1]
            ),
        },
    )
)


def _losses() -> list[tuple]:
    import torch

    generator = torch.Generator().manual_seed(5)
    loss = torch.rand(3, 5, generator=generator, dtype=torch.float64) * 4
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 0, 0], [1, 0, 0, 0, 0]], dtype=torch.float64)
    return [(loss, mask), (loss[:2], mask[:2]), (loss[:1], mask[:1])]


register(
    Exercise(
        name="masked_mean",
        cases=_losses,
        reference=lambda loss, mask: (loss * mask).sum() / mask.sum(),
        success="Padding takes no part: the average is over real tokens only.",
        fallback="Multiply the losses by the mask, add them all up, and divide by the number "
        "of real tokens, `mask.sum()`.",
        mistakes={
            "Padding is being counted. Multiply by the mask before adding up, and divide by "
            "the number of real tokens.": lambda loss, mask: loss.mean(),
            "You divided by every position, padding included. Divide by `mask.sum()`, the "
            "number of real tokens.": lambda loss, mask: (loss * mask).mean(),
            "That is the total. Divide by the number of real tokens to get an average.": (
                lambda loss, mask: (loss * mask).sum()
            ),
            "You averaged each sequence, then averaged those. That gives a short answer's "
            "tokens more weight. Average over all real tokens at once.": lambda loss, mask: (
                (loss * mask).sum(dim=1) / mask.sum(dim=1)
            ).mean(),
            "You divided by the number of sequences. Divide by the number of real "
            "tokens.": lambda loss, mask: (loss * mask).sum() / loss.shape[0],
        },
    )
)


def _token_f1(prediction, reference, words=lambda s: s.lower().split(), overlap=None):
    predicted, wanted = words(prediction), words(reference)
    if not predicted or not wanted:
        return 0.0
    if overlap is None:
        shared = sum((Counter(predicted) & Counter(wanted)).values())
    else:
        shared = overlap(predicted, wanted)
    if shared == 0:
        return 0.0
    precision, recall = shared / len(predicted), shared / len(wanted)
    return 2 * precision * recall / (precision + recall)


def _precision_or_recall(which):
    def score(prediction, reference):
        predicted, wanted = prediction.lower().split(), reference.lower().split()
        if not predicted or not wanted:
            return 0.0
        shared = sum((Counter(predicted) & Counter(wanted)).values())
        return shared / len(predicted if which == "precision" else wanted)

    return score


register(
    Exercise(
        name="token_f1",
        cases=lambda: [
            ("Card lost while travelling", "lost card abroad"),
            ("the the the card", "the card"),
            ("Top up failed", "top up failed"),
            ("refund", "exchange rate question"),
            ("", "lost card"),
            ("card card", "card card card lost"),
        ],
        reference=_token_f1,
        success="Word overlap rewards the right words in any order. It cannot tell whether "
        "the title reads well, which is why the lab also uses a judge.",
        fallback="Lower-case both and split into words. Count the words they share, a "
        "repeated word counting only as often as it appears in both. Precision is shared / "
        "predicted words, recall is shared / reference words, F1 = 2PR / (P + R). Return 0.0 "
        "when nothing is shared.",
        mistakes={
            "Capitals are making words differ. Lower-case both texts first.": (
                lambda p, r: _token_f1(p, r, words=lambda s: s.split())
            ),
            "A repeated word is being counted every time it appears in the prediction. Count "
            "it only as often as it appears in both texts.": lambda p, r: _token_f1(
                p, r, overlap=lambda a, b: sum(w in b for w in a)
            ),
            "Repeats are being ignored altogether. A word that appears twice in both texts "
            "counts twice.": lambda p, r: _token_f1(
                p, r, overlap=lambda a, b: len(set(a) & set(b))
            ),
            "That is precision. F1 combines it with recall: 2PR / (P + R).": (
                _precision_or_recall("precision")
            ),
            "That is recall. F1 combines it with precision: 2PR / (P + R).": (
                _precision_or_recall("recall")
            ),
        },
    )
)
