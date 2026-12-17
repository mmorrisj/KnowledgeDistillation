"""Module 5 exercises: LoRA as a few lines of matrix arithmetic."""

from __future__ import annotations

from kd_course.exercises._core import Exercise, register


def _layers() -> list[tuple]:
    """(x, weight, lora_a, lora_b, alpha) for two layer sizes."""
    import torch

    generator = torch.Generator().manual_seed(3)

    def randn(*shape):
        return torch.randn(*shape, generator=generator, dtype=torch.float64)

    cases = []
    for batch, d_in, d_out, rank, alpha in [(3, 6, 4, 2, 16.0), (2, 5, 5, 4, 4.0)]:
        cases.append(
            (randn(batch, d_in), randn(d_out, d_in), randn(rank, d_in), randn(d_out, rank), alpha)
        )
    return cases


def _scale(lora_a, alpha):
    return alpha / lora_a.shape[0]


def _forward(x, weight, lora_a, lora_b, alpha):
    return x @ weight.T + _scale(lora_a, alpha) * (x @ lora_a.T @ lora_b.T)


register(
    Exercise(
        name="lora_forward",
        cases=_layers,
        reference=_forward,
        success="The frozen layer's output, plus a small correction that passes through only "
        "`rank` numbers.",
        fallback="The output is x @ W.T plus (alpha / rank) * x @ A.T @ B.T, where rank is "
        "the number of rows of A.",
        mistakes={
            "The update is not scaled. Multiply it by alpha / rank.": (
                lambda x, w, a, b, alpha: x @ w.T + x @ a.T @ b.T
            ),
            "You scaled by alpha alone. The scale is alpha divided by the rank, the number "
            "of rows of A.": lambda x, w, a, b, alpha: x @ w.T + alpha * (x @ a.T @ b.T),
            "The scale is upside down: alpha / rank, not rank / alpha.": (
                lambda x, w, a, b, alpha: x @ w.T + (a.shape[0] / alpha) * (x @ a.T @ b.T)
            ),
            "The frozen layer's own output is missing. LoRA adds to W x; it does not replace "
            "it.": lambda x, w, a, b, alpha: _scale(a, alpha) * (x @ a.T @ b.T),
            "You scaled the whole output. Only the update is multiplied by alpha / "
            "rank.": lambda x, w, a, b, alpha: _scale(a, alpha) * (x @ w.T + x @ a.T @ b.T),
        },
    )
)


def _merged(weight, lora_a, lora_b, alpha):
    return weight + _scale(lora_a, alpha) * (lora_b @ lora_a)


register(
    Exercise(
        name="merged_weight",
        cases=lambda: [case[1:] for case in _layers()],
        reference=_merged,
        success="One ordinary weight matrix that gives the same outputs, with no adapter left "
        "to carry around.",
        fallback="The merged weight is W + (alpha / rank) * B @ A, the same shape as W.",
        mistakes={
            "The update is not scaled. Use the same alpha / rank as in the forward "
            "pass.": lambda w, a, b, alpha: w + b @ a,
            "You scaled by alpha alone. Divide by the rank too.": (
                lambda w, a, b, alpha: w + alpha * (b @ a)
            ),
            "You returned the update alone. Add it to W.": (
                lambda w, a, b, alpha: _scale(a, alpha) * (b @ a)
            ),
            "The sign is wrong. The update is added to W, not subtracted.": (
                lambda w, a, b, alpha: w - _scale(a, alpha) * (b @ a)
            ),
            "You scaled W as well. Only the update B @ A is multiplied by alpha / "
            "rank.": lambda w, a, b, alpha: _scale(a, alpha) * (w + b @ a),
        },
    )
)

register(
    Exercise(
        name="lora_parameter_count",
        cases=lambda: [(896, 896, 8), (4096, 1024, 16), (10, 3, 2), (7, 7, 1)],
        reference=lambda d_in, d_out, rank: rank * (d_in + d_out),
        success="The count grows with the sum of the layer's two sizes, not their product.",
        fallback="A has rank * d_in numbers and B has d_out * rank. Add the two.",
        mistakes={
            "That is the full layer. LoRA trains only A (rank by d_in) and B (d_out by "
            "rank).": lambda d_in, d_out, rank: d_in * d_out,
            "You multiplied the two sizes. A and B are separate matrices: add their "
            "counts.": lambda d_in, d_out, rank: rank * d_in * d_out,
            "You counted only A. B has d_out * rank numbers as well.": (
                lambda d_in, d_out, rank: rank * d_in
            ),
            "You counted only B. A has rank * d_in numbers as well.": (
                lambda d_in, d_out, rank: rank * d_out
            ),
            "You added the frozen layer's weights. Count only what LoRA trains.": (
                lambda d_in, d_out, rank: d_in * d_out + rank * (d_in + d_out)
            ),
        },
    )
)
