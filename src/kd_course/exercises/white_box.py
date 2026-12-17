"""Checks for the functions students write in the exercise notebooks.

Each check runs the student's function on small fixed inputs and prints one line:
that it is correct, that it is not written yet, or what the likely mistake is.
It returns True or False and never raises, so "Run All" always reaches the end.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

NOT_WRITTEN = "Not written yet: replace the `raise NotImplementedError` line with your code."


def _report(ok: bool, message: str) -> bool:
    if message == NOT_WRITTEN:
        print(message)
    else:
        print(("Correct. " if ok else "Not yet. ") + message)
    return ok


def _call(function: Callable, *args: Any, **kwargs: Any) -> tuple[Any, str | None]:
    """The function's result, or a message saying why there is none."""
    try:
        return function(*args, **kwargs), None
    except NotImplementedError:
        return None, NOT_WRITTEN
    except Exception as error:  # noqa: BLE001 - a student's code can fail in any way
        return None, f"Your function stopped with {type(error).__name__}: {error}"


def _as_tensor(value: Any, like: Any) -> tuple[Any, str | None]:
    import torch

    if value is None:
        return None, "Your function returned nothing. Did you forget `return`?"
    if not isinstance(value, torch.Tensor):
        return None, f"Return a tensor. Your function returned a {type(value).__name__}."
    if like is not None and value.shape != like.shape:
        return None, (
            f"The result has shape {tuple(value.shape)}; it should be {tuple(like.shape)}."
        )
    if not torch.isfinite(value).all():
        return None, "The result has NaN or infinite values in it."
    return value.detach().double(), None


def _same(a: Any, b: Any) -> bool:
    import torch

    return a.shape == b.shape and bool(torch.allclose(a, b, atol=1e-5, rtol=1e-4))


def _first_match(result_per_case: list[Any], mistakes: dict[str, list[Any]]) -> str | None:
    """The hint for the known mistake that reproduces the student's result on every case."""
    for hint, expected in mistakes.items():
        if all(_same(got, want) for got, want in zip(result_per_case, expected, strict=True)):
            return hint
    return None


def _logit_cases() -> list[Any]:
    import torch

    generator = torch.Generator().manual_seed(7)
    return [
        torch.tensor([[2.0, 1.0, 0.1], [0.5, 2.5, -1.0]], dtype=torch.float64),
        torch.randn(4, 5, generator=generator, dtype=torch.float64) * 3,
    ]


def check_soften(soften: Callable) -> bool:
    """Exercise 1: `soften(logits, temperature)` gives probabilities at a temperature."""
    import torch

    cases = [(logits, t) for logits in _logit_cases() for t in (1.0, 4.0)]
    results = []
    for logits, t in cases:
        value, problem = _call(soften, logits.clone(), t)
        if problem is None:
            value, problem = _as_tensor(value, like=logits)
        if problem:
            return _report(False, problem)
        results.append(value)

    correct = [torch.softmax(logits / t, dim=-1) for logits, t in cases]
    if all(_same(got, want) for got, want in zip(results, correct, strict=True)):
        return _report(True, "Higher temperatures give a flatter distribution, in the same order.")

    hint = _first_match(
        results,
        {
            "The temperature has no effect. Divide the logits by the temperature before softmax.": [
                torch.softmax(logits, dim=-1) for logits, _ in cases
            ],
            "You multiplied by the temperature. Divide by it: a higher temperature should "
            "flatten the distribution, not sharpen it.": [
                torch.softmax(logits * t, dim=-1) for logits, t in cases
            ],
            "The softmax runs over the wrong dimension. Each row is one example, so use the "
            "last dimension (`dim=-1`).": [torch.softmax(logits / t, dim=0) for logits, t in cases],
            "You divided after the softmax. Divide the logits first, then apply softmax.": [
                torch.softmax(logits, dim=-1) / t for logits, t in cases
            ],
            "You returned log-probabilities. Return probabilities (`softmax`, not "
            "`log_softmax`).": [torch.log_softmax(logits / t, dim=-1) for logits, t in cases],
            "You returned the scaled logits. Apply softmax to turn them into probabilities.": [
                logits / t for logits, t in cases
            ],
        },
    )
    if hint:
        return _report(False, hint)
    sums = results[0].sum(dim=-1)
    if not torch.allclose(sums, torch.ones_like(sums), atol=1e-5):
        return _report(False, "Each row should be probabilities that add up to 1.")
    return _report(
        False,
        "The rows add up to 1 but the values are off. For logits [2.0, 1.0, 0.1] at "
        "temperature 4 the answer is about [0.42, 0.33, 0.26].",
    )


def _distribution_cases() -> list[tuple[Any, Any]]:
    """Pairs of (teacher probabilities, student log-probabilities)."""
    import torch

    teacher_logits, student_logits = _logit_cases(), [x.flip(-1) * 0.7 for x in _logit_cases()]
    return [
        (torch.softmax(t, dim=-1), torch.log_softmax(s, dim=-1))
        for t, s in zip(teacher_logits, student_logits, strict=True)
    ]


def _kl(teacher_probs: Any, student_log_probs: Any) -> Any:
    return (teacher_probs * (teacher_probs.log() - student_log_probs)).sum(dim=-1).mean()


def check_kl(kl_divergence: Callable) -> bool:
    """Exercise 2: `kl_divergence(teacher_probs, student_log_probs)`, averaged over examples."""
    import torch

    cases = _distribution_cases()
    results = []
    for teacher_probs, student_log_probs in cases:
        value, problem = _call(kl_divergence, teacher_probs.clone(), student_log_probs.clone())
        if problem is None:
            value, problem = _as_tensor(value, like=None)
        if problem:
            return _report(False, problem)
        if value.numel() != 1:
            return _report(
                False,
                f"Return one number. Yours has shape {tuple(value.shape)}: add up over the "
                "classes, then average over the examples.",
            )
        results.append(value.reshape(()))

    if all(_same(got, _kl(p, q)) for got, (p, q) in zip(results, cases, strict=True)):
        return _report(True, "It is zero only when the student matches the teacher exactly.")

    identical = cases[0][0]
    at_match, _ = _call(kl_divergence, identical.clone(), identical.log())
    hint = _first_match(
        results,
        {
            "The direction is reversed. Weight each term by the teacher's probability, not the "
            "student's: sum of teacher * (log teacher - log student).": [
                (q.exp() * (q - p.log())).sum(dim=-1).mean() for p, q in cases
            ],
            "That is cross-entropy. Subtract the student's log-probability from the teacher's: "
            "teacher * (log teacher - log student).": [
                -(p * q).sum(dim=-1).mean() for p, q in cases
            ],
            "You added up over the examples. Average over them instead, so the loss does not "
            "grow with the batch size.": [(p * (p.log() - q)).sum() for p, q in cases],
            "You averaged over every number. Add up over the classes first, then average over "
            "the examples.": [(p * (p.log() - q)).mean() for p, q in cases],
            "The sign is flipped. It should be log teacher minus log student.": [
                -_kl(p, q) for p, q in cases
            ],
            "The second argument is already log-probabilities. Do not take its log again, and "
            "do not exponentiate the difference.": [
                (p * (p.log() - q.exp())).sum(dim=-1).mean() for p, q in cases
            ],
        },
    )
    if hint:
        return _report(False, hint)
    if isinstance(at_match, torch.Tensor) and at_match.numel() == 1 and abs(float(at_match)) > 1e-6:
        return _report(
            False,
            "When the student equals the teacher the answer should be 0; yours is "
            f"{float(at_match):.4f}.",
        )
    return _report(
        False,
        "The value is off. It should be the sum over classes of "
        "teacher * (log teacher - log student), averaged over the examples.",
    )


def _reference_kd_loss(student_logits, teacher_logits, labels, temperature, alpha):
    import torch
    import torch.nn.functional as F  # noqa: N812

    soft = _kl(
        torch.softmax(teacher_logits / temperature, dim=-1),
        torch.log_softmax(student_logits / temperature, dim=-1),
    )
    hard = F.cross_entropy(student_logits, labels)
    return alpha * temperature**2 * soft + (1 - alpha) * hard


def check_kd_loss(kd_loss: Callable) -> bool:
    """Exercise 3: `kd_loss(student_logits, teacher_logits, labels, temperature, alpha)`."""
    import torch
    import torch.nn.functional as F  # noqa: N812

    teachers = _logit_cases()
    students = [x.flip(-1) * 0.7 for x in teachers]
    labels = [torch.tensor([0, 1]), torch.tensor([3, 0, 4, 1])]
    cases = [
        (s, t, y, temperature, alpha)
        for s, t, y in zip(students, teachers, labels, strict=True)
        for temperature, alpha in [(1.0, 0.5), (4.0, 0.5), (2.0, 0.9), (3.0, 0.0), (3.0, 1.0)]
    ]
    results = []
    for s, t, y, temperature, alpha in cases:
        value, problem = _call(kd_loss, s.clone(), t.clone(), y.clone(), temperature, alpha)
        if problem is None:
            value, problem = _as_tensor(value, like=None)
        if problem:
            return _report(False, problem)
        if value.numel() != 1:
            return _report(False, f"Return one number. Yours has shape {tuple(value.shape)}.")
        results.append(value.reshape(()))

    def variant(soft_scale=lambda t: t**2, soft_temp=True, hard_temp=False, weights=None):
        values = []
        for s, t, y, temperature, alpha in cases:
            divide = temperature if soft_temp else 1.0
            soft = _kl(
                torch.softmax(t / temperature, dim=-1), torch.log_softmax(s / divide, dim=-1)
            )
            hard = F.cross_entropy(s / temperature if hard_temp else s, y)
            a, b = weights(alpha) if weights else (alpha, 1 - alpha)
            values.append(a * soft_scale(temperature) * soft + b * hard)
        return values

    if all(_same(got, want) for got, want in zip(results, variant(), strict=True)):
        return _report(
            True,
            "alpha weights the teacher term, and T squared keeps it comparable with the label "
            "term.",
        )

    hint = _first_match(
        results,
        {
            "The teacher term is missing the T squared factor. Softening shrinks its gradients "
            "by about 1/T^2; multiply by `temperature**2` to put them back.": variant(
                soft_scale=lambda t: 1.0
            ),
            "You multiplied the teacher term by T, not T squared.": variant(soft_scale=lambda t: t),
            "alpha is on the wrong term. alpha weights the teacher term and (1 - alpha) the "
            "label term.": variant(weights=lambda a: (1 - a, a)),
            "The two terms are added without weights. Use alpha for the teacher term and "
            "(1 - alpha) for the label term.": variant(weights=lambda a: (1.0, 1.0)),
            "The label term uses softened logits. Soften only for the teacher term; the label "
            "term uses the student's logits as they are.": variant(hard_temp=True),
            "The student is not softened in the teacher term. Divide the student's logits by "
            "the temperature too, so both distributions are at the same temperature.": variant(
                soft_temp=False
            ),
            "The T squared factor multiplies the whole loss. It belongs to the teacher term "
            "only.": [
                temperature**2
                * (
                    alpha
                    * _kl(
                        torch.softmax(t / temperature, dim=-1),
                        torch.log_softmax(s / temperature, dim=-1),
                    )
                    + (1 - alpha) * F.cross_entropy(s, y)
                )
                for s, t, y, temperature, alpha in cases
            ],
        },
    )
    if hint:
        return _report(False, hint)

    by_alpha = {alpha: i for i, (*_, alpha) in enumerate(cases)}
    if 0.0 in by_alpha and not _same(results[by_alpha[0.0]], variant()[by_alpha[0.0]]):
        return _report(
            False,
            "With alpha = 0 the loss should be plain cross-entropy with the labels, and yours "
            "is not. Check the label term.",
        )
    return _report(
        False,
        "The label term is right, so look at the teacher term: KL between the softened "
        "teacher and the softened student, times T squared, times alpha.",
    )
