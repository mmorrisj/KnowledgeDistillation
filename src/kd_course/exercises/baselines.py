"""Module 2 exercises: scores, and how far to trust them."""

from __future__ import annotations

from collections.abc import Callable

from kd_course.exercises._core import Exercise, register

# (true labels, predictions). None is a reply that could not be read as a label.
_SCORING_CASES = [
    ([0, 0, 0, 0, 1, 1, 2, 2], [0, 0, 0, 1, 1, None, 2, 0]),
    ([0, 1, 2, 3], [0, 1, 2, 3]),
    ([0, 0, 0, 0, 0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
    ([2, 2, 1], [None, None, None]),
]


def _accuracy(y_true, y_pred):
    return sum(t == p for t, p in zip(y_true, y_pred, strict=True)) / len(y_true)


def _unanswered_dropped(y_true, y_pred):
    pairs = [(t, p) for t, p in zip(y_true, y_pred, strict=True) if p is not None]
    return sum(t == p for t, p in pairs) / len(pairs) if pairs else 0.0


register(
    Exercise(
        name="accuracy",
        cases=lambda: [(t, p) for t, p in _SCORING_CASES],
        reference=_accuracy,
        success="A reply you could not read is a wrong answer, not a missing one.",
        fallback="Count the predictions that equal the true label and divide by how many "
        "examples there are.",
        mistakes={
            "You left the unreadable replies (None) out of the total. They count as wrong: "
            "divide by every example.": _unanswered_dropped,
            "That is the number right. Divide by the number of examples to get a "
            "share.": lambda t, p: sum(a == b for a, b in zip(t, p, strict=True)),
            "Return a share between 0 and 1, not a percentage.": lambda t, p: 100 * _accuracy(t, p),
            "That is the share wrong. Count the ones that match.": lambda t, p: 1 - _accuracy(t, p),
        },
    )
)


def _per_class(y_true, y_pred, n_classes):
    scores, support = [], []
    for c in range(n_classes):
        true_positive = sum(t == c and p == c for t, p in zip(y_true, y_pred, strict=True))
        predicted = sum(p == c for p in y_pred)
        actual = sum(t == c for t in y_true)
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / actual if actual else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        scores.append((precision, recall, f1))
        support.append(actual)
    return scores, support


def _macro_f1(y_true, y_pred, n_classes):
    scores, _ = _per_class(y_true, y_pred, n_classes)
    return sum(f1 for _, _, f1 in scores) / n_classes


def _weighted_f1(y_true, y_pred, n_classes):
    scores, support = _per_class(y_true, y_pred, n_classes)
    return sum(f1 * n for (_, _, f1), n in zip(scores, support, strict=True)) / len(y_true)


def _present_only(y_true, y_pred, n_classes):
    scores, support = _per_class(y_true, y_pred, n_classes)
    present = [f1 for (_, _, f1), n in zip(scores, support, strict=True) if n]
    return sum(present) / len(present)


register(
    Exercise(
        name="macro_f1",
        cases=lambda: [
            *[(t, p, n) for (t, p), n in zip(_SCORING_CASES, [3, 4, 2, 4], strict=True)],
            # Class 2 exists but has no examples here: it still counts, with a score of 0.
            ([0, 0, 1, 1], [0, 0, 1, 0], 3),
        ],
        reference=_macro_f1,
        success="Every class counts the same, however rare. A model that ignores a rare class "
        "pays for it here and not in accuracy.",
        fallback="For each class work out precision, recall and F1 = 2PR / (P + R), with 0 "
        "when a denominator is 0. Then take the plain average over all `n_classes`.",
        mistakes={
            "That is accuracy. Macro-F1 averages a score per class, so a rare class weighs as "
            "much as a common one.": lambda t, p, n: _accuracy(t, p),
            "You weighted each class by how many examples it has. Macro means the plain "
            "average: every class counts once.": _weighted_f1,
            "You averaged only over classes that appear in the true labels. Divide by "
            "`n_classes`: a class with no examples scores 0.": _present_only,
            "You averaged precision. F1 combines precision and recall: 2PR / (P + R).": (
                lambda t, p, n: sum(s[0] for s in _per_class(t, p, n)[0]) / n
            ),
            "You averaged recall. F1 combines precision and recall: 2PR / (P + R).": (
                lambda t, p, n: sum(s[1] for s in _per_class(t, p, n)[0]) / n
            ),
            "You used the plain average of precision and recall. F1 is their harmonic mean: "
            "2PR / (P + R).": lambda t, p, n: (
                sum((s[0] + s[1]) / 2 for s in _per_class(t, p, n)[0]) / n
            ),
        },
    )
)


def _gap_closed(baseline, distilled, teacher):
    if teacher <= baseline:
        return None
    return (distilled - baseline) / (teacher - baseline)


register(
    Exercise(
        name="gap_closed",
        cases=lambda: [
            (0.70, 0.82, 0.90),
            (0.70, 0.70, 0.90),
            (0.70, 0.93, 0.90),
            (0.70, 0.65, 0.90),
            (0.80, 0.85, 0.80),
            (0.80, 0.85, 0.75),
        ],
        reference=_gap_closed,
        success="1.0 means the student matched the teacher, 0 means distillation did nothing, "
        "and with no gap there is nothing to report.",
        fallback="(distilled - baseline) / (teacher - baseline), or None when the teacher is "
        "no better than the baseline.",
        mistakes={
            "When the teacher is no better than the baseline there is no gap to close: "
            "return None in that case, also when the teacher is worse.": (
                lambda b, d, t: None if t == b else (d - b) / (t - b)
            ),
            "That is the share of the gap still open. Measure from the baseline up to the "
            "student.": lambda b, d, t: None if t <= b else (t - d) / (t - b),
            "You divided by the teacher's score. Divide by the gap, teacher minus "
            "baseline.": lambda b, d, t: None if t <= b else (d - b) / t,
            "That is the student's score as a share of the teacher's. Subtract the baseline "
            "from both first.": lambda b, d, t: None if t <= b else d / t,
            "Return a share, not a percentage.": (
                lambda b, d, t: None if t <= b else 100 * (d - b) / (t - b)
            ),
        },
    )
)


def _bootstrap(correct, n_resamples, rng, size=None, replace=True, low=2.5, high=97.5):
    import numpy as np

    values = np.asarray(correct, dtype=float)
    size = len(values) if size is None else size
    means = [
        values[rng.choice(len(values), size=size, replace=replace)].mean()
        for _ in range(n_resamples)
    ]
    return float(np.percentile(means, low)), float(np.percentile(means, high))


def _judge_bootstrap(function: Callable) -> tuple[bool, str]:
    """A bootstrap interval is random, so judge its properties, not its exact values."""
    import numpy as np

    def interval(n: int, seed: int):
        correct = [1] * int(0.8 * n) + [0] * (n - int(0.8 * n))
        return function(correct, 1000, np.random.default_rng(seed))

    result = interval(400, 0)
    if result is None:
        return False, "Your function returned nothing. Did you forget `return`?"
    try:
        low, high = (float(x) for x in result)
    except (TypeError, ValueError):
        return False, "Return two numbers: the lower and upper end of the interval."
    if low > high:
        return False, "The lower end is above the upper end. Return (lower, upper)."
    width = high - low
    # In theory about 2 * 1.96 * sqrt(0.8 * 0.2 / 400) = 0.078.
    if width < 1e-9:
        return False, (
            "Every resample gave the same score. Draw with replacement, so some examples "
            "appear twice and some not at all."
        )
    if not low <= 0.8 <= high:
        return False, (
            f"The interval ({low:.3f}, {high:.3f}) does not contain the score itself, 0.800. "
            "Each resample's score is the mean of the resampled values."
        )
    if width > 0.115:
        return False, (
            f"The interval is {width:.3f} wide; about 0.08 is right for 400 examples. Use the "
            "2.5th and 97.5th percentiles, and make each resample as large as the test set."
        )
    if width < 0.055:
        return False, (
            f"The interval is {width:.3f} wide; about 0.08 is right for 400 examples. Each "
            "resample should hold as many examples as the test set, no more."
        )
    low_big, high_big = (float(x) for x in interval(1600, 1))
    if not 0.4 < (high_big - low_big) / width < 0.62:
        return False, (
            "With four times the examples the interval should be about half as wide. Each "
            "resample should be as large as the data you were given."
        )
    return True, "Four times the test set gives an interval about half as wide."


register(
    Exercise(
        name="bootstrap_interval",
        cases=list,
        reference=_bootstrap,
        judge=_judge_bootstrap,
        success="",
        fallback="",
        mistakes={
            "Every resample gave the same score": lambda c, n, rng: _bootstrap(
                c, n, rng, replace=False
            ),
            "Use the 2.5th and 97.5th percentiles": lambda c, n, rng: _bootstrap(
                c, n, rng, low=0, high=100
            ),
            "about 0.08 is right for 400 examples. Use the": lambda c, n, rng: _bootstrap(
                c, n, rng, size=len(c) // 4
            ),
            "no more": lambda c, n, rng: _bootstrap(c, n, rng, size=len(c) * 4),
            "half as wide": lambda c, n, rng: _bootstrap(c, n, rng, size=400),
            "lower end is above": lambda c, n, rng: _bootstrap(c, n, rng)[::-1],
            "does not contain the score": lambda c, n, rng: tuple(
                x + 0.1 for x in _bootstrap(c, n, rng)
            ),
        },
    )
)
