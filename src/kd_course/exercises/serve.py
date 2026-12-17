"""Module 7 exercises: making the student small and fast, and knowing when to ask the teacher."""

from __future__ import annotations

import math

from kd_course.exercises._core import Exercise, register


def _weights() -> list[tuple]:
    import torch

    generator = torch.Generator().manual_seed(2)
    small = torch.tensor([-1.0, -0.4, 0.0, 0.3, 0.9, 2.0], dtype=torch.float64)
    matrix = torch.randn(4, 5, generator=generator, dtype=torch.float64) * 0.7 + 0.2
    return [(small, 2), (small, 4), (matrix, 3), (matrix, 8)]


def _quantize(values, bits, steps=lambda bits: 2**bits - 1, rounding=None, offset=True):
    import torch

    rounding = rounding or torch.round
    low, high = values.min(), values.max()
    size = (high - low) / steps(bits)
    if offset:
        return low + rounding((values - low) / size) * size
    return rounding(values / size) * size


def _floor(x):
    import torch

    return torch.floor(x)


register(
    Exercise(
        name="quantize",
        cases=_weights,
        reference=_quantize,
        success="Every weight now sits on one of 2^bits evenly spaced values between the "
        "smallest and the largest.",
        fallback="Spread 2^bits values evenly from the smallest weight to the largest: the "
        "gap between them is (high - low) / (2^bits - 1). Move each weight to the nearest: "
        "low + round((v - low) / gap) * gap.",
        mistakes={
            "With b bits there are 2^b values, so 2^b - 1 gaps between them. You divided the "
            "range into 2^b gaps.": lambda v, bits: _quantize(v, bits, steps=lambda b: 2**b),
            "You rounded down. Move each weight to the nearest value: use `torch.round`, not "
            "floor.": lambda v, bits: _quantize(v, bits, rounding=_floor),
            "You rounded to whole numbers. The allowed values depend on the weights' own "
            "range and on the number of bits.": lambda v, bits: v.round(),
            "The grid does not start at the smallest weight. Subtract `low` before dividing by "
            "the gap, and add it back after.": lambda v, bits: _quantize(v, bits, offset=False),
            "You returned the position on the grid, not the value. Multiply by the gap and "
            "add `low` to get back to a weight.": lambda v, bits: (
                (v - v.min()) / ((v.max() - v.min()) / (2**bits - 1))
            ).round(),
        },
    )
)


def _cascade(confidences, student_right, teacher_right, threshold, send=lambda c, t: c < t):
    sent = [send(c, threshold) for c in confidences]
    right = [
        teacher if to_teacher else student
        for to_teacher, student, teacher in zip(sent, student_right, teacher_right, strict=True)
    ]
    n = len(confidences)
    return sum(sent) / n, sum(right) / n


_CONFIDENCE = [0.99, 0.95, 0.80, 0.80, 0.60, 0.55, 0.40, 0.90]
_STUDENT = [True, True, True, False, False, True, False, True]
_TEACHER = [True, True, False, True, True, True, True, True]


def _student_only_accuracy(confidences, student_right, teacher_right, threshold):
    sent = [c < threshold for c in confidences]
    kept = [s for to_teacher, s in zip(sent, student_right, strict=True) if not to_teacher]
    return sum(sent) / len(sent), (sum(kept) / len(kept) if kept else 0.0)


register(
    Exercise(
        name="cascade",
        cases=lambda: [(_CONFIDENCE, _STUDENT, _TEACHER, t) for t in (0.0, 0.5, 0.8, 0.93, 1.01)],
        reference=_cascade,
        success="At threshold 0 the student answers everything; raising it buys accuracy with "
        "teacher calls.",
        fallback="A message goes to the teacher when the student's confidence is below the "
        "threshold. Return (share sent to the teacher, share answered correctly by whichever "
        "model answered).",
        mistakes={
            "The routing is backwards: the confident messages are going to the teacher. Send "
            "the ones the student is unsure of.": lambda c, s, t, th: _cascade(
                c, s, t, th, send=lambda a, b: a >= b
            ),
            "A message exactly at the threshold should stay with the student. Send only those "
            "strictly below it.": lambda c, s, t, th: _cascade(
                c, s, t, th, send=lambda a, b: a <= b
            ),
            "The accuracy covers only the messages the student kept. Count every message, "
            "using the teacher's result for the ones sent on.": _student_only_accuracy,
            "The first value should be a share between 0 and 1, not a count.": (
                lambda c, s, t, th: (
                    _cascade(c, s, t, th)[0] * len(c),
                    _cascade(c, s, t, th)[1],
                )
            ),
            "The two results are in the wrong order. Return (share sent, accuracy).": (
                lambda c, s, t, th: _cascade(c, s, t, th)[::-1]
            ),
        },
    )
)


def _p95(latencies, index=lambda n: math.ceil(0.95 * n) - 1, ordered=True):
    values = sorted(latencies) if ordered else list(latencies)
    return values[index(len(values))]


_TIMES = [0.031, 0.012, 0.015, 0.250, 0.013, 0.014, 0.018, 0.011, 0.016, 0.019] * 2

register(
    Exercise(
        name="p95",
        cases=lambda: [
            (_TIMES,),
            ([0.5, 0.1, 0.3],),
            ([float(i) for i in range(100, 0, -1)],),
            ([0.2],),
            ([0.011 * i for i in range(1, 41)][::-1],),
        ],
        reference=_p95,
        success="Nineteen requests in twenty were at least this fast. One slow request barely "
        "moves the mean, but it is what a user remembers.",
        fallback="Sort the times, then take the one at position ceil(0.95 * n) - 1, counting "
        "from 0.",
        mistakes={
            "That is the mean. The 95th percentile is a single value from the sorted "
            "list.": lambda times: sum(times) / len(times),
            "That is the slowest request, the 100th percentile.": lambda times: max(times),
            "That is the median, the 50th percentile.": lambda times: sorted(times)[
                math.ceil(0.5 * len(times)) - 1
            ],
            "The list was not sorted first, so the position means nothing.": (
                lambda times: _p95(times, ordered=False)
            ),
            "You are one position too far along. Counting from 0, the position is "
            "ceil(0.95 * n) - 1.": lambda times: _p95(
                times, index=lambda n: min(math.ceil(0.95 * n), n - 1)
            ),
            "You sorted from slowest to fastest. Sort ascending, so the 95th percentile is "
            "near the end.": lambda times: sorted(times, reverse=True)[
                math.ceil(0.95 * len(times)) - 1
            ],
        },
    )
)
