"""Worked answers for labs/02_baselines/00_exercises.ipynb.

Try each exercise yourself first: the check in the notebook tells you what is wrong.
"""

import numpy as np


def accuracy(y_true, y_pred):
    """Share of predictions that equal the true label. None counts as wrong."""
    right = sum(truth == guess for truth, guess in zip(y_true, y_pred))
    return right / len(y_true)


def macro_f1(y_true, y_pred, n_classes):
    """The plain average of per-class F1."""
    total = 0.0
    for c in range(n_classes):
        true_positive = sum(t == c and p == c for t, p in zip(y_true, y_pred))
        predicted = sum(p == c for p in y_pred)
        actual = sum(t == c for t in y_true)
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / actual if actual else 0.0
        if precision + recall:
            total += 2 * precision * recall / (precision + recall)
    return total / n_classes


def gap_closed(baseline, distilled, teacher):
    """Share of the baseline-to-teacher gap the student covered, or None."""
    if teacher <= baseline:
        return None
    return (distilled - baseline) / (teacher - baseline)


def bootstrap_interval(correct, n_resamples, rng):
    """A 95% interval for the mean of `correct`, as (lower, upper)."""
    values = np.asarray(correct, dtype=float)
    n = len(values)
    scores = [values[rng.integers(0, n, size=n)].mean() for _ in range(n_resamples)]
    return np.percentile(scores, 2.5), np.percentile(scores, 97.5)
