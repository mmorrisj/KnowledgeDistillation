"""Worked answers for labs/07_serve/00_exercises.ipynb.

Try each exercise yourself first: the check in the notebook tells you what is wrong.
"""

import math

import torch


def quantize(values, bits):
    """Each value moved to the nearest of 2**bits evenly spaced values."""
    low, high = values.min(), values.max()
    gap = (high - low) / (2**bits - 1)
    return low + torch.round((values - low) / gap) * gap


def p95(latencies):
    """The 95th percentile of the times, by the nearest-rank rule."""
    ordered = sorted(latencies)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def cascade(confidences, student_right, teacher_right, threshold):
    """(share sent to the teacher, accuracy of the combined system)."""
    sent = 0
    right = 0
    for confidence, student, teacher in zip(confidences, student_right, teacher_right):
        if confidence < threshold:
            sent += 1
            right += teacher
        else:
            right += student
    return sent / len(confidences), right / len(confidences)
