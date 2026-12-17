"""Worked answers for labs/06_generative/00_exercises.ipynb.

Try each exercise yourself first: the check in the notebook tells you what is wrong.
"""

from collections import Counter

import torch


def top_k_targets(logits, k):
    """The k most likely token ids per row, and their rescaled probabilities."""
    probabilities = torch.softmax(logits, dim=-1)
    top = probabilities.topk(k, dim=-1)
    return top.indices, top.values / top.values.sum(dim=-1, keepdim=True)


def masked_mean(loss, mask):
    """The average of `loss` where `mask` is 1."""
    return (loss * mask).sum() / mask.sum()


def token_f1(prediction, reference):
    """Word-overlap F1 between two texts, from 0 to 1."""
    predicted = prediction.lower().split()
    wanted = reference.lower().split()
    if not predicted or not wanted:
        return 0.0
    shared = sum((Counter(predicted) & Counter(wanted)).values())
    if shared == 0:
        return 0.0
    precision = shared / len(predicted)
    recall = shared / len(wanted)
    return 2 * precision * recall / (precision + recall)
