"""Worked answers for labs/03_white_box/00_exercises.ipynb.

Try each exercise yourself first: the check in the notebook tells you what is wrong.
"""

import torch
import torch.nn.functional as F  # noqa: N812


def soften(logits, temperature):
    """Probabilities at a temperature: divide the logits, then softmax over the classes."""
    return torch.softmax(logits / temperature, dim=-1)


def kl_divergence(teacher_probs, student_log_probs):
    """How far the student is from the teacher, averaged over the examples."""
    per_example = (teacher_probs * (teacher_probs.log() - student_log_probs)).sum(dim=-1)
    return per_example.mean()


def kd_loss(student_logits, teacher_logits, labels, temperature, alpha):
    """alpha * T^2 * (match the softened teacher) + (1 - alpha) * (match the labels)."""
    teacher_probs = soften(teacher_logits, temperature)
    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
    teacher_term = kl_divergence(teacher_probs, student_log_probs) * temperature**2
    label_term = F.cross_entropy(student_logits, labels)
    return alpha * teacher_term + (1 - alpha) * label_term
