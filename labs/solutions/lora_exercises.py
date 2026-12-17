"""Worked answers for labs/05_lora/00_exercises.ipynb.

Try each exercise yourself first: the check in the notebook tells you what is wrong.
"""


def lora_forward(x, weight, lora_a, lora_b, alpha):
    """The layer's output with the LoRA correction added."""
    rank = lora_a.shape[0]
    frozen = x @ weight.T
    correction = x @ lora_a.T @ lora_b.T
    return frozen + (alpha / rank) * correction


def merged_weight(weight, lora_a, lora_b, alpha):
    """W with the LoRA update folded in."""
    rank = lora_a.shape[0]
    return weight + (alpha / rank) * (lora_b @ lora_a)


def lora_parameter_count(d_in, d_out, rank):
    """How many numbers LoRA trains for one layer."""
    return rank * d_in + d_out * rank
