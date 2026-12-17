"""Worked answers for labs/08_vision/00_exercises.ipynb.

Try each exercise yourself first: the check in the notebook tells you what is wrong.
"""

import torch


def patch_grid(image_size, patch_size):
    """(number of patches, number of tokens)."""
    per_side = image_size // patch_size
    patches = per_side * per_side
    return patches, patches + 1


def class_prompts(label_names, template):
    """One sentence per class name, made from the template."""
    return [template.format(name.replace("_", " ")) for name in label_names]


def zero_shot_probabilities(image_embeddings, text_embeddings, scale):
    """For each image, a probability for each class."""
    images = image_embeddings / image_embeddings.norm(dim=-1, keepdim=True)
    texts = text_embeddings / text_embeddings.norm(dim=-1, keepdim=True)
    similarity = images @ texts.T
    return torch.softmax(scale * similarity, dim=-1)
