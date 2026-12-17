"""Worked answers for labs/09_embeddings/00_exercises.ipynb.

Try each exercise yourself first: the check in the notebook tells you what is wrong.
"""

import torch


def normalize_rows(vectors):
    """The same vectors, each scaled to length 1."""
    return vectors / vectors.norm(dim=-1, keepdim=True)


def similarity_matching_loss(student, teacher):
    """Mean squared difference between the two models' pairwise similarities."""
    difference = student @ student.T - teacher @ teacher.T
    different_texts = ~torch.eye(len(student), dtype=torch.bool)
    return (difference[different_texts] ** 2).mean()


def top_neighbours(queries, corpus, k):
    """For each query, the corpus positions of its k most similar texts."""
    similarities = queries @ corpus.T
    return similarities.topk(k, dim=-1).indices


def precision_at_k(found_labels, query_label):
    """Share of the results that have the query's label."""
    relevant = sum(label == query_label for label in found_labels)
    return relevant / len(found_labels)
