"""Module 9 exercises: embeddings, and teaching a small model to arrange texts like a big one."""

from __future__ import annotations

from kd_course.exercises._core import Exercise, register


def _vectors() -> list[tuple]:
    import torch

    generator = torch.Generator().manual_seed(6)
    a = torch.randn(4, 5, generator=generator, dtype=torch.float64) * 3
    b = torch.tensor([[3.0, 4.0], [0.0, 2.0], [-1.0, 2.0]], dtype=torch.float64)
    return [(a,), (b,)]


register(
    Exercise(
        name="normalize_rows",
        cases=_vectors,
        reference=lambda v: v / v.norm(dim=-1, keepdim=True),
        success="With every vector at length 1, a dot product is the cosine similarity.",
        fallback="Divide each row by its own length: the square root of the sum of its "
        "squares, `v.norm(dim=-1, keepdim=True)`.",
        mistakes={
            "You divided by the sum of each row. Length is the square root of the sum of "
            "squares.": lambda v: v / v.sum(dim=-1, keepdim=True),
            "You divided by the squared length. Take the square root.": (
                lambda v: v / (v**2).sum(dim=-1, keepdim=True)
            ),
            "You scaled each column. Each row is one text's vector: use `dim=-1`.": (
                lambda v: v / v.norm(dim=0, keepdim=True)
            ),
            "You divided everything by one number, the length of the whole matrix. Each row "
            "has its own length.": lambda v: v / v.norm(),
            "You divided by the largest value in each row. Use the row's length.": (
                lambda v: v / v.abs().max(dim=-1, keepdim=True).values
            ),
        },
    )
)


def _pairs() -> list[tuple]:
    """(student, teacher) with unit rows; the teacher has more dimensions than the student."""
    import torch

    generator = torch.Generator().manual_seed(8)

    def unit(n, d):
        v = torch.randn(n, d, generator=generator, dtype=torch.float64)
        return v / v.norm(dim=-1, keepdim=True)

    return [(unit(4, 3), unit(4, 7)), (unit(6, 5), unit(6, 12)), (unit(2, 2), unit(2, 4))]


def _matching(student, teacher, off_diagonal=True, reduce="mean", power=2):
    import torch

    difference = student @ student.T - teacher @ teacher.T
    if off_diagonal:
        difference = difference[~torch.eye(len(student), dtype=torch.bool)]
    difference = difference.abs() ** power
    return difference.mean() if reduce == "mean" else difference.sum()


register(
    Exercise(
        name="similarity_matching_loss",
        cases=_pairs,
        reference=_matching,
        success="Only similarities between texts are compared, so the two models can use "
        "different numbers of dimensions.",
        fallback="Work out each model's similarity for every pair of texts (`x @ x.T`). Take "
        "the difference, leave out the diagonal, square what is left and average it.",
        mistakes={
            "Each text's similarity with itself is included. It is always 1 for both models, "
            "so it waters the loss down. Leave out the diagonal.": lambda s, t: _matching(
                s, t, off_diagonal=False
            ),
            "That is the total. Average over the pairs, so the loss does not grow with the "
            "batch size.": lambda s, t: _matching(s, t, reduce="sum"),
            "You used the absolute difference. Square the differences.": (
                lambda s, t: _matching(s, t, power=1)
            ),
            "You compared the similarities in the wrong shape: the student's similarity for a "
            "pair must be compared with the teacher's for the same pair.": lambda s, t: (
                (s @ s.T - (t @ t.T).flip(0))[~__import__("torch").eye(len(s), dtype=bool)] ** 2
            ).mean(),
        },
    )
)


def _search_cases() -> list[tuple]:
    import torch

    generator = torch.Generator().manual_seed(9)

    def unit(n, d):
        v = torch.randn(n, d, generator=generator, dtype=torch.float64)
        return v / v.norm(dim=-1, keepdim=True)

    corpus = unit(12, 6)
    return [(unit(3, 6), corpus, 4), (unit(2, 6), corpus, 1), (corpus[:5], corpus, 3)]


def _top(queries, corpus, k, largest=True):
    return (queries @ corpus.T).topk(k, dim=-1, largest=largest).indices


register(
    Exercise(
        name="top_neighbours",
        cases=_search_cases,
        reference=_top,
        success="This compares every query with every stored text. It is exact, and it is "
        "what an index such as HNSW approximates to go faster.",
        fallback="`queries @ corpus.T` gives every similarity. Take the positions of the k "
        "largest in each row with `.topk(k, dim=-1).indices`.",
        mistakes={
            "Those are the least similar texts. Take the k largest similarities.": (
                lambda q, c, k: _top(q, c, k, largest=False)
            ),
            "You returned the similarities. Return the positions of the texts in the corpus "
            "(`.indices`).": lambda q, c, k: (q @ c.T).topk(k, dim=-1).values,
            "The nearest text should come first. Yours are in the reverse order.": (
                lambda q, c, k: _top(q, c, k).flip(-1)
            ),
            "You sorted the positions. Keep them in order of similarity, nearest "
            "first.": lambda q, c, k: _top(q, c, k).sort(dim=-1).values,
        },
    )
)


def _precision(found_labels, query_label):
    return sum(label == query_label for label in found_labels) / len(found_labels)


register(
    Exercise(
        name="precision_at_k",
        cases=lambda: [
            ([3, 3, 1, 3, 0], 3),
            ([2, 2, 2], 2),
            ([1, 0, 4, 4], 2),
            ([1, 3, 3], 3),
            ([0, 0, 1, 0], 0),
            ([5, 1, 5, 5, 1, 1, 1, 5, 5, 5], 5),
        ],
        reference=_precision,
        success="Of the results shown, the share that are the kind of thing the user asked about.",
        fallback="Count the results whose label equals the query's label, and divide by the "
        "number of results.",
        mistakes={
            "That is the number of relevant results. Divide by how many results there "
            "are.": lambda found, query: sum(label == query for label in found),
            "That only says whether the first result is relevant. Use all k results.": (
                lambda found, query: float(found[0] == query)
            ),
            "That says whether any result is relevant. Precision is the share that "
            "are.": lambda found, query: float(any(label == query for label in found)),
            "That is the share that are not relevant. Count the ones that match.": (
                lambda found, query: 1 - _precision(found, query)
            ),
            "Return a share between 0 and 1, not a percentage.": (
                lambda found, query: 100 * _precision(found, query)
            ),
        },
    )
)
