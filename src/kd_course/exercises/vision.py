"""Module 8 exercises: images as patches, and a teacher that reads class names."""

from __future__ import annotations

from kd_course.exercises._core import Exercise, register

register(
    Exercise(
        name="patch_grid",
        cases=lambda: [(224, 16), (224, 14), (336, 14), (32, 8), (100, 16)],
        reference=lambda image_size, patch_size: (
            (image_size // patch_size) ** 2,
            (image_size // patch_size) ** 2 + 1,
        ),
        success="A 224-pixel image cut into 16-pixel patches is a sequence of 197 tokens, "
        "which a transformer reads like a sentence.",
        fallback="Patches per side is image_size // patch_size. Patches is that squared. "
        "Tokens is patches plus one. Return (patches, tokens).",
        mistakes={
            "That is the number of patches along one side. The image is a square grid: "
            "square it.": lambda size, patch: (size // patch, size // patch + 1),
            "One extra token is added to stand for the whole image. Tokens is patches plus "
            "1.": lambda size, patch: ((size // patch) ** 2, (size // patch) ** 2),
            "Only whole patches count. Use whole-number division (`//`) for patches per "
            "side.": lambda size, patch: ((size / patch) ** 2, (size / patch) ** 2 + 1),
            "You divided the image's area by the patch's side. Work out patches per side "
            "first, then square.": lambda size, patch: (
                size * size // patch,
                size * size // patch + 1,
            ),
            "The two results are in the wrong order. Return (patches, tokens).": (
                lambda size, patch: ((size // patch) ** 2 + 1, (size // patch) ** 2)
            ),
        },
    )
)


def _prompts(label_names, template):
    return [template.format(name.replace("_", " ")) for name in label_names]


_NAMES = ["british_shorthair", "pug", "great_pyrenees", "Maine_Coon"]

register(
    Exercise(
        name="class_prompts",
        cases=lambda: [
            (_NAMES, "a photo of a {}, a type of pet"),
            (_NAMES[:2], "{}"),
            (["wheaten_terrier"], "a close-up photo of a {}."),
        ],
        reference=_prompts,
        success="The teacher never saw your labels as classes: it reads each one as words in "
        "a sentence, so the wording matters.",
        fallback="For each name, replace underscores with spaces and put the result into the "
        "template with `template.format(...)`. Return the sentences in the same order.",
        mistakes={
            "The underscores are still there. The teacher reads natural language: replace "
            "each `_` with a space.": lambda names, template: [template.format(n) for n in names],
            "The template was not used. Put each name into it with "
            "`template.format(name)`.": lambda names, template: [
                n.replace("_", " ") for n in names
            ],
            "You changed the capitals. Keep each name as written; only the underscores "
            "change.": lambda names, template: [
                template.format(n.replace("_", " ").lower()) for n in names
            ],
            "You removed the underscores without leaving a space, joining the words "
            "together.": lambda names, template: [
                template.format(n.replace("_", "")) for n in names
            ],
        },
    )
)


def _embeddings() -> list[tuple]:
    import torch

    generator = torch.Generator().manual_seed(4)

    def randn(*shape):
        return torch.randn(*shape, generator=generator, dtype=torch.float64)

    # Vectors of very different lengths, so skipping the normalisation shows.
    images = randn(3, 6) * torch.tensor([[0.5], [3.0], [1.0]], dtype=torch.float64)
    texts = randn(4, 6) * torch.tensor([[2.0], [0.3], [1.0], [5.0]], dtype=torch.float64)
    return [(images, texts, 100.0), (images, texts, 1.0), (images[:1], texts[:2], 20.0)]


def _unit(x):
    return x / x.norm(dim=-1, keepdim=True)


def _zero_shot(images, texts, scale, normalise=True, dim=-1, use_scale=True):
    import torch

    a, b = (_unit(images), _unit(texts)) if normalise else (images, texts)
    similarity = a @ b.T
    return torch.softmax((scale if use_scale else 1.0) * similarity, dim=dim)


register(
    Exercise(
        name="zero_shot_probabilities",
        cases=_embeddings,
        reference=_zero_shot,
        success="No image of these classes was ever labelled: the probabilities come from "
        "how close each image sits to each sentence.",
        fallback="Scale every image vector and every text vector to length 1. Their matrix "
        "product gives one similarity per (image, class). Multiply by `scale` and take the "
        "softmax over the classes.",
        mistakes={
            "The vectors were not scaled to length 1, so long vectors win whatever they point "
            "at. Divide each by its length first.": lambda i, t, s: _zero_shot(
                i, t, s, normalise=False
            ),
            "The scale was not used. Without it the similarities are so close together that "
            "every class gets nearly the same probability.": lambda i, t, s: _zero_shot(
                i, t, s, use_scale=False
            ),
            "The softmax runs over the images. Each row is one image: take the softmax over "
            "its classes (`dim=-1`).": lambda i, t, s: _zero_shot(i, t, s, dim=0),
            "You returned the similarities. Multiply by the scale and apply softmax to get "
            "probabilities.": lambda i, t, s: _unit(i) @ _unit(t).T,
            "Only the image vectors were scaled to length 1. Do the same for the text "
            "vectors.": lambda i, t, s: __import__("torch").softmax(s * (_unit(i) @ t.T), dim=-1),
        },
    )
)
