"""Module 4 exercises: turning a teacher's answers into training data you can trust."""

from __future__ import annotations

from kd_course.exercises._core import Exercise, register


def _usable(texts, predictions):
    kept = [(t, p) for t, p in zip(texts, predictions, strict=True) if p is not None]
    return [t for t, _ in kept], [p for _, p in kept]


_POOL = ["my card is lost", "what is the rate", "top up failed", "card not here", "hello"]

register(
    Exercise(
        name="usable_labels",
        cases=lambda: [
            (_POOL, [0, 1, 2, 0, None]),
            (_POOL, [None, 0, None, 3, 0]),
            (_POOL[:2], [None, None]),
            (_POOL[:3], [2, 1, 0]),
        ],
        reference=_usable,
        success="An unreadable reply is dropped, and type 0 is a real answer that stays.",
        fallback="Return two lists of the same length: the messages whose prediction is not "
        "None, and those predictions, in the original order.",
        mistakes={
            "You dropped the messages labelled 0. Type 0 is a valid answer: test "
            "`prediction is not None`, not just `if prediction`.": lambda texts, preds: (
                [t for t, p in zip(texts, preds, strict=True) if p],
                [p for p in preds if p],
            ),
            "The unreadable replies (None) are still there. Drop those messages.": (
                lambda texts, preds: (list(texts), list(preds))
            ),
            "The labels were filtered but the messages were not, so they no longer line up. "
            "Drop the message together with its label.": lambda texts, preds: (
                list(texts),
                [p for p in preds if p is not None],
            ),
            "The two lists are in the wrong order. Return (messages, labels).": (
                lambda texts, preds: _usable(texts, preds)[::-1]
            ),
        },
    )
)


def _key(text: str) -> str:
    return " ".join(text.lower().split())


def _dedupe(texts, against, key=_key, use_against=True, within=True):
    seen = {key(t) for t in against} if use_against else set()
    kept = []
    for text in texts:
        k = key(text)
        if k in seen:
            continue
        if within:
            seen.add(k)
        kept.append(text)
    return kept


_GENERATED = [
    "Where is my card?",
    "where is my  card?",
    "My top up failed",
    "What is the exchange rate",
    "MY TOP UP FAILED",
    "Card still not here",
    "What is the  exchange rate",
]
_TEST_SET = ["card still not here", "How do I close my account"]

register(
    Exercise(
        name="dedupe",
        cases=lambda: [
            (_GENERATED, _TEST_SET),
            (_GENERATED, []),
            (["a b", "A  B", "a b "], ["c"]),
            (["only one"], ["Only  One"]),
        ],
        reference=_dedupe,
        success="A generated message that repeats a test message would leak the test into "
        "training, so it goes too.",
        fallback="Keep a message only if its lower-cased, single-spaced form has not been "
        "seen, in `against` or earlier in `texts`. Keep the first of each, in order, unchanged.",
        mistakes={
            "Messages that differ only in capitals are still both there. Compare lower-cased "
            "text.": lambda texts, against: _dedupe(
                texts, against, key=lambda t: " ".join(t.split())
            ),
            "Messages that differ only in spacing are still both there. Collapse runs of "
            "spaces before comparing, for example with `' '.join(text.split())`.": (
                lambda texts, against: _dedupe(texts, against, key=lambda t: t.lower().strip())
            ),
            "Messages that match `against` are still there. Anything already in the test set "
            "must not be trained on.": lambda texts, against: _dedupe(
                texts, against, use_against=False
            ),
            "Repeats within `texts` are still there. Remember what you have already "
            "kept.": lambda texts, against: _dedupe(texts, against, within=False),
            "You returned the cleaned-up text. Keep each message exactly as it was written; "
            "only the comparison ignores case and spacing.": lambda texts, against: [
                _key(t) for t in _dedupe(texts, against)
            ],
            "The order changed. Keep the messages in their original order.": (
                lambda texts, against: sorted(_dedupe(texts, against))
            ),
        },
    )
)


def _round_trip(texts, intended, predicted, keep=lambda i, p: p == i):
    kept = [(t, i) for t, i, p in zip(texts, intended, predicted, strict=True) if keep(i, p)]
    return [t for t, _ in kept], [i for _, i in kept], len(texts) - len(kept)


register(
    Exercise(
        name="round_trip_filter",
        cases=lambda: [
            (_POOL, [0, 1, 2, 0, 1], [0, 1, 0, None, 1]),
            (_POOL, [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]),
            (_POOL[:3], [2, 1, 0], [None, None, 1]),
        ],
        reference=_round_trip,
        success="A message the teacher wrote for one type but reads back as another is a "
        "mislabelled example, and is dropped.",
        fallback="Keep a message when the teacher's fresh prediction equals the type it was "
        "written for. Return (kept messages, their intended types, how many were dropped).",
        mistakes={
            "You kept the messages the teacher could not classify (None). An unreadable reply "
            "does not confirm the label: drop those too.": lambda t, i, p: _round_trip(
                t, i, p, keep=lambda a, b: b is None or a == b
            ),
            "That keeps the disagreements. Keep the messages where the prediction matches the "
            "intended type.": lambda t, i, p: _round_trip(t, i, p, keep=lambda a, b: a != b),
            "The third value should be how many were dropped, not how many were "
            "kept.": lambda t, i, p: (
                *_round_trip(t, i, p)[:2],
                len(_round_trip(t, i, p)[0]),
            ),
        },
    )
)
