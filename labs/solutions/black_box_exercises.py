"""Worked answers for labs/04_black_box/00_exercises.ipynb.

Try each exercise yourself first: the check in the notebook tells you what is wrong.
"""


def usable_labels(texts, predictions):
    """The messages with a usable prediction, and those predictions."""
    kept_texts, kept_labels = [], []
    for text, prediction in zip(texts, predictions):
        if prediction is not None:
            kept_texts.append(text)
            kept_labels.append(prediction)
    return kept_texts, kept_labels


def dedupe(texts, against):
    """The messages in `texts` that are new, ignoring case and spacing."""

    def key(text):
        return " ".join(text.lower().split())

    seen = {key(text) for text in against}
    kept = []
    for text in texts:
        if key(text) not in seen:
            seen.add(key(text))
            kept.append(text)
    return kept


def round_trip_filter(texts, intended, predicted):
    """(kept messages, their intended types, number dropped)."""
    kept_texts, kept_labels = [], []
    for text, wanted, got in zip(texts, intended, predicted):
        if got == wanted:
            kept_texts.append(text)
            kept_labels.append(wanted)
    return kept_texts, kept_labels, len(texts) - len(kept_texts)
