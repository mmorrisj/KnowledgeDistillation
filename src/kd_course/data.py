"""Load the course dataset and cut it into the fixed splits every module uses."""

from __future__ import annotations

import json
import os
import random
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

BANKING77_ID = "PolyAI/banking77"


@dataclass
class LabelledSet:
    texts: list[str] = field(default_factory=list)
    labels: list[int] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.texts)


@dataclass
class DatasetBundle:
    train: LabelledSet
    test: LabelledSet
    label_names: list[str]


@dataclass
class Splits:
    """The course's scarce-label scenario.

    gold_train / gold_val: the few messages a person has labelled.
    pool: messages with no human label, in mixed order, so any first slice of it
        covers every type. `pool.labels` holds the true labels so later modules
        can measure the teacher's mistakes. Never train on them.
    test: held out. Used only to score finished models.
    """

    gold_train: LabelledSet
    gold_val: LabelledSet
    pool: LabelledSet
    test: LabelledSet
    removed_duplicates: int = 0


def load_banking77(data_dir: str | None = None) -> DatasetBundle:
    """Load Banking77 from Hugging Face, or from `<data_dir>/banking77/{train,test}.parquet`.

    `data_dir` defaults to the `KD_COURSE_DATA_DIR` environment variable.
    """
    from datasets import load_dataset

    data_dir = data_dir or os.environ.get("KD_COURSE_DATA_DIR")
    local = Path(data_dir) / "banking77" if data_dir else None
    if local and (local / "train.parquet").is_file():
        files = {split: str(local / f"{split}.parquet") for split in ("train", "test")}
        dataset = load_dataset("parquet", data_files=files)
    else:
        dataset = load_dataset(BANKING77_ID)

    def as_set(split: str) -> LabelledSet:
        return LabelledSet(texts=list(dataset[split]["text"]), labels=list(dataset[split]["label"]))

    return DatasetBundle(
        train=as_set("train"),
        test=as_set("test"),
        label_names=list(dataset["train"].features["label"].names),
    )


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def make_splits(
    train: LabelledSet,
    test: LabelledSet,
    labels_per_class: int = 8,
    val_per_class: int = 4,
    test_size: int = 1000,
    seed: int = 13,
) -> Splits:
    """Cut the data into gold_train, gold_val, pool and test. The same seed gives the same cut."""
    if test_size > len(test):
        raise ValueError(
            f"Asked for {test_size} test messages but the test split has only {len(test)}."
        )
    rng = random.Random(seed)

    test_order = list(range(len(test)))
    rng.shuffle(test_order)
    chosen = test_order[:test_size]
    test_set = LabelledSet([test.texts[i] for i in chosen], [test.labels[i] for i in chosen])

    # A training message that also appears in the test set would leak the answer.
    test_texts = {_normalize(text) for text in test_set.texts}
    by_class: dict[int, list[int]] = defaultdict(list)
    removed = 0
    for index, (text, label) in enumerate(zip(train.texts, train.labels, strict=True)):
        if _normalize(text) in test_texts:
            removed += 1
        else:
            by_class[label].append(index)

    need = labels_per_class + val_per_class
    gold_train, gold_val, pool = LabelledSet(), LabelledSet(), LabelledSet()
    for label in sorted(by_class):
        indices = by_class[label]
        if len(indices) < need:
            raise ValueError(
                f"class {label} has {len(indices)} training messages; "
                f"{need} are needed ({labels_per_class} to train, {val_per_class} to validate)."
            )
        rng.shuffle(indices)
        parts = (
            (gold_train, indices[:labels_per_class]),
            (gold_val, indices[labels_per_class:need]),
            (pool, indices[need:]),
        )
        for target, part in parts:
            target.texts.extend(train.texts[i] for i in part)
            target.labels.extend(train.labels[i] for i in part)

    # The loop above fills the pool one type at a time. Mix it, so that taking the first
    # N messages gives every type and not just the first few.
    order = list(range(len(pool)))
    rng.shuffle(order)
    pool = LabelledSet([pool.texts[i] for i in order], [pool.labels[i] for i in order])

    return Splits(gold_train, gold_val, pool, test_set, removed_duplicates=removed)


def save_training_file(
    path: str | Path, parts: dict[str, LabelledSet], label_names: list[str]
) -> Path:
    """Write training data as JSON Lines, one example per line, and return the path.

    `parts` maps where each example came from (such as "human" or "llm_label") to the
    examples. Each line holds the text, the label number, the label's name and the source,
    so the file can be read without this course's code.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for source, data in parts.items():
        for text, label in zip(data.texts, data.labels, strict=True):
            if not 0 <= label < len(label_names):
                raise ValueError(f"'{source}' has label {label}, but there are {len(label_names)}.")
            row = {"text": text, "label": label, "label_name": label_names[label], "source": source}
            lines.append(json.dumps(row, ensure_ascii=False))
    target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return target


def load_training_file(
    path: str | Path, label_names: list[str], sources: list[str] | None = None
) -> LabelledSet:
    """Read a file written by `save_training_file`. Give `sources` to keep some parts only.

    Stops if a line's label name does not match `label_names`, which would mean the file
    was made for a different list of labels.
    """
    data = LabelledSet()
    with Path(path).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            label = row["label"]
            if not 0 <= label < len(label_names) or label_names[label] != row["label_name"]:
                raise ValueError(
                    f"{path}, line {number}: label {label} is '{row['label_name']}' in the "
                    "file, which does not match the label names given."
                )
            if sources is None or row.get("source") in sources:
                data.texts.append(row["text"])
                data.labels.append(label)
    return data
