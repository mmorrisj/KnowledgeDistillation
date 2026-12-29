from collections import Counter

import pytest

from kd_course.data import LabelledSet, make_splits

N_CLASSES = 5


def toy(n_per_class: int, prefix: str) -> LabelledSet:
    texts, labels = [], []
    for label in range(N_CLASSES):
        for i in range(n_per_class):
            texts.append(f"{prefix} class {label} message {i}")
            labels.append(label)
    return LabelledSet(texts=texts, labels=labels)


@pytest.fixture
def splits():
    return make_splits(
        toy(40, "train"), toy(30, "test"), labels_per_class=8, val_per_class=4, test_size=50
    )


def test_gold_train_has_the_requested_labels_per_class(splits):
    assert Counter(splits.gold_train.labels) == {c: 8 for c in range(N_CLASSES)}


def test_gold_val_has_the_requested_labels_per_class(splits):
    assert Counter(splits.gold_val.labels) == {c: 4 for c in range(N_CLASSES)}


def test_pool_is_everything_else(splits):
    assert len(splits.pool.texts) == N_CLASSES * (40 - 8 - 4)


def test_train_val_and_pool_do_not_overlap(splits):
    train, val, pool = (
        set(splits.gold_train.texts),
        set(splits.gold_val.texts),
        set(splits.pool.texts),
    )
    assert not train & val
    assert not train & pool
    assert not val & pool


def test_test_set_has_the_requested_size_and_comes_only_from_test(splits):
    assert len(splits.test.texts) == 50
    assert all(text.startswith("test") for text in splits.test.texts)


def test_no_training_text_appears_in_the_test_set(splits):
    training = set(splits.gold_train.texts) | set(splits.gold_val.texts) | set(splits.pool.texts)
    assert not training & set(splits.test.texts)


def test_same_seed_gives_the_same_split():
    a = make_splits(toy(40, "train"), toy(30, "test"), test_size=50, seed=13)
    b = make_splits(toy(40, "train"), toy(30, "test"), test_size=50, seed=13)
    assert a.gold_train.texts == b.gold_train.texts
    assert a.test.texts == b.test.texts


def test_different_seed_gives_a_different_split():
    a = make_splits(toy(40, "train"), toy(30, "test"), test_size=50, seed=13)
    b = make_splits(toy(40, "train"), toy(30, "test"), test_size=50, seed=14)
    assert a.gold_train.texts != b.gold_train.texts


def test_duplicate_of_a_test_message_is_removed_from_training():
    train = toy(40, "train")
    test = toy(30, "test")
    train.texts[0] = "  " + test.texts[0].upper() + " "  # same message, different case and spacing
    splits = make_splits(train, test, test_size=N_CLASSES * 30)
    training = splits.gold_train.texts + splits.gold_val.texts + splits.pool.texts
    assert train.texts[0] not in training
    assert splits.removed_duplicates == 1


def test_a_class_with_too_few_examples_is_an_error():
    with pytest.raises(ValueError, match="class 0"):
        make_splits(
            toy(5, "train"), toy(30, "test"), labels_per_class=8, val_per_class=4, test_size=50
        )


def test_asking_for_more_test_messages_than_exist_is_an_error():
    with pytest.raises(ValueError, match="test"):
        make_splits(toy(40, "train"), toy(2, "test"), test_size=50)


def test_load_banking77_from_a_local_folder(tmp_path):
    datasets = pytest.importorskip("datasets")
    from kd_course.data import load_banking77

    features = datasets.Features(
        {
            "text": datasets.Value("string"),
            "label": datasets.ClassLabel(names=["card_arrival", "lost_card"]),
        }
    )
    folder = tmp_path / "banking77"
    folder.mkdir()
    for split, rows in {"train": ["a", "b", "c"], "test": ["d"]}.items():
        dataset = datasets.Dataset.from_dict(
            {"text": rows, "label": [0, 1, 0][: len(rows)]}, features=features
        )
        dataset.to_parquet(str(folder / f"{split}.parquet"))
    bundle = load_banking77(data_dir=str(tmp_path))
    assert bundle.train.texts == ["a", "b", "c"]
    assert bundle.train.labels == [0, 1, 0]
    assert bundle.test.texts == ["d"]
    assert bundle.label_names == ["card_arrival", "lost_card"]


def test_training_file_round_trip(tmp_path):
    import json

    from kd_course.data import load_training_file, save_training_file

    names = ["lost_card", "exchange_rate"]
    human = LabelledSet(["my card is lost", "what is the rate"], [0, 1])
    llm = LabelledSet(['a "quoted" message\nover two lines', "caf\u00e9 rate?"], [0, 1])
    path = save_training_file(
        tmp_path / "deep" / "train.jsonl", {"human": human, "llm_label": llm}, names
    )
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert rows[0] == {
        "text": "my card is lost",
        "label": 0,
        "label_name": "lost_card",
        "source": "human",
    }
    assert [row["source"] for row in rows] == ["human", "human", "llm_label", "llm_label"]
    assert "caf\u00e9" in path.read_text(encoding="utf-8")  # readable, not escaped

    loaded = load_training_file(path, names)
    assert loaded.texts == human.texts + llm.texts
    assert loaded.labels == [0, 1, 0, 1]
    only_llm = load_training_file(path, names, sources=["llm_label"])
    assert only_llm.texts == llm.texts


def test_training_file_is_checked_against_the_label_names(tmp_path):
    from kd_course.data import load_training_file, save_training_file

    path = save_training_file(tmp_path / "t.jsonl", {"human": LabelledSet(["x"], [1])}, ["a", "b"])
    with pytest.raises(ValueError, match="line 1"):
        load_training_file(path, ["a", "renamed"])
    with pytest.raises(ValueError, match="label 2"):
        save_training_file(tmp_path / "u.jsonl", {"human": LabelledSet(["x"], [2])}, ["a", "b"])
    with pytest.raises(FileNotFoundError):
        load_training_file(tmp_path / "absent.jsonl", ["a", "b"])


def _many(n_classes=6, per_class=40):
    train = LabelledSet(
        [f"train {c} {i}" for c in range(n_classes) for i in range(per_class)],
        [c for c in range(n_classes) for _ in range(per_class)],
    )
    test = LabelledSet([f"test {i}" for i in range(60)], [i % n_classes for i in range(60)])
    return train, test


def test_pool_is_mixed_so_a_first_slice_covers_every_type():
    """Labs label only the first N pool messages; grouped by type, that would miss most types."""
    train, test = _many()
    splits = make_splits(train, test, labels_per_class=4, val_per_class=2, test_size=30)
    per_class = 40 - 6
    first_slice = splits.pool.labels[:per_class]  # as many as one whole type holds
    assert set(first_slice) == set(range(6))
    assert max(Counter(first_slice).values()) < per_class // 2
    # Texts and labels stayed together through the mixing.
    for text, label in zip(splits.pool.texts, splits.pool.labels, strict=True):
        assert text.split()[1] == str(label)
    assert Counter(splits.pool.labels) == Counter({c: per_class for c in range(6)})


def test_mixing_the_pool_is_repeatable_and_leaves_the_gold_sets_alone():
    train, test = _many()
    first = make_splits(train, test, labels_per_class=4, val_per_class=2, test_size=30)
    again = make_splits(train, test, labels_per_class=4, val_per_class=2, test_size=30)
    assert first.pool.texts == again.pool.texts
    other = make_splits(train, test, labels_per_class=4, val_per_class=2, test_size=30, seed=1)
    assert first.pool.texts != other.pool.texts
    assert first.gold_train.labels == [c for c in range(6) for _ in range(4)]
