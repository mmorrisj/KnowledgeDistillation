"""Every registered exercise: its reference passes, and each listed mistake gets its hint."""

import pytest

pytest.importorskip("torch")

from kd_course.exercises import NOT_WRITTEN, REGISTRY, check  # noqa: E402
from kd_course.exercises._core import run  # noqa: E402

EXERCISES = sorted(REGISTRY)
MISTAKES = [(name, hint) for name in EXERCISES for hint in REGISTRY[name].mistakes]


def named(function, name):
    def wrapper(*args):
        return function(*args)

    wrapper.__name__ = name
    return wrapper


def test_there_are_exercises():
    assert len(EXERCISES) >= 8


@pytest.mark.parametrize("name", EXERCISES)
def test_reference_answer_passes(name, capsys):
    exercise = REGISTRY[name]
    assert check(named(exercise.reference, name)) is True
    printed = capsys.readouterr().out.strip()
    assert printed.startswith("Correct. ") and len(printed) > len("Correct. ") + 20


@pytest.mark.parametrize("name", EXERCISES)
def test_each_exercise_has_hints_for_several_mistakes(name):
    assert len(REGISTRY[name].mistakes) >= 3


@pytest.mark.parametrize(("name", "hint"), MISTAKES, ids=[f"{n}:{h[:40]}" for n, h in MISTAKES])
def test_mistake_gets_its_hint(name, hint):
    exercise = REGISTRY[name]
    ok, message = run(exercise, exercise.mistakes[hint])
    assert ok is False
    assert hint in message, f"expected the hint, got: {message}"


@pytest.mark.parametrize("name", EXERCISES)
def test_unwritten_crashing_and_empty_answers_are_reported_not_raised(name, capsys):
    def blank(*args):
        raise NotImplementedError("Write this")

    def crashes(*args):
        return undefined_name  # noqa: F821

    assert check(named(blank, name)) is False
    assert capsys.readouterr().out.strip() == NOT_WRITTEN
    assert check(named(crashes, name)) is False
    assert "NameError" in capsys.readouterr().out
    assert check(named(lambda *args: None, name)) is False
    assert "Not yet." in capsys.readouterr().out


def test_a_renamed_function_is_explained(capsys):
    assert check(named(lambda *args: 1, "my_accuracy")) is False
    assert "no exercise called 'my_accuracy'" in capsys.readouterr().out


def test_checks_never_change_their_inputs():
    exercise = REGISTRY["accuracy"]
    before = repr(exercise.cases())

    def destructive(y_true, y_pred):
        y_true.clear()
        y_pred.clear()
        return 0.0

    run(exercise, destructive)
    assert repr(exercise.cases()) == before
