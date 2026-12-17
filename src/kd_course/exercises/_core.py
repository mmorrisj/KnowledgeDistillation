"""Shared machinery for exercise checks.

An exercise is described once: some inputs, a reference answer, and a few common
mistakes, each with the hint a student should see. `check(function)` runs the
student's function, named like the exercise, and prints one line. It returns True
or False and never raises, so "Run All" always reaches the end of a notebook.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

NOT_WRITTEN = "Not written yet: replace the `raise NotImplementedError` line with your code."


@dataclass
class Exercise:
    name: str
    # Called when the check runs, so nothing heavy is imported until then.
    cases: Callable[[], list[tuple]]
    reference: Callable
    success: str
    # What to say when the answer is wrong in a way no known mistake explains.
    fallback: str
    # hint -> a wrong implementation that deserves that hint.
    mistakes: dict[str, Callable] = field(default_factory=dict)
    # For answers that cannot be compared value by value, such as random ones:
    # given the student's function, return (correct, message).
    judge: Callable[[Callable], tuple[bool, str]] | None = None


REGISTRY: dict[str, Exercise] = {}


def register(exercise: Exercise) -> Exercise:
    if exercise.name in REGISTRY:
        raise ValueError(f"Two exercises are called '{exercise.name}'.")
    REGISTRY[exercise.name] = exercise
    return exercise


def report(ok: bool, message: str) -> bool:
    if message == NOT_WRITTEN:
        print(message)
    else:
        print(("Correct. " if ok else "Not yet. ") + message)
    return ok


def call(function: Callable, *args: Any) -> tuple[Any, str | None]:
    """The function's result on fresh copies of the inputs, or why there is none."""
    try:
        return function(*copy.deepcopy(args)), None
    except NotImplementedError:
        return None, NOT_WRITTEN
    except Exception as error:  # noqa: BLE001 - a student's code can fail in any way
        return None, f"Your function stopped with {type(error).__name__}: {error}"


def _is_tensor(value: Any) -> bool:
    return type(value).__module__.startswith("torch") and hasattr(value, "shape")


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _plain(value: Any) -> Any:
    """A one-element tensor or a NumPy number as a Python number, so either form is accepted."""
    if _is_tensor(value) and value.numel() == 1 and value.dim() == 0:
        return value.item()
    if (
        type(value).__module__ == "numpy"
        and hasattr(value, "item")
        and getattr(value, "ndim", 1) == 0
    ):
        return value.item()
    return value


def same(got: Any, want: Any) -> bool:
    got, want = _plain(got), _plain(want)
    if _is_tensor(want):
        import torch

        return (
            _is_tensor(got)
            and got.shape == want.shape
            and bool(torch.allclose(got.double(), want.double(), atol=1e-5, rtol=1e-4))
        )
    if isinstance(want, bool) or want is None or isinstance(want, str):
        return type(got) is type(want) and got == want
    if _is_number(want):
        return _is_number(got) and math.isclose(got, want, rel_tol=1e-6, abs_tol=1e-9)
    if isinstance(want, list | tuple):
        return (
            isinstance(got, list | tuple)
            and len(got) == len(want)
            and all(same(a, b) for a, b in zip(got, want, strict=True))
        )
    return got == want


def _kind(value: Any) -> str:
    if value is None:
        return "nothing"
    if _is_tensor(value):
        return "a tensor"
    if isinstance(value, bool):
        return "True or False"
    if _is_number(value):
        return "a number"
    if isinstance(value, list | tuple):
        return f"a {type(value).__name__} of {len(value)}"
    return f"a {type(value).__name__}"


def shape_problem(got: Any, want: Any) -> str | None:
    """What is wrong with a result of the wrong kind or shape. None if the kind is right."""
    got, want = _plain(got), _plain(want)
    if got is None and want is not None:
        return "Your function returned nothing. Did you forget `return`?"
    if _is_tensor(want):
        import torch

        if not _is_tensor(got):
            return f"Return a tensor. Your function returned {_kind(got)}."
        if got.shape != want.shape:
            return f"The result has shape {tuple(got.shape)}; it should be {tuple(want.shape)}."
        if not torch.isfinite(got.double()).all() and torch.isfinite(want.double()).all():
            return "The result has NaN or infinite values in it."
        return None
    if _is_number(want):
        if _is_tensor(got):
            return f"Return one number. Yours has shape {tuple(got.shape)}."
        if not _is_number(got):
            return f"Return a number. Your function returned {_kind(got)}."
        if math.isnan(got):
            return "The result is NaN."
        return None
    if isinstance(want, tuple):
        # A tuple is several results returned together: each has its own kind.
        if not isinstance(got, list | tuple):
            return f"Return {len(want)} values together. Your function returned {_kind(got)}."
        if len(got) != len(want):
            return f"Return {len(want)} values. Your function returned {len(got)}."
        for a, b in zip(got, want, strict=True):
            problem = shape_problem(a, b)
            if problem:
                return problem
        return None
    if isinstance(want, list):
        # A list's length and contents are part of the answer, so only its kind is checked here.
        if not isinstance(got, list | tuple):
            return f"Return a list. Your function returned {_kind(got)}."
    return None


def run(exercise: Exercise, function: Callable) -> tuple[bool, str]:
    """Judge one function against one exercise, without printing."""
    if exercise.judge is not None:
        try:
            return exercise.judge(function)
        except NotImplementedError:
            return False, NOT_WRITTEN
        except Exception as error:  # noqa: BLE001
            return False, f"Your function stopped with {type(error).__name__}: {error}"

    cases = exercise.cases()
    wanted = [exercise.reference(*copy.deepcopy(args)) for args in cases]
    results = []
    for args, want in zip(cases, wanted, strict=True):
        got, problem = call(function, *args)
        if problem:
            return False, problem
        # None can be a right answer; only complain about the kind when it is not.
        if not (got is None and want is None):
            problem = shape_problem(got, want) if want is not None else None
            if problem:
                return False, problem
        results.append(got)

    if all(same(got, want) for got, want in zip(results, wanted, strict=True)):
        return True, exercise.success

    for hint, wrong in exercise.mistakes.items():
        try:
            expected = [wrong(*copy.deepcopy(args)) for args in cases]
        except Exception:  # noqa: BLE001, S112 - this mistake does not apply to these inputs
            continue
        if all(same(got, want) for got, want in zip(results, expected, strict=True)):
            return False, hint
    return False, exercise.fallback


def check(function: Callable, name: str | None = None) -> bool:
    """Check a function against the exercise of the same name. Prints one line."""
    name = name or getattr(function, "__name__", "")
    exercise = REGISTRY.get(name)
    if exercise is None:
        known = ", ".join(sorted(REGISTRY))
        print(f"There is no exercise called '{name}'. Keep the function's name as given: {known}.")
        return False
    return report(*run(exercise, function))
