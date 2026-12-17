"""Exercise notebooks: they run to the end unanswered, and pass with the worked answers."""

from __future__ import annotations

import contextlib
import importlib.util
import inspect
import io
from pathlib import Path

import pytest

pytest.importorskip("torch")
nbformat = pytest.importorskip("nbformat")

from kd_course.exercises import MODULES, NOT_WRITTEN, decode  # noqa: E402

LABS = Path(__file__).resolve().parents[2] / "labs"
# Each exercise notebook, with the file that holds its worked answers.
SOLUTIONS = LABS / "solutions"
EXERCISES = {
    LABS / "01_foundations" / "00_exercises.ipynb": SOLUTIONS / "foundations_exercises.py",
    LABS / "02_baselines" / "00_exercises.ipynb": SOLUTIONS / "baselines_exercises.py",
    LABS / "03_white_box" / "00_exercises.ipynb": SOLUTIONS / "white_box_exercises.py",
    LABS / "04_black_box" / "00_exercises.ipynb": SOLUTIONS / "black_box_exercises.py",
    LABS / "05_lora" / "00_exercises.ipynb": SOLUTIONS / "lora_exercises.py",
    LABS / "06_generative" / "00_exercises.ipynb": SOLUTIONS / "generative_exercises.py",
    LABS / "07_serve" / "00_exercises.ipynb": SOLUTIONS / "serve_exercises.py",
    LABS / "08_vision" / "00_exercises.ipynb": SOLUTIONS / "vision_exercises.py",
    LABS / "09_embeddings" / "00_exercises.ipynb": SOLUTIONS / "embeddings_exercises.py",
}


def run(notebook, replace: dict[str, str] | None = None) -> str:
    """Run the code cells in order and return everything they printed."""
    namespace: dict = {"__name__": "__main__"}
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        for cell in notebook.cells:
            if cell.cell_type != "code":
                continue
            source = (replace or {}).get(exercise_name(cell), cell.source)
            exec(compile(source, "exercise cell", "exec"), namespace)  # noqa: S102
    return printed.getvalue()


def exercise_name(cell) -> str | None:
    for tag in cell.metadata.get("tags", []):
        if tag.startswith("exercise:"):
            return tag.removeprefix("exercise:")
    return None


def load_answers(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(params=list(EXERCISES), ids=lambda p: p.parent.name)
def exercise(request):
    path = request.param
    notebook = nbformat.read(path, as_version=4)
    names = [name for cell in notebook.cells if (name := exercise_name(cell))]
    return notebook, names, load_answers(EXERCISES[path])


def reported_code(printed: str) -> str | None:
    """The completion code a notebook printed, if it printed one."""
    codes = [line.strip() for line in printed.splitlines() if line.strip().startswith("KD")]
    return codes[-1] if codes else None


@pytest.mark.parametrize("path", list(EXERCISES), ids=lambda p: p.parent.name)
def test_notebook_exercises_match_the_list_codes_are_built_from(path):
    """A code stores one bit per exercise, in order, so the two lists must agree."""
    notebook = nbformat.read(path, as_version=4)
    names = [name for cell in notebook.cells if (name := exercise_name(cell))]
    assert MODULES[path.parent.name.replace("_", "-")] == names


def test_every_module_with_codes_has_a_notebook():
    assert {path.parent.name.replace("_", "-") for path in EXERCISES} == set(MODULES)


@pytest.mark.parametrize("path", list(EXERCISES), ids=lambda p: p.parent.name)
def test_notebook_reports_a_code_for_what_passed(path):
    module = path.parent.name.replace("_", "-")
    notebook = nbformat.read(path, as_version=4)
    names = [name for cell in notebook.cells if (name := exercise_name(cell))]
    answers = load_answers(EXERCISES[path])

    unanswered = run(notebook)
    assert reported_code(unanswered) is None  # nothing passes, so nothing to paste
    assert "no code to report" in unanswered

    everything = run(notebook, {name: inspect.getsource(getattr(answers, name)) for name in names})
    assert decode(reported_code(everything)) == (module, {name: True for name in names})

    # Only the first exercise answered: the code says so, and does not claim the rest.
    first = names[0]
    partial = run(notebook, {first: inspect.getsource(getattr(answers, first))})
    decoded_module, results = decode(reported_code(partial))
    assert decoded_module == module
    assert results[first] is True
    assert sum(results.values()) < len(names)


def test_every_exercise_notebook_is_listed():
    assert set(LABS.rglob("*exercises*.ipynb")) == set(EXERCISES)
    for answers in EXERCISES.values():
        assert answers.is_file()


def test_exercise_cells_are_blank_and_named_after_their_function(exercise):
    notebook, names, _ = exercise
    assert len(names) >= 3 and len(set(names)) == len(names)
    for cell in notebook.cells:
        name = exercise_name(cell)
        if name:
            assert f"def {name}(" in cell.source
            assert "raise NotImplementedError" in cell.source
            assert cell.source.count("\n") <= 4  # a stub, not an answer


def test_unanswered_notebook_runs_to_the_end_and_says_what_is_missing(exercise):
    notebook, names, _ = exercise
    printed = run(notebook)
    assert printed.count(NOT_WRITTEN) == len(names)
    assert "Correct." not in printed
    assert "Finish exercise" in printed  # the follow-on cells wait for the answers


def test_worked_answers_pass_every_check(exercise):
    notebook, names, answers = exercise
    assert all(hasattr(answers, name) for name in names), "an exercise has no worked answer"
    printed = run(notebook, {name: inspect.getsource(getattr(answers, name)) for name in names})
    assert printed.count("Correct.") == len(names)
    assert "Not yet." not in printed and NOT_WRITTEN not in printed
    assert "Finish exercise" not in printed


def test_answers_file_has_the_same_signatures_as_the_notebook(exercise):
    notebook, names, answers = exercise
    for cell in notebook.cells:
        name = exercise_name(cell)
        if name:
            namespace: dict = {}
            exec(cell.source, namespace)  # noqa: S102
            assert inspect.signature(namespace[name]) == inspect.signature(getattr(answers, name))


def test_white_box_demonstrations_show_what_the_text_claims():
    path = LABS / "03_white_box" / "00_exercises.ipynb"
    answers = load_answers(EXERCISES[path])
    names = ["soften", "kl_divergence", "kd_loss"]
    printed = run(
        nbformat.read(path, as_version=4),
        {name: inspect.getsource(getattr(answers, name)) for name in names},
    )
    lines = printed.splitlines()

    # Temperature table: second place passes a quarter only at T = 8, so the question has an answer.
    start = lines.index("temperature   class 0   class 1   class 2   class 3")
    second_place = {
        float(row.split()[0]): float(row.split()[2]) for row in lines[start + 1 : start + 5]
    }
    assert second_place[4.0] < 0.25 < second_place[8.0]

    # Gradient table: without T^2 the pull fades a lot; with it, it stays in the same range.
    start = lines.index("temperature   pull without T^2   pull with T^2")
    rows = [[float(x) for x in row.split()] for row in lines[start + 1 : start + 5]]
    without = {t: a for t, a, _ in rows}
    with_factor = {t: b for t, _, b in rows}
    assert without[1.0] / without[8.0] > 10
    assert max(with_factor.values()) / min(with_factor.values()) < 4
