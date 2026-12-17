"""The exercise checks: right answers pass, and each common mistake gets its own hint."""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402, N812

from kd_course.exercises import NOT_WRITTEN, check_kd_loss, check_kl, check_soften  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "labs" / "solutions"))
import white_box_exercises as answers  # noqa: E402


def said(capsys) -> str:
    return capsys.readouterr().out.strip()


def kl(p, log_q):
    return (p * (p.log() - log_q)).sum(-1).mean()


def test_worked_answers_pass(capsys):
    assert check_soften(answers.soften)
    assert check_kl(answers.kl_divergence)
    assert check_kd_loss(answers.kd_loss)
    lines = said(capsys).splitlines()
    assert len(lines) == 3 and all(line.startswith("Correct. ") for line in lines)


def test_other_correct_ways_of_writing_them_pass(capsys):
    assert check_soften(lambda x, t: F.softmax(x / t, dim=1))
    assert check_soften(lambda x, t: (x / t).exp() / (x / t).exp().sum(-1, keepdim=True))
    assert check_kl(lambda p, q: F.kl_div(q, p, reduction="batchmean"))
    assert check_kl(lambda p, q: (torch.xlogy(p, p) - p * q).sum(1).mean())

    def with_builtins(s, t, y, temperature, alpha):
        soft = F.kl_div(
            F.log_softmax(s / temperature, -1),
            F.softmax(t / temperature, -1),
            reduction="batchmean",
        )
        return alpha * temperature * temperature * soft + (1 - alpha) * F.cross_entropy(s, y)

    assert check_kd_loss(with_builtins)
    assert check_kd_loss(lambda *a: answers.kd_loss(*a).float())  # single precision is fine


@pytest.mark.parametrize("check", [check_soften, check_kl, check_kd_loss])
def test_an_unwritten_exercise_says_so_and_does_not_raise(check, capsys):
    def blank(*args):
        raise NotImplementedError("Write this")

    assert check(blank) is False
    assert said(capsys) == NOT_WRITTEN


@pytest.mark.parametrize("check", [check_soften, check_kl, check_kd_loss])
def test_a_crash_or_a_bad_return_is_reported_not_raised(check, capsys):
    def crashes(*args):
        return undefined_name  # noqa: F821

    assert check(crashes) is False
    assert "NameError" in said(capsys)
    assert check(lambda *args: None) is False
    assert "return" in said(capsys)
    assert check(lambda *args: 0.5) is False
    assert "tensor" in said(capsys)
    assert check(lambda *args: args[0] * float("nan")) is False
    assert "NaN" in said(capsys)


@pytest.mark.parametrize(
    ("mistake", "hint"),
    [
        (lambda x, t: torch.softmax(x, -1), "no effect"),
        (lambda x, t: torch.softmax(x * t, -1), "multiplied by the temperature"),
        (lambda x, t: torch.softmax(x / t, 0), "wrong dimension"),
        (lambda x, t: torch.softmax(x, -1) / t, "after the softmax"),
        (lambda x, t: torch.log_softmax(x / t, -1), "log-probabilities"),
        (lambda x, t: x / t, "scaled logits"),
        (lambda x, t: torch.sigmoid(x / t), "add up to 1"),
        (lambda x, t: torch.softmax(x / (t + 1), -1), "about [0.42, 0.33, 0.26]"),
        (lambda x, t: torch.softmax(x / t, -1)[:, :2], "shape"),
    ],
)
def test_soften_mistakes(mistake, hint, capsys):
    assert check_soften(mistake) is False
    assert hint in said(capsys)


@pytest.mark.parametrize(
    ("mistake", "hint"),
    [
        (lambda p, q: (q.exp() * (q - p.log())).sum(-1).mean(), "direction is reversed"),
        (lambda p, q: -(p * q).sum(-1).mean(), "cross-entropy"),
        (lambda p, q: (p * (p.log() - q)).sum(), "added up over the examples"),
        (lambda p, q: (p * (p.log() - q)).mean(), "averaged over every number"),
        (lambda p, q: -kl(p, q), "sign is flipped"),
        (lambda p, q: (p * (p.log() - q.exp())).sum(-1).mean(), "already log-probabilities"),
        (lambda p, q: (p * (p.log() - q)).sum(-1), "one number"),
        (lambda p, q: kl(p, q) + 0.3, "should be 0"),
        (lambda p, q: kl(p, q) * 1.7, "value is off"),
    ],
)
def test_kl_mistakes(mistake, hint, capsys):
    assert check_kl(mistake) is False
    assert hint in said(capsys)


def soft(s, t, temperature, student_temperature=None):
    student_temperature = temperature if student_temperature is None else student_temperature
    return kl(torch.softmax(t / temperature, -1), torch.log_softmax(s / student_temperature, -1))


@pytest.mark.parametrize(
    ("mistake", "hint"),
    [
        (
            lambda s, t, y, T, a: a * soft(s, t, T) + (1 - a) * F.cross_entropy(s, y),
            "missing the T squared",
        ),
        (
            lambda s, t, y, T, a: a * T * soft(s, t, T) + (1 - a) * F.cross_entropy(s, y),
            "by T, not T squared",
        ),
        (
            lambda s, t, y, T, a: (1 - a) * T**2 * soft(s, t, T) + a * F.cross_entropy(s, y),
            "wrong term",
        ),
        (
            lambda s, t, y, T, a: T**2 * soft(s, t, T) + F.cross_entropy(s, y),
            "without weights",
        ),
        (
            lambda s, t, y, T, a: a * T**2 * soft(s, t, T) + (1 - a) * F.cross_entropy(s / T, y),
            "label term uses softened logits",
        ),
        (
            lambda s, t, y, T, a: a * T**2 * soft(s, t, T, 1.0) + (1 - a) * F.cross_entropy(s, y),
            "student is not softened",
        ),
        (
            lambda s, t, y, T, a: T**2 * (a * soft(s, t, T) + (1 - a) * F.cross_entropy(s, y)),
            "whole loss",
        ),
        (
            lambda s, t, y, T, a: a * T**2 * soft(s, t, T) + (1 - a) * F.mse_loss(s, s * 0),
            "plain cross-entropy",
        ),
        (
            lambda s, t, y, T, a: a * T**2 * soft(t, s, T) + (1 - a) * F.cross_entropy(s, y),
            "look at the teacher term",
        ),
    ],
)
def test_kd_loss_mistakes(mistake, hint, capsys):
    assert check_kd_loss(mistake) is False
    assert hint in said(capsys)


def test_checks_do_not_change_what_they_are_given():
    seen = []

    def spying(logits, temperature):
        seen.append(logits)
        logits.mul_(0)  # a student who edits the input in place must not spoil later cases
        return torch.softmax(logits, -1)

    check_soften(spying)
    assert len({id(x) for x in seen}) == len(seen)
