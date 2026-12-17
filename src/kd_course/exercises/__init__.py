"""Checks for the functions students write in the exercise notebooks."""

from kd_course.exercises import baselines, foundations  # noqa: F401 - registers the exercises
from kd_course.exercises._core import NOT_WRITTEN, REGISTRY, Exercise, check
from kd_course.exercises.white_box import check_kd_loss, check_kl, check_soften

__all__ = [
    "NOT_WRITTEN",
    "REGISTRY",
    "Exercise",
    "check",
    "check_kd_loss",
    "check_kl",
    "check_soften",
]
