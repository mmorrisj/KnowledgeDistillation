"""Checks for the functions students write in the exercise notebooks."""

from kd_course.exercises import (  # noqa: F401 - importing registers the exercises
    baselines,
    black_box,
    embeddings,
    foundations,
    generative,
    lora_module,
    serve,
    vision,
)
from kd_course.exercises._core import NOT_WRITTEN, REGISTRY, Exercise, check
from kd_course.exercises.codes import MODULES, InvalidCode, completion_code, decode, encode
from kd_course.exercises.white_box import check_kd_loss, check_kl, check_soften

__all__ = [
    "MODULES",
    "NOT_WRITTEN",
    "REGISTRY",
    "Exercise",
    "InvalidCode",
    "check",
    "completion_code",
    "decode",
    "encode",
    "check_kd_loss",
    "check_kl",
    "check_soften",
]
