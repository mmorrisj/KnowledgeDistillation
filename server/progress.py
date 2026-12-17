"""Read and write one student's progress. The caller owns the transaction."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import aggregate_order_by, insert
from sqlalchemy.orm import Session

from kd_course.exercises.codes import MODULES
from server.auth import Identity
from server.db import ExerciseResult, LessonProgress, QuizAttempt, Student

# A student retrying a question never gets near this; a script stuck in a loop does.
MAX_ATTEMPTS_PER_QUIZ = 100


class TooManyAttempts(Exception):
    """This student has already recorded the most attempts allowed for this question."""


def touch_student(session: Session, identity: Identity) -> int:
    """Create the student on first sight, refresh name and email after that. Returns the row ID."""
    statement = (
        insert(Student)
        .values(
            external_id=identity.user_id,
            name=identity.name,
            email=identity.email,
            is_instructor=identity.is_instructor,
        )
        .on_conflict_do_update(
            index_elements=[Student.external_id],
            set_={
                "name": identity.name,
                "email": identity.email,
                "is_instructor": identity.is_instructor,
                "last_seen_at": sa.func.now(),
            },
        )
        .returning(Student.id)
    )
    return session.execute(statement).scalar_one()


def complete_lesson(session: Session, student_id: int, lesson_id: str) -> datetime:
    """Mark a lesson complete. Completing it again keeps the first time."""
    session.execute(
        insert(LessonProgress)
        .values(student_id=student_id, lesson_id=lesson_id)
        .on_conflict_do_nothing()
    )
    return session.execute(
        sa.select(LessonProgress.completed_at).where(
            LessonProgress.student_id == student_id, LessonProgress.lesson_id == lesson_id
        )
    ).scalar_one()


def _quiz_records(session: Session, student_id: int, *where: Any) -> dict[tuple[str, str], dict]:
    last_answer = sa.func.array_agg(aggregate_order_by(QuizAttempt.answer, QuizAttempt.id.desc()))
    rows = session.execute(
        sa.select(
            QuizAttempt.lesson_id,
            QuizAttempt.quiz_id,
            sa.func.count(),
            sa.func.bool_or(QuizAttempt.correct),
            last_answer[1],
        )
        .where(QuizAttempt.student_id == student_id, *where)
        .group_by(QuizAttempt.lesson_id, QuizAttempt.quiz_id)
    )
    return {
        (lesson_id, quiz_id): {"attempts": attempts, "correct": correct, "lastAnswer": answer}
        for lesson_id, quiz_id, attempts, correct, answer in rows
    }


def record_quiz(
    session: Session, student_id: int, lesson_id: str, quiz_id: str, answer: str, correct: bool
) -> dict:
    """Store one attempt and return the question's record: attempts, correct, lastAnswer."""
    this_quiz = (QuizAttempt.lesson_id == lesson_id, QuizAttempt.quiz_id == quiz_id)
    so_far = session.execute(
        sa.select(sa.func.count())
        .select_from(QuizAttempt)
        .where(QuizAttempt.student_id == student_id, *this_quiz)
    ).scalar_one()
    if so_far >= MAX_ATTEMPTS_PER_QUIZ:
        raise TooManyAttempts
    session.add(
        QuizAttempt(
            student_id=student_id,
            lesson_id=lesson_id,
            quiz_id=quiz_id,
            answer=answer,
            correct=correct,
        )
    )
    session.flush()
    return _quiz_records(session, student_id, *this_quiz)[(lesson_id, quiz_id)]


def load_progress(session: Session, student_id: int) -> dict:
    """Everything the site shows for one student, in the shape of its `Progress` type."""
    lessons = session.execute(
        sa.select(LessonProgress.lesson_id, LessonProgress.completed_at).where(
            LessonProgress.student_id == student_id
        )
    )
    return {
        "lessons": {
            lesson_id: {"completedAt": completed_at.isoformat()}
            for lesson_id, completed_at in lessons
        },
        "quizzes": {
            f"{lesson_id}#{quiz_id}": record
            for (lesson_id, quiz_id), record in _quiz_records(session, student_id).items()
        },
    }


def record_exercises(
    session: Session, student_id: int, module: str, results: dict[str, bool]
) -> dict[str, bool]:
    """Store what a completion code reported. Returns the module's stored results.

    An exercise once reported as passed stays passed: a later code from a restarted
    notebook, with less done, does not take anything away.
    """
    for exercise, passed in results.items():
        statement = insert(ExerciseResult).values(
            student_id=student_id, module=module, exercise=exercise, passed=passed
        )
        session.execute(
            statement.on_conflict_do_update(
                index_elements=[
                    ExerciseResult.student_id,
                    ExerciseResult.module,
                    ExerciseResult.exercise,
                ],
                set_={
                    "passed": sa.or_(ExerciseResult.passed, statement.excluded.passed),
                    "reported_at": sa.func.now(),
                },
            )
        )
    return load_exercises(session, student_id).get(module, {})


def load_exercises(session: Session, student_id: int) -> dict[str, dict[str, bool]]:
    """For each module the student has reported, each exercise and whether it passed."""
    rows = session.execute(
        sa.select(ExerciseResult.module, ExerciseResult.exercise, ExerciseResult.passed).where(
            ExerciseResult.student_id == student_id
        )
    )
    stored: dict[str, dict[str, bool]] = {}
    for module, exercise, passed in rows:
        stored.setdefault(module, {})[exercise] = passed
    # Present each module's exercises in the order its notebook has them.
    return {
        module: {name: stored[module].get(name, False) for name in names}
        for module, names in MODULES.items()
        if module in stored
    }
