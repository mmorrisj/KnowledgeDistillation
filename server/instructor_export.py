"""The class's progress as CSV files, for instructors to open in a spreadsheet."""

from __future__ import annotations

import csv
import io
from collections.abc import Callable, Iterable

import sqlalchemy as sa
from sqlalchemy.orm import Session

from server.db import ExerciseResult, LessonProgress, QuizAttempt, Student

# A spreadsheet treats a cell that starts with one of these as a formula or a command.
_FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r", "\n")


def safe_cell(value: object) -> object:
    """Make text inert in a spreadsheet.

    Names come from tokens and answers from students' browsers, so either could hold a
    formula. A leading apostrophe makes a spreadsheet show the text instead of running it.
    """
    if isinstance(value, str) and value.lstrip(" ").startswith(_FORMULA_STARTS):
        return "'" + value
    return value


def _csv(header: list[str], rows: Iterable[Iterable[object]]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\r\n")
    writer.writerow(header)
    for row in rows:
        writer.writerow(["" if cell is None else safe_cell(cell) for cell in row])
    return buffer.getvalue()


_LEARNER = Student.is_instructor.is_(False)
_BY_STUDENT = (Student.name.asc().nulls_last(), Student.external_id)


def students_csv(session: Session) -> str:
    """One row per student, with totals."""
    lessons = (
        sa.select(sa.func.count())
        .where(LessonProgress.student_id == Student.id)
        .correlate(Student)
        .scalar_subquery()
    )
    per_question = (
        sa.select(
            QuizAttempt.student_id.label("student_id"),
            sa.func.bool_or(QuizAttempt.correct).label("right"),
        )
        .group_by(QuizAttempt.student_id, QuizAttempt.lesson_id, QuizAttempt.quiz_id)
        .subquery()
    )
    answered = (
        sa.select(sa.func.count())
        .where(per_question.c.student_id == Student.id)
        .correlate(Student)
        .scalar_subquery()
    )
    right = (
        sa.select(sa.func.count())
        .where(per_question.c.student_id == Student.id, per_question.c.right)
        .correlate(Student)
        .scalar_subquery()
    )
    rows = session.execute(
        sa.select(
            Student.id,
            Student.external_id,
            Student.name,
            Student.email,
            lessons,
            answered,
            right,
            Student.first_seen_at,
            Student.last_seen_at,
        )
        .where(_LEARNER)
        .order_by(*_BY_STUDENT)
    )
    return _csv(
        [
            "student_id",
            "user_id",
            "name",
            "email",
            "lessons_completed",
            "questions_answered",
            "questions_right",
            "first_seen",
            "last_active",
        ],
        ([*row[:7], row[7].isoformat(), row[8].isoformat()] for row in rows),
    )


def lessons_csv(session: Session) -> str:
    """One row per lesson a student completed."""
    rows = session.execute(
        sa.select(
            Student.id,
            Student.external_id,
            Student.name,
            LessonProgress.lesson_id,
            LessonProgress.completed_at,
        )
        .join(LessonProgress, LessonProgress.student_id == Student.id)
        .where(_LEARNER)
        .order_by(*_BY_STUDENT, LessonProgress.lesson_id)
    )
    return _csv(
        ["student_id", "user_id", "name", "lesson_id", "completed_at"],
        ([*row[:4], row[4].isoformat()] for row in rows),
    )


def answers_csv(session: Session) -> str:
    """One row per answer a student gave, numbered in the order they gave them."""
    attempt = sa.func.row_number().over(
        partition_by=(QuizAttempt.student_id, QuizAttempt.lesson_id, QuizAttempt.quiz_id),
        order_by=QuizAttempt.id,
    )
    rows = session.execute(
        sa.select(
            Student.id,
            Student.external_id,
            Student.name,
            QuizAttempt.lesson_id,
            QuizAttempt.quiz_id,
            attempt,
            QuizAttempt.answer,
            QuizAttempt.correct,
            QuizAttempt.created_at,
        )
        .join(QuizAttempt, QuizAttempt.student_id == Student.id)
        .where(_LEARNER)
        .order_by(*_BY_STUDENT, QuizAttempt.lesson_id, QuizAttempt.quiz_id, QuizAttempt.id)
    )
    return _csv(
        [
            "student_id",
            "user_id",
            "name",
            "lesson_id",
            "question_id",
            "attempt",
            "answer",
            "right",
            "answered_at",
        ],
        ([*row[:7], "yes" if row[7] else "no", row[8].isoformat()] for row in rows),
    )


def exercises_csv(session: Session) -> str:
    """One row per exercise a student has reported, from the codes they pasted in."""
    rows = session.execute(
        sa.select(
            Student.id,
            Student.external_id,
            Student.name,
            ExerciseResult.module,
            ExerciseResult.exercise,
            ExerciseResult.passed,
            ExerciseResult.reported_at,
        )
        .join(ExerciseResult, ExerciseResult.student_id == Student.id)
        .where(_LEARNER)
        .order_by(*_BY_STUDENT, ExerciseResult.module, ExerciseResult.exercise)
    )
    return _csv(
        ["student_id", "user_id", "name", "module", "exercise", "passed", "reported_at"],
        ([*row[:5], "yes" if row[5] else "no", row[6].isoformat()] for row in rows),
    )


EXPORTS: dict[str, Callable[[Session], str]] = {
    "students": students_csv,
    "lessons": lessons_csv,
    "answers": answers_csv,
    "exercises": exercises_csv,
}
