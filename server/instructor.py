"""The class summary the instructor page shows."""

from __future__ import annotations

from collections import defaultdict

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import aggregate_order_by
from sqlalchemy.orm import Session

from kd_course.exercises.codes import MODULES
from server.db import ExerciseResult, LessonProgress, QuizAttempt, Student
from server.progress import load_exercises


def load_summary(session: Session) -> dict:
    """Every student's completed lessons, and how the class did on each question.

    Instructors read lessons and try questions too; they are not part of the class.
    """
    learner = Student.is_instructor.is_(False)
    lessons: dict[int, dict[str, str]] = defaultdict(dict)
    for student_id, lesson_id, completed_at in session.execute(
        sa.select(LessonProgress.student_id, LessonProgress.lesson_id, LessonProgress.completed_at)
        .join(Student, Student.id == LessonProgress.student_id)
        .where(learner)
    ):
        lessons[student_id][lesson_id] = completed_at.isoformat()

    # One row per student per question: how many tries, right in the end, right on the first try.
    first_try = sa.func.array_agg(aggregate_order_by(QuizAttempt.correct, QuizAttempt.id))[1]
    answered: dict[int, int] = defaultdict(int)
    correct: dict[int, int] = defaultdict(int)
    questions: dict[tuple[str, str], dict[str, int]] = {}
    for student_id, lesson_id, quiz_id, attempts, eventually, first in session.execute(
        sa.select(
            QuizAttempt.student_id,
            QuizAttempt.lesson_id,
            QuizAttempt.quiz_id,
            sa.func.count(),
            sa.func.bool_or(QuizAttempt.correct),
            first_try,
        )
        .join(Student, Student.id == QuizAttempt.student_id)
        .where(learner)
        .group_by(QuizAttempt.student_id, QuizAttempt.lesson_id, QuizAttempt.quiz_id)
    ):
        answered[student_id] += 1
        correct[student_id] += bool(eventually)
        question = questions.setdefault(
            (lesson_id, quiz_id),
            {"students": 0, "correctFirstTry": 0, "correctEventually": 0, "attempts": 0},
        )
        question["students"] += 1
        question["correctFirstTry"] += bool(first)
        question["correctEventually"] += bool(eventually)
        question["attempts"] += attempts

    exercises: dict[int, dict[str, list[str]]] = defaultdict(dict)
    for student_id, module, exercise in session.execute(
        sa.select(ExerciseResult.student_id, ExerciseResult.module, ExerciseResult.exercise)
        .join(Student, Student.id == ExerciseResult.student_id)
        .where(learner, ExerciseResult.passed)
    ):
        exercises[student_id].setdefault(module, []).append(exercise)

    students = session.scalars(
        sa.select(Student)
        .where(learner)
        .order_by(Student.name.asc().nulls_last(), Student.external_id)
    )
    return {
        "students": [
            {
                "id": student.id,
                "userId": student.external_id,
                "name": student.name,
                "email": student.email,
                "firstSeenAt": student.first_seen_at.isoformat(),
                "lastSeenAt": student.last_seen_at.isoformat(),
                "lessons": lessons.get(student.id, {}),
                "questionsAnswered": answered.get(student.id, 0),
                "questionsCorrect": correct.get(student.id, 0),
                "exercises": _in_notebook_order(exercises.get(student.id, {})),
            }
            for student in students
        ],
        "exerciseModules": exercise_modules(),
        "questions": [
            {"lessonId": lesson_id, "quizId": quiz_id, **counts}
            for (lesson_id, quiz_id), counts in sorted(questions.items())
        ],
    }


def exercise_modules() -> list[dict]:
    """Every module's exercises, in order, so the page knows what could have been reported."""
    return [{"module": module, "exercises": list(names)} for module, names in MODULES.items()]


def _in_notebook_order(passed: dict[str, list[str]]) -> dict[str, list[str]]:
    """Passed exercise names per module, modules and names in the course's order."""
    return {
        module: [name for name in names if name in passed[module]]
        for module, names in MODULES.items()
        if module in passed
    }


def load_student(session: Session, student_id: int) -> dict | None:
    """One student's completed lessons and every answer they gave. None if there is no such student.

    An instructor's own record is not a student's, so asking for it also gives None.
    """
    student = session.get(Student, student_id)
    if student is None or student.is_instructor:
        return None

    lessons = session.execute(
        sa.select(LessonProgress.lesson_id, LessonProgress.completed_at)
        .where(LessonProgress.student_id == student_id)
        .order_by(LessonProgress.lesson_id)
    )
    questions: dict[tuple[str, str], list[dict]] = {}
    for attempt in session.scalars(
        sa.select(QuizAttempt)
        .where(QuizAttempt.student_id == student_id)
        .order_by(QuizAttempt.lesson_id, QuizAttempt.quiz_id, QuizAttempt.id)
    ):
        questions.setdefault((attempt.lesson_id, attempt.quiz_id), []).append(
            {
                "answer": attempt.answer,
                "correct": attempt.correct,
                "at": attempt.created_at.isoformat(),
            }
        )
    return {
        "student": {
            "id": student.id,
            "userId": student.external_id,
            "name": student.name,
            "email": student.email,
            "firstSeenAt": student.first_seen_at.isoformat(),
            "lastSeenAt": student.last_seen_at.isoformat(),
        },
        "lessons": {lesson_id: completed_at.isoformat() for lesson_id, completed_at in lessons},
        "exercises": load_exercises(session, student_id),
        "exerciseModules": exercise_modules(),
        "questions": [
            {
                "lessonId": lesson_id,
                "quizId": quiz_id,
                "correctFirstTry": answers[0]["correct"],
                "correctEventually": any(answer["correct"] for answer in answers),
                "answers": answers,
            }
            for (lesson_id, quiz_id), answers in questions.items()
        ],
    }
