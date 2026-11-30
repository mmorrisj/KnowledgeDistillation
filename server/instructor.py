"""The class summary the instructor page shows."""

from __future__ import annotations

from collections import defaultdict

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import aggregate_order_by
from sqlalchemy.orm import Session

from server.db import LessonProgress, QuizAttempt, Student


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
            }
            for student in students
        ],
        "questions": [
            {"lessonId": lesson_id, "quizId": quiz_id, **counts}
            for (lesson_id, quiz_id), counts in sorted(questions.items())
        ],
    }
