from datetime import datetime

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from server.auth import Identity
from server.db import QuizAttempt, Student
from server.progress import (
    MAX_ATTEMPTS_PER_QUIZ,
    TooManyAttempts,
    complete_lesson,
    load_progress,
    record_quiz,
    touch_student,
)

ADA = Identity("u-1", "Ada", "ada@example.test", False)
LESSON = "01-foundations/01-why-distill"


@pytest.fixture
def session(engine):
    with Session(engine) as session:
        yield session


def test_student_is_created_once_and_kept_up_to_date(session):
    first = touch_student(session, ADA)
    session.commit()
    seen = session.get(Student, first).last_seen_at
    again = touch_student(session, Identity("u-1", "Ada L.", None, False))
    session.commit()
    session.expire_all()
    assert again == first
    assert session.scalar(sa.select(sa.func.count()).select_from(Student)) == 1
    student = session.get(Student, first)
    assert (student.external_id, student.name, student.email) == ("u-1", "Ada L.", None)
    assert student.last_seen_at >= seen
    assert student.first_seen_at <= student.last_seen_at


def test_completing_twice_keeps_the_first_time(session):
    student = touch_student(session, ADA)
    first = complete_lesson(session, student, LESSON)
    session.commit()
    second = complete_lesson(session, student, LESSON)
    session.commit()
    assert isinstance(first, datetime) and first.tzinfo is not None
    assert second == first


def test_quiz_record_counts_attempts_and_remembers_success(session):
    student = touch_student(session, ADA)
    assert record_quiz(session, student, LESSON, "q1", "wrong one", False) == {
        "attempts": 1,
        "correct": False,
        "lastAnswer": "wrong one",
    }
    assert record_quiz(session, student, LESSON, "q1", "right one", True)["correct"] is True
    assert record_quiz(session, student, LESSON, "q1", "wrong again", False) == {
        "attempts": 3,
        "correct": True,
        "lastAnswer": "wrong again",
    }
    session.commit()
    assert session.scalar(sa.select(sa.func.count()).select_from(QuizAttempt)) == 3


def test_load_progress_has_the_shape_the_site_expects(session):
    student = touch_student(session, ADA)
    assert load_progress(session, student) == {"lessons": {}, "quizzes": {}}
    done = complete_lesson(session, student, LESSON)
    record_quiz(session, student, LESSON, "q1", "a", False)
    record_quiz(session, student, LESSON, "q1", "b", True)
    record_quiz(session, student, LESSON, "sort:0", "c", False)
    session.commit()
    progress = load_progress(session, student)
    assert progress == {
        "lessons": {LESSON: {"completedAt": done.isoformat()}},
        "quizzes": {
            f"{LESSON}#q1": {"attempts": 2, "correct": True, "lastAnswer": "b"},
            f"{LESSON}#sort:0": {"attempts": 1, "correct": False, "lastAnswer": "c"},
        },
    }
    parsed = datetime.fromisoformat(progress["lessons"][LESSON]["completedAt"])
    assert parsed.tzinfo is not None


def test_students_do_not_see_each_other(session):
    ada = touch_student(session, ADA)
    grace = touch_student(session, Identity("u-2", "Grace", None, False))
    assert ada != grace
    complete_lesson(session, ada, LESSON)
    record_quiz(session, ada, LESSON, "q1", "a", True)
    record_quiz(session, grace, LESSON, "q1", "z", False)
    session.commit()
    assert load_progress(session, grace) == {
        "lessons": {},
        "quizzes": {f"{LESSON}#q1": {"attempts": 1, "correct": False, "lastAnswer": "z"}},
    }
    assert load_progress(session, ada)["quizzes"][f"{LESSON}#q1"]["lastAnswer"] == "a"


def test_attempts_per_question_are_capped(session):
    student = touch_student(session, ADA)
    for _ in range(MAX_ATTEMPTS_PER_QUIZ):
        record_quiz(session, student, LESSON, "q1", "a", False)
    with pytest.raises(TooManyAttempts):
        record_quiz(session, student, LESSON, "q1", "a", True)
    assert record_quiz(session, student, LESSON, "q2", "a", True)["attempts"] == 1
    session.commit()
    assert load_progress(session, student)["quizzes"][f"{LESSON}#q1"]["attempts"] == 100
