"""Tables for tracking mode, and the checks the server runs on the database at start-up.

Imported only when tracking is on, so a site with tracking off needs no database driver.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import sqlalchemy as sa
from sqlalchemy import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

MIGRATIONS = Path(__file__).parent / "migrations"


class Base(DeclarativeBase):
    pass


def _now() -> Mapped[datetime]:
    return mapped_column(sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now())


class Student(Base):
    __tablename__ = "students"

    id: Mapped[int] = mapped_column(sa.BigInteger, sa.Identity(), primary_key=True)
    external_id: Mapped[str] = mapped_column(sa.Text, unique=True)  # the token's user ID
    name: Mapped[str | None] = mapped_column(sa.Text)
    email: Mapped[str | None] = mapped_column(sa.Text)
    # From the person's latest token. Instructors are left out of the class summary.
    is_instructor: Mapped[bool] = mapped_column(sa.Boolean, server_default=sa.false())
    first_seen_at: Mapped[datetime] = _now()
    last_seen_at: Mapped[datetime] = _now()


class LessonProgress(Base):
    __tablename__ = "lesson_progress"

    student_id: Mapped[int] = mapped_column(
        sa.BigInteger, sa.ForeignKey("students.id", ondelete="CASCADE"), primary_key=True
    )
    lesson_id: Mapped[str] = mapped_column(sa.Text, primary_key=True)
    completed_at: Mapped[datetime] = _now()


class QuizAttempt(Base):
    __tablename__ = "quiz_attempts"
    __table_args__ = (
        sa.Index("quiz_attempts_student_quiz", "student_id", "lesson_id", "quiz_id"),
        sa.Index("quiz_attempts_quiz", "lesson_id", "quiz_id"),
    )

    id: Mapped[int] = mapped_column(sa.BigInteger, sa.Identity(), primary_key=True)
    student_id: Mapped[int] = mapped_column(
        sa.BigInteger, sa.ForeignKey("students.id", ondelete="CASCADE")
    )
    lesson_id: Mapped[str] = mapped_column(sa.Text)
    quiz_id: Mapped[str] = mapped_column(sa.Text)
    answer: Mapped[str] = mapped_column(sa.Text)
    correct: Mapped[bool] = mapped_column(sa.Boolean)
    created_at: Mapped[datetime] = _now()


class ExerciseResult(Base):
    """One exercise a student has reported, from a completion code they pasted in."""

    __tablename__ = "exercise_results"

    student_id: Mapped[int] = mapped_column(
        sa.BigInteger, sa.ForeignKey("students.id", ondelete="CASCADE"), primary_key=True
    )
    module: Mapped[str] = mapped_column(sa.Text, primary_key=True)
    exercise: Mapped[str] = mapped_column(sa.Text, primary_key=True)
    passed: Mapped[bool] = mapped_column(sa.Boolean)
    reported_at: Mapped[datetime] = _now()


def make_engine(url: str) -> Engine:
    # pool_pre_ping replaces connections the database closed while the server sat idle.
    return sa.create_engine(url, pool_pre_ping=True, connect_args={"connect_timeout": 5})


def newest_revision() -> str:
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS))
    return ScriptDirectory.from_config(config).get_current_head()


def schema_problems(engine: Engine) -> list[str]:
    """Why the database cannot be used as it is. Empty means it is ready."""
    from alembic.runtime.migration import MigrationContext

    try:
        with engine.connect() as connection:
            current = MigrationContext.configure(connection).get_current_revision()
    except sa.exc.SQLAlchemyError as error:
        # The driver's message can include the address, which may hold a password.
        return [f"Could not connect to the database at DATABASE_URL ({type(error).__name__})."]
    if current != newest_revision():
        return ["The database tables are missing or out of date. Run `make migrate`."]
    return []
