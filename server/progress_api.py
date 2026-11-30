"""Progress routes. Mounted only when tracking is on."""

from collections.abc import Callable, Iterator
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictStr
from sqlalchemy.orm import Session, sessionmaker

from server.auth import Identity
from server.progress import (
    TooManyAttempts,
    complete_lesson,
    load_progress,
    record_quiz,
    touch_student,
)

LessonId = Annotated[StrictStr, Field(pattern=r"^[a-z0-9][a-z0-9/_-]{0,119}$")]
QuizId = Annotated[StrictStr, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9:_.-]{0,119}$")]


class LessonDone(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lesson_id: LessonId


class QuizAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lesson_id: LessonId
    quiz_id: QuizId
    answer: Annotated[StrictStr, Field(max_length=2000)]
    correct: StrictBool


def from_this_site(x_kd_course: Annotated[str | None, Header()] = None) -> None:
    """Refuse writes that do not come from the course site's own code.

    The hosting environment adds the token to every request, including one that another
    website tricks the browser into sending. Such a request cannot carry a custom header,
    so requiring one keeps other sites from writing progress in a student's name.
    """
    if x_kd_course != "1":
        raise HTTPException(status_code=403, detail="This request did not come from the site.")


def build_progress_router(
    current_identity: Callable[..., Identity], sessions: sessionmaker[Session]
) -> APIRouter:
    def session() -> Iterator[Session]:
        with sessions() as open_session:
            yield open_session

    def no_store(response: Response) -> None:
        response.headers["Cache-Control"] = "no-store"

    Who = Annotated[Identity, Depends(current_identity)]
    Database = Annotated[Session, Depends(session)]
    router = APIRouter(prefix="/progress", dependencies=[Depends(no_store)])

    @router.get("")
    def read(who: Who, db: Database) -> dict:
        student = touch_student(db, who)
        progress = load_progress(db, student)
        db.commit()
        return progress

    @router.post("/lessons", dependencies=[Depends(from_this_site)])
    def lesson_done(body: LessonDone, who: Who, db: Database) -> dict[str, str]:
        student = touch_student(db, who)
        completed_at = complete_lesson(db, student, body.lesson_id)
        db.commit()
        return {"completedAt": completed_at.isoformat()}

    @router.post("/quizzes", dependencies=[Depends(from_this_site)])
    def quiz_answer(body: QuizAnswer, who: Who, db: Database) -> dict:
        student = touch_student(db, who)
        try:
            record = record_quiz(
                db, student, body.lesson_id, body.quiz_id, body.answer, body.correct
            )
        except TooManyAttempts as error:
            raise HTTPException(
                status_code=429, detail="Too many attempts recorded for this question."
            ) from error
        db.commit()
        return record

    return router
