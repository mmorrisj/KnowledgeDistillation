"""Instructor routes. Mounted only when tracking is on."""

from collections.abc import Callable
from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Response
from sqlalchemy.orm import Session, sessionmaker

from server.auth import Identity
from server.instructor import load_student, load_summary
from server.instructor_export import EXPORTS


def build_instructor_router(
    current_identity: Callable[..., Identity], sessions: sessionmaker[Session]
) -> APIRouter:
    def instructor(who: Annotated[Identity, Depends(current_identity)]) -> Identity:
        if not who.is_instructor:
            raise HTTPException(status_code=403, detail="This page is for instructors.")
        return who

    router = APIRouter(prefix="/instructor", dependencies=[Depends(instructor)])

    @router.get("/summary")
    def summary(response: Response) -> dict:
        response.headers["Cache-Control"] = "no-store"
        # Read-only, and the instructor is not added to the students table by looking.
        with sessions() as session:
            return load_summary(session)

    @router.get("/students/{student_id}")
    def one_student(response: Response, student_id: Annotated[int, Path(ge=1, le=2**62)]) -> dict:
        response.headers["Cache-Control"] = "no-store"
        with sessions() as session:
            found = load_student(session, student_id)
        if found is None:
            raise HTTPException(status_code=404, detail="No such student.")
        return found

    @router.get("/export/{name}.csv")
    def export(name: str) -> Response:
        """A CSV file of the class: `students`, `lessons` or `answers`."""
        make = EXPORTS.get(name)
        if make is None:
            raise HTTPException(status_code=404, detail="No such export.")
        with sessions() as session:
            text = make(session)
        filename = f"kd-course-{name}-{date.today().isoformat()}.csv"
        return Response(
            # The byte-order mark makes spreadsheet programs read accented names correctly.
            content="\ufeff" + text,
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Cache-Control": "no-store",
            },
        )

    return router
