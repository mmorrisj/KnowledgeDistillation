"""Instructor routes. Mounted only when tracking is on."""

from collections.abc import Callable
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response
from sqlalchemy.orm import Session, sessionmaker

from server.auth import Identity
from server.instructor import load_summary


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

    return router
