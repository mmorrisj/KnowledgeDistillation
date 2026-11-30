"""FastAPI app: a small API plus the built lesson site."""

import logging
import sys
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated, Any

import uvicorn
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response

from server.auth import Identity, InvalidToken, KeysUnavailable, TokenVerifier
from server.config import Settings
from server.static import SiteNotBuiltError, mount_site

logger = logging.getLogger("kd_course.server")


class TrackingConfigError(RuntimeError):
    """Tracking is on but its settings or its database are not ready."""


@dataclass
class Tracking:
    """What the server needs when tracking is on."""

    verifier: TokenVerifier
    engine: Any  # sqlalchemy.Engine; not imported here so tracking off needs no database driver


def build_tracking(settings: Settings) -> Tracking | None:
    """The token checker and database when tracking is on, None when it is off.

    Refuses to continue with tracking on and anything missing, so the server can never
    run in a mode that trusts unverified tokens or silently drops progress.
    """
    if not settings.tracking_enabled:
        return None
    problems = settings.auth_problems()
    verifier = None
    if not problems:
        try:
            verifier = TokenVerifier(settings)
        except (ValueError, TypeError) as error:
            problems.append(f"AUTH_PUBLIC_KEY_FILE does not hold a PEM public key ({error}).")

    engine = None
    database_problems = settings.database_problems()
    if not database_problems:
        from server.db import make_engine, schema_problems

        engine = make_engine(settings.database_url.strip())
        database_problems = schema_problems(engine)
    problems += database_problems

    if problems:
        if engine is not None:
            engine.dispose()
        lines = "\n".join(f"  - {problem}" for problem in problems)
        raise TrackingConfigError(f"TRACKING_ENABLED is on, but tracking is not ready:\n{lines}")
    return Tracking(verifier=verifier, engine=engine)


def identity_dependency(settings: Settings, verifier: TokenVerifier) -> Callable[..., Identity]:
    """A FastAPI dependency that gives the verified caller, or answers 401 or 503."""
    header = settings.auth_header_name.strip()

    def current_identity(request: Request) -> Identity:
        try:
            return verifier.verify(request.headers.get(header))
        except InvalidToken as error:
            logger.warning("Rejected a request to %s: %s", request.url.path, error)
            raise HTTPException(status_code=401, detail="Not authenticated.") from error
        except KeysUnavailable as error:
            logger.error("Cannot check tokens: %s", error)
            raise HTTPException(
                status_code=503, detail="Sign-in checks are unavailable. Try again shortly."
            ) from error

    return current_identity


def build_api(settings: Settings, tracking: Tracking | None) -> APIRouter:
    api = APIRouter(prefix="/api")

    @api.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @api.get("/config")
    def config() -> dict[str, bool]:
        return {"tracking_enabled": settings.tracking_enabled}

    if tracking is not None:
        from sqlalchemy.orm import sessionmaker

        from server.instructor_api import build_instructor_router
        from server.progress_api import build_progress_router

        current_identity = identity_dependency(settings, tracking.verifier)

        @api.get("/me")
        def me(
            response: Response, identity: Annotated[Identity, Depends(current_identity)]
        ) -> dict[str, str | bool | None]:
            response.headers["Cache-Control"] = "no-store"
            return {
                "user_id": identity.user_id,
                "name": identity.name,
                "email": identity.email,
                "is_instructor": identity.is_instructor,
            }

        sessions = sessionmaker(tracking.engine, expire_on_commit=False)
        api.include_router(build_progress_router(current_identity, sessions))
        api.include_router(build_instructor_router(current_identity, sessions))

    return api


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    tracking = build_tracking(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        if tracking is not None:
            tracking.engine.dispose()

    app = FastAPI(
        title="Knowledge Distillation Course", docs_url=None, redoc_url=None, lifespan=lifespan
    )
    app.include_router(build_api(settings, tracking))
    mount_site(app, settings)
    return app


def run() -> None:
    """Console entry point: `kd-course-serve`."""
    settings = Settings()
    try:
        app = create_app(settings)
    except (SiteNotBuiltError, TrackingConfigError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1) from error
    uvicorn.run(app, host=settings.host, port=settings.port)
