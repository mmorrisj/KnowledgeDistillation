"""FastAPI app: a small API plus the built lesson site."""

import logging
import sys

import uvicorn
from fastapi import APIRouter, FastAPI, HTTPException, Request, Response

from server.auth import Identity, InvalidToken, KeysUnavailable, TokenVerifier
from server.config import Settings
from server.static import SiteNotBuiltError, mount_site

logger = logging.getLogger("kd_course.server")


class TrackingConfigError(RuntimeError):
    """Tracking is on but the token settings are missing or wrong."""


def build_verifier(settings: Settings) -> TokenVerifier | None:
    """The token checker when tracking is on, None when it is off.

    Refuses to continue with tracking on and settings missing, so the server can
    never run in a mode that trusts tokens it has not verified.
    """
    if not settings.tracking_enabled:
        return None
    problems = settings.auth_problems()
    if not problems:
        try:
            return TokenVerifier(settings)
        except (ValueError, TypeError) as error:
            problems = [f"AUTH_PUBLIC_KEY_FILE does not hold a PEM public key ({error})."]
    lines = "\n".join(f"  - {problem}" for problem in problems)
    raise TrackingConfigError(
        f"TRACKING_ENABLED is on, but the token settings are not ready:\n{lines}"
    )


def build_api(settings: Settings, verifier: TokenVerifier | None) -> APIRouter:
    api = APIRouter(prefix="/api")

    def current_identity(request: Request) -> Identity:
        try:
            return verifier.verify(request.headers.get(settings.auth_header_name.strip()))
        except InvalidToken as error:
            logger.warning("Rejected a request to %s: %s", request.url.path, error)
            raise HTTPException(status_code=401, detail="Not authenticated.") from error
        except KeysUnavailable as error:
            logger.error("Cannot check tokens: %s", error)
            raise HTTPException(
                status_code=503, detail="Sign-in checks are unavailable. Try again shortly."
            ) from error

    @api.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @api.get("/config")
    def config() -> dict[str, bool]:
        return {"tracking_enabled": settings.tracking_enabled}

    if verifier is not None:

        @api.get("/me")
        def me(request: Request, response: Response) -> dict[str, str | bool | None]:
            identity = current_identity(request)
            response.headers["Cache-Control"] = "no-store"
            return {
                "user_id": identity.user_id,
                "name": identity.name,
                "email": identity.email,
                "is_instructor": identity.is_instructor,
            }

    return api


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    verifier = build_verifier(settings)
    app = FastAPI(title="Knowledge Distillation Course", docs_url=None, redoc_url=None)
    app.include_router(build_api(settings, verifier))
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
