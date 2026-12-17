from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from server.config import Settings
from server.main import create_app


@pytest.fixture
def tmp_dist(tmp_path: Path) -> Path:
    dist = tmp_path / "dist"
    (dist / "modules" / "x").mkdir(parents=True)
    (dist / "index.html").write_text("<html><body>home</body></html>")
    (dist / "404.html").write_text("<html><body>Page not found</body></html>")
    (dist / "modules" / "x" / "index.html").write_text("<html><body>lesson x</body></html>")
    return dist


@pytest.fixture
def client(tmp_dist: Path) -> TestClient:
    return TestClient(create_app(Settings(site_dist=tmp_dist)))


ISSUER = "https://issuer.test"
AUDIENCE = "kd-course"
HEADER = "X-Auth-Token"


def _new_key():
    from cryptography.hazmat.primitives.asymmetric import rsa

    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _public_pem(key) -> bytes:
    from cryptography.hazmat.primitives import serialization

    return key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )


@pytest.fixture(scope="session")
def signing_key():
    return _new_key()


@pytest.fixture(scope="session")
def other_key():
    return _new_key()


@pytest.fixture
def public_key_file(signing_key, tmp_path: Path) -> Path:
    path = tmp_path / "public.pem"
    path.write_bytes(_public_pem(signing_key))
    return path


@pytest.fixture
def auth_settings(tmp_dist: Path, public_key_file: Path) -> Settings:
    return Settings(
        _env_file=None,
        site_dist=tmp_dist,
        tracking_enabled=True,
        auth_header_name=HEADER,
        auth_issuer=ISSUER,
        auth_audience=AUDIENCE,
        auth_public_key_file=public_key_file,
    )


@pytest.fixture
def make_token(signing_key):
    """Sign a token valid for five minutes. Pass a claim as None to leave it out."""
    import time

    import jwt

    def make(key=None, algorithm: str = "RS256", headers: dict | None = None, **claims) -> str:
        now = int(time.time())
        payload = {
            "iss": ISSUER,
            "aud": AUDIENCE,
            "exp": now + 300,
            "sub": "u-1",
            "name": "Ada",
            "email": "ada@example.test",
        }
        payload.update(claims)
        payload = {k: v for k, v in payload.items() if v is not None}
        return jwt.encode(payload, key or signing_key, algorithm=algorithm, headers=headers)

    return make


def alembic_config(url: str):
    from alembic.config import Config

    config = Config(str(Path(__file__).parents[2] / "alembic.ini"))
    config.set_main_option("script_location", str(Path(__file__).parents[2] / "server/migrations"))
    config.set_main_option("sqlalchemy.url", url)
    return config


@pytest.fixture(scope="session")
def database_url() -> str:
    """A throwaway Postgres database. Tests that need one are skipped without it."""
    import os

    url = os.environ.get("KD_COURSE_TEST_DATABASE_URL")
    if not url:
        pytest.skip("KD_COURSE_TEST_DATABASE_URL is not set")
    return url


@pytest.fixture(scope="session")
def migrated(database_url: str) -> str:
    from alembic import command

    command.downgrade(alembic_config(database_url), "base")
    command.upgrade(alembic_config(database_url), "head")
    return database_url


@pytest.fixture
def engine(migrated: str):
    import sqlalchemy as sa

    from server.db import make_engine

    engine = make_engine(migrated)
    with engine.begin() as connection:
        connection.execute(
            sa.text(
                "TRUNCATE students, lesson_progress, quiz_attempts, exercise_results "
                "RESTART IDENTITY"
            )
        )
    yield engine
    engine.dispose()


@pytest.fixture
def tracked_settings(auth_settings: Settings, engine, migrated: str) -> Settings:
    """Complete tracking settings, with an empty migrated database."""
    return auth_settings.model_copy(update={"database_url": migrated})
