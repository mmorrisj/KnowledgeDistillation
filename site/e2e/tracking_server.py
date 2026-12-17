"""Serve the built site with instructor tracking on, for the browser test.

Makes a throwaway signing key, writes tokens for one student and one instructor next to this file,
prepares the test database, and starts the real server. Not for production use.
"""

import os
import time
from pathlib import Path

import jwt
import sqlalchemy as sa
import uvicorn
from alembic import command
from alembic.config import Config
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from kd_course.exercises.codes import MODULES, encode
from server.config import Settings
from server.main import create_app

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
HEADER = "X-Test-Identity"
ISSUER = "https://issuer.test"
AUDIENCE = "kd-course-e2e"


def main() -> None:
    database_url = os.environ["KD_COURSE_TEST_DATABASE_URL"]

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_key_file = HERE / ".tracking-public.pem"
    public_key_file.write_bytes(
        key.public_key().public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )
    )
    claims = {
        "iss": ISSUER,
        "aud": AUDIENCE,
        "exp": int(time.time()) + 3600,
        "sub": "e2e-student",
        "name": "Test Student",
    }
    (HERE / ".tracking-token").write_text(jwt.encode(claims, key, algorithm="RS256"))
    teacher = {
        **claims,
        "sub": "e2e-instructor",
        "name": "Test Instructor",
        "roles": ["instructor"],
    }
    (HERE / ".tracking-instructor-token").write_text(jwt.encode(teacher, key, algorithm="RS256"))

    # A completion code as an exercise notebook would print it: two of Module 3's three pass.
    passed = {name: name != "kl_divergence" for name in MODULES["03-white-box"]}
    (HERE / ".tracking-code").write_text(encode("03-white-box", passed))

    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "server/migrations"))
    config.set_main_option("sqlalchemy.url", database_url)
    command.upgrade(config, "head")
    engine = sa.create_engine(database_url)
    with engine.begin() as connection:
        connection.execute(
            sa.text(
                "TRUNCATE students, lesson_progress, quiz_attempts, exercise_results "
                "RESTART IDENTITY"
            )
        )
    engine.dispose()

    settings = Settings(
        _env_file=None,
        site_dist=ROOT / "site/dist",
        tracking_enabled=True,
        database_url=database_url,
        auth_header_name=HEADER,
        auth_issuer=ISSUER,
        auth_audience=AUDIENCE,
        auth_public_key_file=public_key_file,
        instructor_claim="roles",
        instructor_claim_value="instructor",
    )
    uvicorn.run(create_app(settings), host="127.0.0.1", port=int(os.environ.get("PORT", "8124")))


if __name__ == "__main__":
    main()
