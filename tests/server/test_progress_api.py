import pytest
import sqlalchemy as sa
from alembic import command
from fastapi.testclient import TestClient

from server.main import TrackingConfigError, create_app
from tests.server.conftest import alembic_config

HEADER = "X-Auth-Token"
LESSON = "01-foundations/01-why-distill"
WRITE = {"X-KD-Course": "1"}


@pytest.fixture
def app_client(tracked_settings):
    with TestClient(create_app(tracked_settings)) as client:
        yield client


@pytest.fixture
def ada(make_token):
    return {HEADER: make_token()}


@pytest.fixture
def grace(make_token):
    return {HEADER: make_token(sub="u-2", name="Grace", email=None)}


def count(engine, table: str) -> int:
    with engine.connect() as connection:
        return connection.execute(sa.text(f"SELECT count(*) FROM {table}")).scalar_one()


def test_round_trip(app_client, ada):
    empty = app_client.get("/api/progress", headers=ada)
    assert empty.status_code == 200
    assert empty.json() == {"lessons": {}, "quizzes": {}}
    assert empty.headers["cache-control"] == "no-store"

    done = app_client.post(
        "/api/progress/lessons", json={"lesson_id": LESSON}, headers={**ada, **WRITE}
    )
    assert done.status_code == 200
    completed_at = done.json()["completedAt"]
    again = app_client.post(
        "/api/progress/lessons", json={"lesson_id": LESSON}, headers={**ada, **WRITE}
    )
    assert again.json() == {"completedAt": completed_at}

    quiz = {"lesson_id": LESSON, "quiz_id": "q1", "answer": "Temperature", "correct": False}
    first = app_client.post("/api/progress/quizzes", json=quiz, headers={**ada, **WRITE})
    assert first.status_code == 200
    assert first.json() == {"attempts": 1, "correct": False, "lastAnswer": "Temperature"}
    app_client.post(
        "/api/progress/quizzes",
        json={**quiz, "answer": "Top-k", "correct": True},
        headers={**ada, **WRITE},
    )

    assert app_client.get("/api/progress", headers=ada).json() == {
        "lessons": {LESSON: {"completedAt": completed_at}},
        "quizzes": {f"{LESSON}#q1": {"attempts": 2, "correct": True, "lastAnswer": "Top-k"}},
    }


def test_every_route_needs_a_token(app_client, engine):
    assert app_client.get("/api/progress").status_code == 401
    for path, body in [
        ("/api/progress/lessons", {"lesson_id": LESSON}),
        (
            "/api/progress/quizzes",
            {"lesson_id": LESSON, "quiz_id": "q1", "answer": "a", "correct": True},
        ),
    ]:
        assert app_client.post(path, json=body, headers=WRITE).status_code == 401
    assert count(engine, "students") == 0


def test_writes_need_the_site_header(app_client, ada, engine):
    """A cross-site form post carries the token (the host adds it) but cannot add this header."""
    lessons = app_client.post("/api/progress/lessons", json={"lesson_id": LESSON}, headers=ada)
    quizzes = app_client.post(
        "/api/progress/quizzes",
        json={"lesson_id": LESSON, "quiz_id": "q1", "answer": "a", "correct": True},
        headers={**ada, "X-KD-Course": "0"},
    )
    assert lessons.status_code == 403
    assert quizzes.status_code == 403
    assert count(engine, "lesson_progress") == 0
    assert count(engine, "quiz_attempts") == 0
    assert app_client.get("/api/progress", headers=ada).status_code == 200  # reads are fine


def test_form_posts_are_refused(app_client, ada, engine):
    response = app_client.post(
        "/api/progress/lessons", data={"lesson_id": LESSON}, headers={**ada, **WRITE}
    )
    assert response.status_code == 422
    assert count(engine, "lesson_progress") == 0


@pytest.mark.parametrize(
    "lesson_id",
    ["", "../etc/passwd", "Has Spaces", "UPPER/case", "a" * 121, "x#y", "/leading", 5, None],
)
def test_bad_lesson_ids_are_refused(app_client, ada, engine, lesson_id):
    response = app_client.post(
        "/api/progress/lessons", json={"lesson_id": lesson_id}, headers={**ada, **WRITE}
    )
    assert response.status_code == 422
    assert count(engine, "lesson_progress") == 0


@pytest.mark.parametrize(
    "change",
    [
        {"quiz_id": ""},
        {"quiz_id": "has#hash"},
        {"quiz_id": "q" * 121},
        {"quiz_id": "a b"},
        {"lesson_id": "Bad Lesson"},
        {"answer": "x" * 2001},
        {"answer": 7},
        {"correct": "yes"},
        {"correct": 1},
        {"correct": None},
    ],
)
def test_bad_quiz_bodies_are_refused(app_client, ada, engine, change):
    body = {"lesson_id": LESSON, "quiz_id": "q1", "answer": "a", "correct": True, **change}
    response = app_client.post("/api/progress/quizzes", json=body, headers={**ada, **WRITE})
    assert response.status_code == 422
    assert count(engine, "quiz_attempts") == 0


def test_missing_fields_are_refused(app_client, ada):
    for body in [{}, {"lesson_id": LESSON}, {"lesson_id": LESSON, "quiz_id": "q1", "answer": "a"}]:
        response = app_client.post("/api/progress/quizzes", json=body, headers={**ada, **WRITE})
        assert response.status_code == 422


def test_odd_but_valid_text_is_stored_as_is(app_client, ada):
    answer = "'; DROP TABLE students; -- é中\U0001f600 <script>"
    body = {"lesson_id": LESSON, "quiz_id": "sort.v2:10_a-b", "answer": answer, "correct": False}
    response = app_client.post("/api/progress/quizzes", json=body, headers={**ada, **WRITE})
    assert response.json()["lastAnswer"] == answer
    quizzes = app_client.get("/api/progress", headers=ada).json()["quizzes"]
    assert quizzes[f"{LESSON}#sort.v2:10_a-b"]["lastAnswer"] == answer


def test_the_student_is_the_token_holder_not_the_body(app_client, ada, grace, engine):
    body = {"lesson_id": LESSON, "student_id": 999, "user_id": "u-2", "external_id": "u-2"}
    response = app_client.post("/api/progress/lessons", json=body, headers={**ada, **WRITE})
    assert response.status_code == 422  # unknown fields are refused outright
    app_client.post("/api/progress/lessons", json={"lesson_id": LESSON}, headers={**ada, **WRITE})
    assert app_client.get("/api/progress", headers=grace).json()["lessons"] == {}
    assert list(app_client.get("/api/progress", headers=ada).json()["lessons"]) == [LESSON]
    assert count(engine, "students") == 2


def test_attempt_cap_is_a_429(app_client, ada):
    body = {"lesson_id": LESSON, "quiz_id": "q1", "answer": "a", "correct": False}
    for _ in range(100):
        ok = app_client.post("/api/progress/quizzes", json=body, headers={**ada, **WRITE})
        assert ok.status_code == 200
    capped = app_client.post("/api/progress/quizzes", json=body, headers={**ada, **WRITE})
    assert capped.status_code == 429


def test_name_and_email_follow_the_token(app_client, make_token, engine):
    app_client.get("/api/progress", headers={HEADER: make_token()})
    app_client.get("/api/progress", headers={HEADER: make_token(name="Ada L.", email=None)})
    with engine.connect() as connection:
        rows = connection.execute(sa.text("SELECT external_id, name, email FROM students")).all()
    assert rows == [("u-1", "Ada L.", None)]


def test_tracking_off_has_no_progress_routes_and_needs_no_database(client):
    assert client.get("/api/progress").status_code == 404
    # No such route: the only thing at this address is the read-only site.
    assert client.post("/api/progress/lessons", json={"lesson_id": LESSON}).status_code == 405


def test_tracking_on_needs_a_database_address(auth_settings):
    with pytest.raises(TrackingConfigError) as error:
        create_app(auth_settings)
    assert "DATABASE_URL" in str(error.value)


def test_tracking_on_reports_every_problem_at_once(auth_settings):
    with pytest.raises(TrackingConfigError) as error:
        create_app(auth_settings.model_copy(update={"auth_issuer": ""}))
    assert "DATABASE_URL" in str(error.value) and "AUTH_ISSUER" in str(error.value)


def test_tracking_on_refuses_an_unreachable_database(auth_settings):
    url = "postgresql+psycopg://kd:s3cret@127.0.0.1:1/nowhere"
    with pytest.raises(TrackingConfigError) as error:
        create_app(auth_settings.model_copy(update={"database_url": url}))
    assert "connect" in str(error.value)
    assert "s3cret" not in str(error.value)


def test_tracking_on_refuses_an_unmigrated_database(tracked_settings, migrated):
    try:
        command.downgrade(alembic_config(migrated), "base")
        with pytest.raises(TrackingConfigError) as error:
            create_app(tracked_settings)
        assert "make migrate" in str(error.value)
    finally:
        command.upgrade(alembic_config(migrated), "head")


def test_tracking_off_loads_no_database_code(tmp_dist):
    import subprocess
    import sys

    code = (
        "import sys; from server.config import Settings; from server.main import create_app; "
        f"create_app(Settings(_env_file=None, site_dist={str(tmp_dist)!r})); "
        "print(sorted(m for m in sys.modules if m.split('.')[0] in "
        "{'sqlalchemy', 'psycopg', 'alembic'}))"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"
