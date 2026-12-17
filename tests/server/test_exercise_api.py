import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from kd_course.exercises.codes import MODULES, encode
from server.main import create_app

HEADER = "X-Auth-Token"
WRITE = {"X-KD-Course": "1"}
M3 = "03-white-box"


@pytest.fixture
def app_client(tracked_settings):
    settings = tracked_settings.model_copy(
        update={"instructor_claim": "roles", "instructor_claim_value": "instructor"}
    )
    with TestClient(create_app(settings)) as client:
        yield client


@pytest.fixture
def ada(make_token):
    return {HEADER: make_token(sub="u-1", name="Ada", email="ada@example.test")}


@pytest.fixture
def grace(make_token):
    return {HEADER: make_token(sub="u-2", name="Grace", email=None)}


@pytest.fixture
def instructor(make_token):
    return {HEADER: make_token(sub="t-1", name="Teacher", email=None, roles=["instructor"])}


def code(module, *passed):
    return encode(module, {name: True for name in passed})


def paste(client, who, text):
    return client.post("/api/progress/exercises", json={"code": text}, headers={**who, **WRITE})


def test_pasting_a_code_records_it_for_the_student(app_client, ada, grace):
    response = paste(app_client, ada, code(M3, "soften", "kd_loss"))
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.json() == {
        "module": M3,
        "exercises": {"soften": True, "kl_divergence": False, "kd_loss": True},
        "passed": 2,
        "total": 3,
    }
    assert app_client.get("/api/progress/exercises", headers=ada).json() == {
        M3: {"soften": True, "kl_divergence": False, "kd_loss": True}
    }
    assert app_client.get("/api/progress/exercises", headers=grace).json() == {}


def test_a_later_code_adds_but_never_takes_away(app_client, ada):
    paste(app_client, ada, code(M3, "soften", "kd_loss"))
    # A restarted notebook, with less done.
    again = paste(app_client, ada, code(M3, "kl_divergence"))
    assert again.json()["exercises"] == {"soften": True, "kl_divergence": True, "kd_loss": True}
    assert again.json()["passed"] == 3
    same = paste(app_client, ada, code(M3, "kl_divergence"))
    assert same.json()["passed"] == 3


def test_modules_are_kept_apart_and_listed_in_course_order(app_client, ada):
    paste(app_client, ada, code("09-embeddings", "top_neighbours"))
    paste(app_client, ada, code("01-foundations", "weights_gb"))
    stored = app_client.get("/api/progress/exercises", headers=ada).json()
    assert list(stored) == ["01-foundations", "09-embeddings"]
    assert list(stored["09-embeddings"]) == MODULES["09-embeddings"]
    assert stored["01-foundations"]["weights_gb"] is True
    assert sum(stored["01-foundations"].values()) == 1


def test_codes_are_read_forgivingly(app_client, ada):
    text = code(M3, "soften", "kl_divergence", "kd_loss")
    assert paste(app_client, ada, f"  {text.lower()} \n").json()["passed"] == 3


@pytest.mark.parametrize(
    "bad", ["", "hello", "KD03-7-0000", "KD99-1-ABCD", "x" * 65, 7, None, ["KD03"]]
)
def test_bad_codes_are_refused_and_store_nothing(app_client, ada, engine, bad):
    response = paste(app_client, ada, bad)
    assert response.status_code == 422
    with engine.connect() as connection:
        assert connection.execute(sa.text("SELECT count(*) FROM exercise_results")).scalar() == 0


def test_a_bad_code_says_what_to_do(app_client, ada):
    assert "Copy it again" in paste(app_client, ada, "KD03-7-0000").json()["detail"]


def test_needs_a_token_and_the_site_header(app_client, ada, engine):
    text = code(M3, "soften")
    assert app_client.get("/api/progress/exercises").status_code == 401
    assert (
        app_client.post("/api/progress/exercises", json={"code": text}, headers=WRITE).status_code
        == 401
    )
    assert (
        app_client.post("/api/progress/exercises", json={"code": text}, headers=ada).status_code
        == 403
    )
    extra = app_client.post(
        "/api/progress/exercises",
        json={"code": text, "student_id": 2},
        headers={**ada, **WRITE},
    )
    assert extra.status_code == 422
    with engine.connect() as connection:
        assert connection.execute(sa.text("SELECT count(*) FROM exercise_results")).scalar() == 0


def test_instructor_summary_shows_what_each_student_passed(app_client, ada, grace, instructor):
    paste(app_client, ada, code(M3, "kd_loss", "soften"))
    paste(app_client, ada, code("01-foundations", "weights_gb"))
    app_client.get("/api/progress", headers=grace)  # seen, nothing reported
    paste(app_client, instructor, code(M3, "soften"))  # instructors are not part of the class

    data = app_client.get("/api/instructor/summary", headers=instructor).json()
    by_name = {s["name"]: s for s in data["students"]}
    assert set(by_name) == {"Ada", "Grace"}
    assert by_name["Ada"]["exercises"] == {
        "01-foundations": ["weights_gb"],
        M3: ["soften", "kd_loss"],
    }
    assert by_name["Grace"]["exercises"] == {}
    assert data["exerciseModules"] == [
        {"module": module, "exercises": names} for module, names in MODULES.items()
    ]


def test_instructor_student_detail_shows_reported_modules(app_client, ada, instructor):
    paste(app_client, ada, code(M3, "soften"))
    summary = app_client.get("/api/instructor/summary", headers=instructor).json()
    detail = app_client.get(
        f"/api/instructor/students/{summary['students'][0]['id']}", headers=instructor
    ).json()
    assert detail["exercises"] == {M3: {"soften": True, "kl_divergence": False, "kd_loss": False}}
    assert len(detail["exerciseModules"]) == 9


def test_exercises_export(app_client, ada, grace, instructor):
    import csv
    import io

    paste(app_client, ada, code(M3, "soften"))
    paste(app_client, grace, code("02-baselines", "accuracy", "macro_f1"))
    paste(app_client, instructor, code(M3, "soften"))
    response = app_client.get("/api/instructor/export/exercises.csv", headers=instructor)
    assert response.status_code == 200
    rows = list(csv.reader(io.StringIO(response.content.decode("utf-8-sig"))))
    assert rows[0] == [
        "student_id",
        "user_id",
        "name",
        "module",
        "exercise",
        "passed",
        "reported_at",
    ]
    assert [row[1:6] for row in rows[1:]] == [
        ["u-1", "Ada", M3, "kd_loss", "no"],
        ["u-1", "Ada", M3, "kl_divergence", "no"],
        ["u-1", "Ada", M3, "soften", "yes"],
        ["u-2", "Grace", "02-baselines", "accuracy", "yes"],
        ["u-2", "Grace", "02-baselines", "bootstrap_interval", "no"],
        ["u-2", "Grace", "02-baselines", "gap_closed", "no"],
        ["u-2", "Grace", "02-baselines", "macro_f1", "yes"],
    ]
    assert app_client.get("/api/instructor/export/exercises.csv", headers=ada).status_code == 403
