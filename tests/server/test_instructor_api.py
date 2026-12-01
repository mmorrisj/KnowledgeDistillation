import pytest
from fastapi.testclient import TestClient

from server.main import create_app

HEADER = "X-Auth-Token"
WRITE = {"X-KD-Course": "1"}
L1 = "01-foundations/01-why-distill"
L2 = "01-foundations/02-how-transformers-learn"


@pytest.fixture
def app_client(tracked_settings):
    settings = tracked_settings.model_copy(
        update={"instructor_claim": "roles", "instructor_claim_value": "instructor"}
    )
    with TestClient(create_app(settings)) as client:
        yield client


@pytest.fixture
def instructor(make_token):
    return {HEADER: make_token(sub="t-1", name="Teacher", email=None, roles=["instructor"])}


def student(make_token, sub, name, email=None):
    return {HEADER: make_token(sub=sub, name=name, email=email)}


def lesson(client, who, lesson_id):
    response = client.post(
        "/api/progress/lessons", json={"lesson_id": lesson_id}, headers={**who, **WRITE}
    )
    assert response.status_code == 200


def quiz(client, who, lesson_id, quiz_id, correct, answer="a"):
    body = {"lesson_id": lesson_id, "quiz_id": quiz_id, "answer": answer, "correct": correct}
    assert (
        client.post("/api/progress/quizzes", json=body, headers={**who, **WRITE}).status_code == 200
    )


def summary(client, who):
    response = client.get("/api/instructor/summary", headers=who)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    return response.json()


def test_only_instructors_get_the_summary(app_client, instructor, make_token):
    ada = student(make_token, "u-1", "Ada")
    lesson(app_client, ada, L1)
    assert app_client.get("/api/instructor/summary").status_code == 401
    refused = app_client.get("/api/instructor/summary", headers=ada)
    assert refused.status_code == 403
    assert "Ada" not in refused.text and L1 not in refused.text
    almost = {HEADER: make_token(sub="u-9", roles=["instructors", "student"])}
    assert app_client.get("/api/instructor/summary", headers=almost).status_code == 403
    assert summary(app_client, instructor)["students"]


def test_empty_class(app_client, instructor):
    assert summary(app_client, instructor) == {"students": [], "questions": []}


def test_instructors_are_not_part_of_the_class(app_client, instructor, make_token):
    summary(app_client, instructor)
    # The instructor reads lessons and tries questions like anyone else.
    lesson(app_client, instructor, L1)
    quiz(app_client, instructor, L1, "q1", True)
    assert summary(app_client, instructor) == {"students": [], "questions": []}
    # Their own progress is still kept for them.
    assert list(app_client.get("/api/progress", headers=instructor).json()["lessons"]) == [L1]

    ada = student(make_token, "u-1", "Ada")
    quiz(app_client, ada, L1, "q1", False)
    data = summary(app_client, instructor)
    assert [s["name"] for s in data["students"]] == ["Ada"]
    assert data["questions"][0]["students"] == 1
    assert data["questions"][0]["correctEventually"] == 0


def test_someone_made_an_instructor_later_leaves_the_class(app_client, instructor, make_token):
    lesson(app_client, student(make_token, "u-1", "Ada"), L1)
    assert len(summary(app_client, instructor)["students"]) == 1
    promoted = {HEADER: make_token(sub="u-1", name="Ada", roles=["instructor"])}
    app_client.get("/api/progress", headers=promoted)
    assert summary(app_client, promoted)["students"] == []


def test_students_lessons_and_question_counts(app_client, instructor, make_token):
    ada = student(make_token, "u-1", "Ada", "ada@example.test")
    grace = student(make_token, "u-2", "Grace")
    idle = student(make_token, "u-3", None)
    app_client.get("/api/progress", headers=idle)  # seen, but has done nothing

    lesson(app_client, ada, L1)
    lesson(app_client, ada, L2)
    lesson(app_client, grace, L1)
    quiz(app_client, ada, L1, "q1", True)  # right first time
    quiz(app_client, ada, L1, "q2", False)
    quiz(app_client, ada, L1, "q2", True)  # right on the second try
    quiz(app_client, grace, L1, "q1", False)
    quiz(app_client, grace, L1, "q1", False)  # never right
    quiz(app_client, grace, L2, "q1", True)
    quiz(app_client, grace, L2, "q1", False)  # right first time, then a wrong click

    data = summary(app_client, instructor)
    by_name = {s["name"]: s for s in data["students"]}
    assert [s["name"] for s in data["students"]] == ["Ada", "Grace", None]

    assert by_name["Ada"]["userId"] == "u-1"
    assert by_name["Ada"]["email"] == "ada@example.test"
    assert set(by_name["Ada"]["lessons"]) == {L1, L2}
    assert (by_name["Ada"]["questionsAnswered"], by_name["Ada"]["questionsCorrect"]) == (2, 2)
    assert set(by_name["Grace"]["lessons"]) == {L1}
    assert (by_name["Grace"]["questionsAnswered"], by_name["Grace"]["questionsCorrect"]) == (2, 1)
    assert by_name[None]["userId"] == "u-3"
    assert by_name[None]["lessons"] == {}
    assert (by_name[None]["questionsAnswered"], by_name[None]["questionsCorrect"]) == (0, 0)
    for s in data["students"]:
        assert s["firstSeenAt"] <= s["lastSeenAt"]
        assert isinstance(s["id"], int)

    assert data["questions"] == [
        {
            "lessonId": L1,
            "quizId": "q1",
            "students": 2,
            "correctFirstTry": 1,
            "correctEventually": 1,
            "attempts": 3,
        },
        {
            "lessonId": L1,
            "quizId": "q2",
            "students": 1,
            "correctFirstTry": 0,
            "correctEventually": 1,
            "attempts": 2,
        },
        {
            "lessonId": L2,
            "quizId": "q1",
            "students": 1,
            "correctFirstTry": 1,
            "correctEventually": 1,
            "attempts": 2,
        },
    ]


def test_students_with_the_same_name_are_both_listed(app_client, instructor, make_token):
    for sub in ["u-2", "u-1"]:
        app_client.get("/api/progress", headers=student(make_token, sub, "Sam"))
    assert [s["userId"] for s in summary(app_client, instructor)["students"]] == ["u-1", "u-2"]


def test_tracking_off_has_no_instructor_route(client):
    assert client.get("/api/instructor/summary").status_code == 404


def detail(client, who, student_id):
    response = client.get(f"/api/instructor/students/{student_id}", headers=who)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    return response.json()


def student_id(client, instructor, name):
    return next(s["id"] for s in summary(client, instructor)["students"] if s["name"] == name)


def test_one_student_in_detail(app_client, instructor, make_token):
    ada = student(make_token, "u-1", "Ada", "ada@example.test")
    grace = student(make_token, "u-2", "Grace")
    lesson(app_client, ada, L1)
    quiz(app_client, ada, L1, "q2", False, answer="first guess")
    quiz(app_client, ada, L1, "q2", True, answer="second guess")
    quiz(app_client, ada, L1, "q1", True, answer="right away")
    quiz(app_client, ada, L2, "q1", False, answer="never right")
    lesson(app_client, grace, L2)
    quiz(app_client, grace, L1, "q1", False, answer="grace's answer")

    data = detail(app_client, instructor, student_id(app_client, instructor, "Ada"))
    assert data["student"]["userId"] == "u-1"
    assert data["student"]["name"] == "Ada"
    assert data["student"]["email"] == "ada@example.test"
    assert data["student"]["firstSeenAt"] <= data["student"]["lastSeenAt"]
    assert list(data["lessons"]) == [L1]
    assert "grace" not in str(data).lower()

    questions = {(q["lessonId"], q["quizId"]): q for q in data["questions"]}
    assert list(questions) == [(L1, "q1"), (L1, "q2"), (L2, "q1")]
    q2 = questions[(L1, "q2")]
    assert [(a["answer"], a["correct"]) for a in q2["answers"]] == [
        ("first guess", False),
        ("second guess", True),
    ]
    assert q2["answers"][0]["at"] <= q2["answers"][1]["at"]
    assert (q2["correctFirstTry"], q2["correctEventually"]) == (False, True)
    assert (
        questions[(L1, "q1")]["correctFirstTry"],
        questions[(L1, "q1")]["correctEventually"],
    ) == (
        True,
        True,
    )
    never = questions[(L2, "q1")]
    assert (never["correctFirstTry"], never["correctEventually"]) == (False, False)


def test_a_student_with_no_activity(app_client, instructor, make_token):
    app_client.get("/api/progress", headers=student(make_token, "u-3", "Idle"))
    data = detail(app_client, instructor, student_id(app_client, instructor, "Idle"))
    assert data["lessons"] == {}
    assert data["questions"] == []


def test_only_instructors_get_the_detail(app_client, instructor, make_token):
    ada = student(make_token, "u-1", "Ada")
    grace = student(make_token, "u-2", "Grace")
    quiz(app_client, grace, L1, "q1", True, answer="private answer")
    lesson(app_client, ada, L1)
    grace_id = student_id(app_client, instructor, "Grace")
    ada_id = student_id(app_client, instructor, "Ada")
    path = f"/api/instructor/students/{grace_id}"
    assert app_client.get(path).status_code == 401
    refused = app_client.get(path, headers=ada)
    assert refused.status_code == 403
    assert "private answer" not in refused.text
    # Not even their own record through this route: it is for instructors.
    own = app_client.get(f"/api/instructor/students/{ada_id}", headers=ada)
    assert own.status_code == 403


@pytest.mark.parametrize("bad", ["999999", "0", "-1", "abc", "1.5", "1%20OR%201=1"])
def test_unknown_or_malformed_student(app_client, instructor, bad):
    response = app_client.get(f"/api/instructor/students/{bad}", headers=instructor)
    assert response.status_code in (404, 422)


def test_an_instructors_own_record_is_not_a_student(app_client, instructor, make_token):
    lesson(app_client, instructor, L1)  # the instructor now has a row
    ada = student(make_token, "u-1", "Ada")
    lesson(app_client, ada, L1)
    ada_id = student_id(app_client, instructor, "Ada")
    statuses = {
        candidate: app_client.get(
            f"/api/instructor/students/{candidate}", headers=instructor
        ).status_code
        for candidate in range(1, 4)
    }
    assert statuses[ada_id] == 200
    assert sorted(statuses.values()) == [200, 404, 404]
