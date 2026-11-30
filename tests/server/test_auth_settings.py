import pytest

from server.config import Settings


def test_complete_settings_have_no_problems(auth_settings):
    assert auth_settings.auth_problems() == []


@pytest.mark.parametrize(
    ("change", "variable"),
    [
        ({"auth_header_name": ""}, "AUTH_HEADER_NAME"),
        ({"auth_header_name": "  "}, "AUTH_HEADER_NAME"),
        ({"auth_issuer": ""}, "AUTH_ISSUER"),
        ({"auth_audience": ""}, "AUTH_AUDIENCE"),
        ({"auth_public_key_file": None}, "AUTH_PUBLIC_KEY_FILE"),
        ({"auth_jwks_url": "https://issuer.test/keys"}, "AUTH_JWKS_URL"),
        ({"auth_algorithms": ""}, "AUTH_ALGORITHMS"),
        ({"auth_algorithms": " , "}, "AUTH_ALGORITHMS"),
        ({"auth_algorithms": "RS256,HS256"}, "HS256"),
        ({"auth_algorithms": "none"}, "none"),
        ({"auth_claim_user_id": ""}, "AUTH_CLAIM_USER_ID"),
    ],
)
def test_each_gap_is_reported_by_name(auth_settings, change, variable):
    problems = auth_settings.model_copy(update=change).auth_problems()
    assert len(problems) == 1
    assert variable in problems[0]


def test_audience_may_be_skipped_only_on_purpose(auth_settings):
    settings = auth_settings.model_copy(update={"auth_audience": "", "auth_verify_audience": False})
    assert settings.auth_problems() == []


def test_missing_key_file_is_a_problem(auth_settings, tmp_path):
    settings = auth_settings.model_copy(update={"auth_public_key_file": tmp_path / "absent.pem"})
    (problem,) = settings.auth_problems()
    assert "AUTH_PUBLIC_KEY_FILE" in problem


def test_jwks_address_must_be_https(auth_settings):
    settings = auth_settings.model_copy(
        update={"auth_public_key_file": None, "auth_jwks_url": "http://issuer.test/keys"}
    )
    (problem,) = settings.auth_problems()
    assert "https" in problem
    ok = settings.model_copy(update={"auth_jwks_url": "https://issuer.test/keys"})
    assert ok.auth_problems() == []


def test_defaults_are_incomplete_and_say_so():
    problems = Settings(_env_file=None).auth_problems()
    assert len(problems) >= 4


def test_lists_are_read_from_comma_separated_text(auth_settings):
    settings = auth_settings.model_copy(
        update={"auth_algorithms": " RS256, ES256 ,", "instructor_ids": "a, b,,a"}
    )
    assert settings.algorithms() == ["RS256", "ES256"]
    assert settings.instructor_id_set() == frozenset({"a", "b"})


def test_settings_are_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("AUTH_HEADER_NAME", "X-Token")
    monkeypatch.setenv("AUTH_VERIFY_AUDIENCE", "false")
    settings = Settings(_env_file=None)
    assert settings.auth_header_name == "X-Token"
    assert settings.auth_verify_audience is False
