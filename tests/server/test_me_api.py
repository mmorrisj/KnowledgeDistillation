import jwt
import pytest
from fastapi.testclient import TestClient

from server.config import Settings
from server.main import TrackingConfigError, create_app

HEADER = "X-Auth-Token"
DENIED = {"detail": "Not authenticated."}


@pytest.fixture
def tracked(tracked_settings) -> TestClient:
    return TestClient(create_app(tracked_settings))


def test_tracking_off_has_no_me(client):
    response = client.get("/api/me", headers={HEADER: "anything"})
    assert response.status_code == 404
    assert client.get("/api/config").json() == {"tracking_enabled": False}


def test_tracking_off_ignores_auth_settings(tmp_dist):
    app = create_app(Settings(_env_file=None, site_dist=tmp_dist, auth_algorithms="HS256"))
    assert TestClient(app).get("/api/health").status_code == 200


def test_tracking_on_refuses_incomplete_settings(tmp_dist):
    settings = Settings(_env_file=None, site_dist=tmp_dist, tracking_enabled=True)
    with pytest.raises(TrackingConfigError) as error:
        create_app(settings)
    message = str(error.value)
    for variable in ["AUTH_HEADER_NAME", "AUTH_ISSUER", "AUTH_AUDIENCE", "AUTH_PUBLIC_KEY_FILE"]:
        assert variable in message


def test_tracking_on_refuses_a_key_file_that_is_not_a_key(auth_settings, tmp_path):
    bad = tmp_path / "bad.pem"
    bad.write_text("not a key")
    with pytest.raises(TrackingConfigError) as error:
        create_app(auth_settings.model_copy(update={"auth_public_key_file": bad}))
    assert "AUTH_PUBLIC_KEY_FILE" in str(error.value)


def test_me_returns_the_identity(tracked, make_token):
    response = tracked.get("/api/me", headers={HEADER: make_token()})
    assert response.status_code == 200
    assert response.json() == {
        "user_id": "u-1",
        "name": "Ada",
        "email": "ada@example.test",
        "is_instructor": False,
    }
    assert tracked.get("/api/config").json() == {"tracking_enabled": True}


def test_header_name_is_case_insensitive_and_bearer_is_fine(tracked, make_token):
    response = tracked.get("/api/me", headers={"x-auth-token": f"Bearer {make_token()}"})
    assert response.status_code == 200


def test_me_is_not_cached(tracked, make_token):
    response = tracked.get("/api/me", headers={HEADER: make_token()})
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.parametrize("claims", [{"exp": 1}, {"iss": "https://x.test"}, {"aud": "x"}])
def test_bad_tokens_get_one_fixed_answer(tracked, make_token, claims):
    response = tracked.get("/api/me", headers={HEADER: make_token(**claims)})
    assert response.status_code == 401
    assert response.json() == DENIED


def test_missing_or_misplaced_token(tracked, make_token):
    assert tracked.get("/api/me").status_code == 401
    assert tracked.get("/api/me").json() == DENIED
    wrong_header = tracked.get("/api/me", headers={"Authorization": f"Bearer {make_token()}"})
    assert wrong_header.status_code == 401


def test_rejections_are_logged_without_the_token(tracked, make_token, caplog):
    token = make_token(iss="https://x.test", email="private@example.test")
    with caplog.at_level("WARNING"):
        tracked.get("/api/me", headers={HEADER: token})
    assert "issuer" in caplog.text.lower()
    assert token not in caplog.text
    assert "private@example.test" not in caplog.text


def test_keys_unavailable_is_a_server_problem(tracked_settings, make_token, monkeypatch):
    def fail(self):
        raise jwt.PyJWKClientConnectionError("down")

    monkeypatch.setattr(jwt.PyJWKClient, "fetch_data", fail)
    settings = tracked_settings.model_copy(
        update={"auth_public_key_file": None, "auth_jwks_url": "https://issuer.test/keys"}
    )
    response = TestClient(create_app(settings)).get(
        "/api/me", headers={HEADER: make_token(headers={"kid": "k1"})}
    )
    assert response.status_code == 503
    assert "down" not in response.text


def test_site_pages_stay_open_with_tracking_on(tracked):
    assert tracked.get("/").status_code == 200
    assert tracked.get("/api/health").status_code == 200
