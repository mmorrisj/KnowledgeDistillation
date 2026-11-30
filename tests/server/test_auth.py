import base64
import json
import time

import jwt
import pytest

from server.auth import Identity, InvalidToken, KeysUnavailable, TokenVerifier, extract_token


def test_good_token_gives_the_identity(auth_settings, make_token):
    identity = TokenVerifier(auth_settings).verify(make_token())
    assert identity == Identity("u-1", "Ada", "ada@example.test", False)


@pytest.mark.parametrize("value", [None, "", "   ", "Bearer", "bearer   "])
def test_empty_header_is_rejected(value):
    with pytest.raises(InvalidToken):
        extract_token(value)


def test_bearer_prefix_is_optional_and_any_case(auth_settings, make_token):
    token = make_token()
    assert extract_token(f"  bEaReR   {token} ") == token
    assert extract_token(token) == token
    assert TokenVerifier(auth_settings).verify(f"Bearer {token}").user_id == "u-1"


@pytest.mark.parametrize(
    "claims",
    [
        {"exp": int(time.time()) - 3600},
        {"exp": None},
        {"iss": "https://someone-else.test"},
        {"iss": None},
        {"aud": "another-app"},
        {"aud": None},
        {"sub": None},
        {"sub": ""},
        {"sub": "   "},
        {"sub": ["u-1"]},
        {"sub": {"id": "u-1"}},
        {"sub": True},
        {"sub": 1.5},
        {"nbf": int(time.time()) + 3600},
    ],
)
def test_bad_claims_are_rejected(auth_settings, make_token, claims):
    with pytest.raises(InvalidToken):
        TokenVerifier(auth_settings).verify(make_token(**claims))


def test_garbage_is_rejected(auth_settings):
    verifier = TokenVerifier(auth_settings)
    for value in ["not-a-token", "a.b.c", "Bearer a.b", "é" * 20]:
        with pytest.raises(InvalidToken):
            verifier.verify(value)


def test_token_signed_by_another_key_is_rejected(auth_settings, make_token, other_key):
    with pytest.raises(InvalidToken):
        TokenVerifier(auth_settings).verify(make_token(key=other_key))


def test_small_clock_difference_is_tolerated(auth_settings, make_token):
    verifier = TokenVerifier(auth_settings)
    assert verifier.verify(make_token(exp=int(time.time()) - 10)).user_id == "u-1"
    with pytest.raises(InvalidToken):
        verifier.verify(make_token(exp=int(time.time()) - 120))


def _b64(data: dict) -> str:
    return base64.urlsafe_b64encode(json.dumps(data).encode()).rstrip(b"=").decode()


def test_unsigned_token_is_rejected(auth_settings):
    payload = {
        "iss": auth_settings.auth_issuer,
        "aud": auth_settings.auth_audience,
        "exp": int(time.time()) + 300,
        "sub": "u-1",
    }
    token = f"{_b64({'alg': 'none', 'typ': 'JWT'})}.{_b64(payload)}."
    with pytest.raises(InvalidToken):
        TokenVerifier(auth_settings).verify(token)


def test_public_key_used_as_shared_secret_is_rejected(auth_settings, public_key_file):
    """Algorithm confusion: an attacker signs with HS256 using the public key as the secret."""
    import hashlib
    import hmac

    payload = {
        "iss": auth_settings.auth_issuer,
        "aud": auth_settings.auth_audience,
        "exp": int(time.time()) + 300,
        "sub": "attacker",
    }
    signing_input = f"{_b64({'alg': 'HS256', 'typ': 'JWT'})}.{_b64(payload)}"
    digest = hmac.new(public_key_file.read_bytes(), signing_input.encode(), hashlib.sha256).digest()
    token = f"{signing_input}.{base64.urlsafe_b64encode(digest).rstrip(b'=').decode()}"
    with pytest.raises(InvalidToken):
        TokenVerifier(auth_settings).verify(token)


def test_audience_check_can_be_turned_off(auth_settings, make_token):
    settings = auth_settings.model_copy(update={"auth_verify_audience": False, "auth_audience": ""})
    verifier = TokenVerifier(settings)
    assert verifier.verify(make_token(aud="another-app")).user_id == "u-1"
    assert verifier.verify(make_token(aud=None)).user_id == "u-1"


def test_audience_list_containing_ours_is_accepted(auth_settings, make_token):
    token = make_token(aud=["another-app", "kd-course"])
    assert TokenVerifier(auth_settings).verify(token).user_id == "u-1"


def test_custom_claim_names(auth_settings, make_token):
    settings = auth_settings.model_copy(
        update={
            "auth_claim_user_id": "uid",
            "auth_claim_name": "display",
            "auth_claim_email": "mail",
        }
    )
    token = make_token(sub=None, uid="emp-7", display="Grace", mail="grace@example.test")
    assert TokenVerifier(settings).verify(token) == Identity(
        "emp-7", "Grace", "grace@example.test", False
    )
    with pytest.raises(InvalidToken):
        TokenVerifier(settings).verify(make_token())  # has sub, not uid


def test_whole_number_user_id_becomes_text(auth_settings, make_token):
    settings = auth_settings.model_copy(update={"auth_claim_user_id": "uid"})
    assert TokenVerifier(settings).verify(make_token(uid=42)).user_id == "42"


def test_name_and_email_are_optional(auth_settings, make_token):
    identity = TokenVerifier(auth_settings).verify(make_token(name=None, email=None))
    assert identity == Identity("u-1", None, None, False)
    odd = TokenVerifier(auth_settings).verify(make_token(name=["x"], email="  "))
    assert odd == Identity("u-1", None, None, False)


@pytest.mark.parametrize(
    ("claim", "expected"),
    [
        ("instructor", True),
        (["student", "instructor"], True),
        ("student", False),
        (["student"], False),
        ("instructors", False),
        (None, False),
        ({"instructor": True}, False),
    ],
)
def test_instructor_by_claim(auth_settings, make_token, claim, expected):
    settings = auth_settings.model_copy(
        update={"instructor_claim": "roles", "instructor_claim_value": "instructor"}
    )
    assert TokenVerifier(settings).verify(make_token(roles=claim)).is_instructor is expected


def test_instructor_by_id_list(auth_settings, make_token):
    settings = auth_settings.model_copy(update={"instructor_ids": "u-9, u-1"})
    verifier = TokenVerifier(settings)
    assert verifier.verify(make_token()).is_instructor is True
    assert verifier.verify(make_token(sub="u-2")).is_instructor is False


def test_no_instructor_settings_means_no_instructors(auth_settings, make_token):
    token = make_token(roles="instructor")
    assert TokenVerifier(auth_settings).verify(token).is_instructor is False


@pytest.fixture
def jwks_settings(auth_settings):
    return auth_settings.model_copy(
        update={"auth_public_key_file": None, "auth_jwks_url": "https://issuer.test/keys"}
    )


def _key_set(key, kid: str) -> dict:
    jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key()))
    return {"keys": [{**jwk, "kid": kid, "use": "sig", "alg": "RS256"}]}


def test_key_set_address(jwks_settings, make_token, signing_key, monkeypatch):
    monkeypatch.setattr(jwt.PyJWKClient, "fetch_data", lambda self: _key_set(signing_key, "k1"))
    verifier = TokenVerifier(jwks_settings)
    assert verifier.verify(make_token(headers={"kid": "k1"})).user_id == "u-1"
    with pytest.raises(InvalidToken):
        verifier.verify(make_token(headers={"kid": "unknown"}))
    with pytest.raises(InvalidToken):
        verifier.verify(make_token())  # no key id at all


def test_key_set_with_the_wrong_key(jwks_settings, make_token, other_key, monkeypatch):
    monkeypatch.setattr(jwt.PyJWKClient, "fetch_data", lambda self: _key_set(other_key, "k1"))
    with pytest.raises(InvalidToken):
        TokenVerifier(jwks_settings).verify(make_token(headers={"kid": "k1"}))


def test_key_set_that_cannot_be_fetched(jwks_settings, make_token, monkeypatch):
    def fail(self):
        raise jwt.PyJWKClientConnectionError("down")

    monkeypatch.setattr(jwt.PyJWKClient, "fetch_data", fail)
    with pytest.raises(KeysUnavailable):
        TokenVerifier(jwks_settings).verify(make_token(headers={"kid": "k1"}))
