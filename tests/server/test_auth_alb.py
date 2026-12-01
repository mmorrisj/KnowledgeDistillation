"""Tokens in the shape an AWS Application Load Balancer sends them."""

import base64
import json
import time

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
from fastapi.testclient import TestClient

import server.auth as auth
from server.auth import Identity, InvalidToken, KeysUnavailable, TokenVerifier
from server.main import TrackingConfigError, create_app

ARN = "arn:aws:elasticloadbalancing:us-east-1:123456789012:loadbalancer/app/course/50dc6c495c0c9188"
KID = "abcdef01-2345-6789-abcd-ef0123456789"
ISSUER = "https://idp.example.test"
KEY_URL = f"https://public-keys.auth.elb.us-east-1.amazonaws.com/{KID}"


def b64(data: bytes) -> str:
    """Base64url WITH padding, the way the load balancer writes it."""
    return base64.urlsafe_b64encode(data).decode()


def pem(key) -> bytes:
    return key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )


@pytest.fixture(scope="module")
def alb_key():
    return ec.generate_private_key(ec.SECP256R1())


@pytest.fixture
def make_alb_token(alb_key):
    def make(key=None, header=None, payload=None) -> str:
        now = int(time.time())
        head = {
            "typ": "JWT",
            "alg": "ES256",
            "kid": KID,
            "signer": ARN,
            "iss": ISSUER,
            "client": "client-id",
            "exp": now + 120,
        }
        head.update(header or {})
        body = {"sub": "u-1", "name": "Ada", "email": "ada@example.test", "exp": now + 120}
        body["iss"] = ISSUER
        body.update(payload or {})
        head = {k: v for k, v in head.items() if v is not None}
        body = {k: v for k, v in body.items() if v is not None}
        signing_input = f"{b64(json.dumps(head).encode())}.{b64(json.dumps(body).encode())}"
        der = (key or alb_key).sign(signing_input.encode(), ec.ECDSA(hashes.SHA256()))
        r, s = decode_dss_signature(der)
        return f"{signing_input}.{b64(r.to_bytes(32, 'big') + s.to_bytes(32, 'big'))}"

    return make


@pytest.fixture
def alb_settings(auth_settings):
    return auth_settings.model_copy(
        update={
            "auth_public_key_file": None,
            "auth_alb_arn": ARN,
            "auth_header_name": "x-amzn-oidc-data",
            "auth_issuer": ISSUER,
            "auth_audience": "",
        }
    )


@pytest.fixture
def key_server(monkeypatch, alb_key):
    """Stands in for AWS's key address. Records what was asked for."""
    asked = []
    state = {"answer": pem(alb_key)}

    def fetch(url: str) -> bytes:
        asked.append(url)
        if isinstance(state["answer"], Exception):
            raise state["answer"]
        return state["answer"]

    monkeypatch.setattr(auth, "fetch_alb_key", fetch)
    state["asked"] = asked
    return state


def test_settings_need_no_audience_and_no_other_key_source(alb_settings, tmp_path):
    assert alb_settings.auth_problems() == []
    both = alb_settings.model_copy(update={"auth_jwks_url": "https://x.test/keys"})
    assert any("only one" in problem for problem in both.auth_problems())


@pytest.mark.parametrize(
    "arn",
    [
        "not-an-arn",
        "arn:aws:s3:::bucket",
        "arn:aws:elasticloadbalancing:us-east-1:123456789012:loadbalancer/net/x/abc",
        "arn:aws:elasticloadbalancing::123456789012:loadbalancer/app/x/abc",
        "arn:aws:elasticloadbalancing:us-east-1/evil.test:123456789012:loadbalancer/app/x/abc",
        "arn:aws-cn:elasticloadbalancing:cn-north-1:123456789012:loadbalancer/app/x/abc",
    ],
)
def test_a_bad_load_balancer_arn_is_a_problem(alb_settings, arn):
    (problem,) = alb_settings.model_copy(update={"auth_alb_arn": arn}).auth_problems()
    assert "AUTH_ALB_ARN" in problem


def test_good_token(alb_settings, make_alb_token, key_server):
    verifier = TokenVerifier(alb_settings)
    assert verifier.verify(make_alb_token()) == Identity("u-1", "Ada", "ada@example.test", False)
    assert key_server["asked"] == [KEY_URL]


def test_the_key_is_fetched_once_per_key_id(alb_settings, make_alb_token, key_server):
    verifier = TokenVerifier(alb_settings)
    for _ in range(5):
        verifier.verify(make_alb_token())
    assert key_server["asked"] == [KEY_URL]


def test_govcloud_uses_its_own_key_address(alb_settings, make_alb_token, key_server):
    arn = ARN.replace("arn:aws:", "arn:aws-us-gov:").replace("us-east-1", "us-gov-west-1")
    settings = alb_settings.model_copy(update={"auth_alb_arn": arn})
    TokenVerifier(settings).verify(make_alb_token(header={"signer": arn}))
    assert key_server["asked"] == [
        f"https://s3-us-gov-west-1.amazonaws.com/aws-elb-public-keys-prod-us-gov-west-1/{KID}"
    ]


def test_expiry_and_issuer_may_be_in_the_header_only(alb_settings, make_alb_token, key_server):
    verifier = TokenVerifier(alb_settings)
    token = make_alb_token(payload={"exp": None, "iss": None})
    assert verifier.verify(token).user_id == "u-1"
    as_text = make_alb_token(header={"exp": str(int(time.time()) + 60)}, payload={"exp": None})
    assert verifier.verify(as_text).user_id == "u-1"


@pytest.mark.parametrize(
    ("header", "payload"),
    [
        ({"signer": ARN.replace("course", "someone-elses")}, {}),
        ({"signer": None}, {}),
        ({"signer": [ARN]}, {}),
        ({"alg": "ES384"}, {}),
        ({"kid": None}, {}),
        ({"kid": "../../evil"}, {}),
        ({"kid": "abc"}, {}),
        ({"kid": 5}, {}),
        ({}, {"exp": int(time.time()) - 600}),
        ({"exp": int(time.time()) - 600}, {"exp": None}),
        ({"exp": None}, {"exp": None}),
        ({"exp": "soon"}, {"exp": None}),
        ({}, {"iss": "https://other-idp.test"}),
        ({"iss": "https://other-idp.test"}, {"iss": None}),
        ({"iss": None}, {"iss": None}),
        ({}, {"sub": None}),
        ({}, {"sub": ""}),
    ],
)
def test_bad_tokens_are_rejected(alb_settings, make_alb_token, key_server, header, payload):
    with pytest.raises(InvalidToken):
        TokenVerifier(alb_settings).verify(make_alb_token(header=header, payload=payload))


def test_a_bad_key_id_or_signer_never_reaches_the_key_address(
    alb_settings, make_alb_token, key_server
):
    verifier = TokenVerifier(alb_settings)
    for header in [{"kid": "../../evil"}, {"kid": "x" * 36}, {"signer": "arn:aws:other"}]:
        with pytest.raises(InvalidToken):
            verifier.verify(make_alb_token(header=header))
    assert key_server["asked"] == []


def test_token_signed_by_another_key_is_rejected(alb_settings, make_alb_token, key_server):
    forged = make_alb_token(key=ec.generate_private_key(ec.SECP256R1()))
    with pytest.raises(InvalidToken):
        TokenVerifier(alb_settings).verify(forged)


def test_ordinary_tokens_are_rejected_in_this_mode(alb_settings, make_token, key_server):
    with pytest.raises(InvalidToken):
        TokenVerifier(alb_settings).verify(make_token(iss=ISSUER))


def test_key_address_down_is_not_the_callers_fault(alb_settings, make_alb_token, key_server):
    key_server["answer"] = OSError("connection refused")
    verifier = TokenVerifier(alb_settings)
    with pytest.raises(KeysUnavailable):
        verifier.verify(make_alb_token())
    # The failure was not remembered: the next request asks again.
    key_server["answer"] = pem(ec.generate_private_key(ec.SECP256R1()))  # a different key
    with pytest.raises(InvalidToken):
        verifier.verify(make_alb_token())


def test_unknown_key_id_is_remembered_briefly(alb_settings, make_alb_token, key_server):
    key_server["answer"] = auth.UnknownKey()
    verifier = TokenVerifier(alb_settings)
    for _ in range(3):
        with pytest.raises(InvalidToken):
            verifier.verify(make_alb_token())
    assert len(key_server["asked"]) == 1  # not one request to AWS per bad token


def test_an_answer_that_is_not_a_key_is_rejected(alb_settings, make_alb_token, key_server):
    key_server["answer"] = b"<html>not a key</html>"
    with pytest.raises(InvalidToken):
        TokenVerifier(alb_settings).verify(make_alb_token())


def test_through_the_api(alb_settings, make_alb_token, key_server, tracked_settings):
    settings = alb_settings.model_copy(update={"database_url": tracked_settings.database_url})
    with TestClient(create_app(settings)) as client:
        ok = client.get("/api/me", headers={"x-amzn-oidc-data": make_alb_token()})
        assert ok.status_code == 200
        assert ok.json()["user_id"] == "u-1"
        other = make_alb_token(header={"signer": ARN + "x"})
        assert client.get("/api/me", headers={"x-amzn-oidc-data": other}).status_code == 401
        key_server["answer"] = OSError("down")
        fresh = make_alb_token(header={"kid": KID.replace("a", "b")})
        assert client.get("/api/me", headers={"x-amzn-oidc-data": fresh}).status_code == 503


def test_start_up_names_a_bad_arn(alb_settings):
    with pytest.raises(TrackingConfigError) as error:
        create_app(alb_settings.model_copy(update={"auth_alb_arn": "nope"}))
    assert "AUTH_ALB_ARN" in str(error.value)
