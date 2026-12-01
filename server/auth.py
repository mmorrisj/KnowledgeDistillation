"""Who is making this request: read and verify the token the hosting environment adds.

Nothing in a token is trusted until its signature, expiry, issuer and audience have been checked.
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from typing import Any

import jwt
from cryptography.hazmat.primitives.serialization import load_pem_public_key

from server.config import Settings

LEEWAY_SECONDS = 30  # tolerated clock difference between the issuer and this server


class InvalidToken(Exception):
    """The request has no token, or one that failed a check. The message is safe to log."""


class KeysUnavailable(Exception):
    """The signing keys could not be fetched, so no token can be checked right now."""


@dataclass(frozen=True)
class Identity:
    user_id: str
    name: str | None
    email: str | None
    is_instructor: bool


def extract_token(header_value: str | None) -> str:
    """The token from a header value, with an optional `Bearer ` prefix removed."""
    value = (header_value or "").strip()
    if value[:6].lower() == "bearer" and (len(value) == 6 or value[6].isspace()):
        value = value[6:].strip()
    if not value:
        raise InvalidToken("no token in the request")
    return value


def _text(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _user_id(value: Any) -> str:
    if isinstance(value, bool):
        raise InvalidToken("the user ID claim is not text or a whole number")
    if isinstance(value, int):
        return str(value)
    text = _text(value)
    if text is None:
        raise InvalidToken("the user ID claim is empty, or not text or a whole number")
    return text


def load_public_key(path) -> Any:
    """Read a PEM public key. Raises ValueError if the file does not hold one."""
    return load_pem_public_key(path.read_bytes())


class UnknownKey(Exception):
    """The key address has no key with this ID."""


def fetch_alb_key(url: str) -> bytes:
    """Download one load balancer public key.

    Raises UnknownKey if AWS has no such key, or OSError if AWS cannot be reached.
    """
    import urllib.error
    import urllib.request

    try:
        with urllib.request.urlopen(url, timeout=5) as response:  # noqa: S310 - https, built here
            return response.read(16_384)
    except urllib.error.HTTPError as error:
        if error.code in (403, 404):
            raise UnknownKey from error
        raise


_ALB_KEY_ID = re.compile(r"^[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}$")


class AlbKeys:
    """Public keys of an AWS Application Load Balancer, fetched by key ID and remembered.

    AWS publishes each key at its own address, not as a key set.
    """

    MAX_KEYS = 32
    FORGET_UNKNOWN_AFTER = 60.0  # seconds; stops a stream of bad tokens from hammering AWS

    def __init__(self, partition: str, region: str):
        if partition == "aws-us-gov":
            self._base = f"https://s3-{region}.amazonaws.com/aws-elb-public-keys-prod-{region}/"
        else:
            self._base = f"https://public-keys.auth.elb.{region}.amazonaws.com/"
        self._keys: dict[str, Any] = {}
        self._unknown: dict[str, float] = {}
        self._lock = threading.Lock()

    def get(self, key_id: Any) -> Any:
        # The key ID comes from an unverified token and goes into an address: allow only its shape.
        if not isinstance(key_id, str) or not _ALB_KEY_ID.match(key_id):
            raise InvalidToken("the token's key ID is missing or malformed")
        now = time.monotonic()
        with self._lock:
            if key_id in self._keys:
                return self._keys[key_id]
            if (
                now - self._unknown.get(key_id, -self.FORGET_UNKNOWN_AFTER)
                < self.FORGET_UNKNOWN_AFTER
            ):
                raise InvalidToken("no signing key matches the token")
        try:
            key = load_pem_public_key(fetch_alb_key(self._base + key_id))
        except UnknownKey as error:
            self._remember(self._unknown, key_id, now)
            raise InvalidToken("no signing key matches the token") from error
        except OSError as error:
            raise KeysUnavailable("the load balancer's signing key could not be fetched") from error
        except ValueError as error:
            raise InvalidToken("the key address did not return a public key") from error
        self._remember(self._keys, key_id, key)
        return key

    def _remember(self, store: dict, key_id: str, value: Any) -> None:
        with self._lock:
            while len(store) >= self.MAX_KEYS:
                store.pop(next(iter(store)))
            store[key_id] = value


def _timestamp(value: Any) -> float | None:
    """A time in seconds from a number or a string of digits; None for anything else."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str) and value.strip().isdigit():
        return float(value.strip())
    return None


class TokenVerifier:
    """Turns a header value into an Identity, or raises."""

    def __init__(self, settings: Settings):
        self._settings = settings
        self._algorithms = settings.algorithms()
        self._instructor_ids = settings.instructor_id_set()
        self._key = None
        self._key_client = None
        self._alb_keys = None
        if settings.auth_public_key_file is not None:
            self._key = load_public_key(settings.auth_public_key_file)
        elif settings.auth_alb_arn.strip():
            self._alb_keys = AlbKeys(*settings.alb_region())
        else:
            self._key_client = jwt.PyJWKClient(
                settings.auth_jwks_url.strip(), cache_keys=True, timeout=5
            )

    def verify(self, header_value: str | None) -> Identity:
        settings = self._settings
        token = extract_token(header_value)
        try:
            if self._alb_keys is not None:
                claims = self._alb_claims(token)
            else:
                claims = self._claims(token)
        except jwt.PyJWKClientConnectionError as error:
            raise KeysUnavailable("the signing keys could not be fetched") from error
        except (jwt.PyJWTError, ValueError, TypeError, UnicodeError) as error:
            # The library's messages name the failed check ("Invalid issuer") and hold no claims.
            raise InvalidToken(f"{type(error).__name__}: {_reason(error)}") from error

        user_id = _user_id(claims.get(settings.auth_claim_user_id))
        return Identity(
            user_id=user_id,
            name=_text(claims.get(settings.auth_claim_name)),
            email=_text(claims.get(settings.auth_claim_email)),
            is_instructor=self._is_instructor(user_id, claims),
        )

    def _claims(self, token: str) -> dict[str, Any]:
        settings = self._settings
        key = self._key or self._key_client.get_signing_key_from_jwt(token).key
        return jwt.decode(
            token,
            key,
            algorithms=self._algorithms,
            issuer=settings.auth_issuer.strip(),
            audience=settings.auth_audience.strip() if settings.auth_verify_audience else None,
            leeway=LEEWAY_SECONDS,
            options={
                "require": ["exp", "iss", settings.auth_claim_user_id],
                "verify_aud": settings.auth_verify_audience,
            },
        )

    def _alb_claims(self, token: str) -> dict[str, Any]:
        """Verify a token added by an AWS Application Load Balancer.

        These differ from ordinary tokens: the key is fetched by ID from AWS, the header names
        the load balancer that signed it, there is no audience, and the expiry and issuer may
        sit in the header. The header is covered by the signature, so it is trusted once the
        signature checks out.
        """
        settings = self._settings
        header = jwt.get_unverified_header(token)
        if header.get("alg") != "ES256":
            raise InvalidToken("the signing algorithm is not the load balancer's")
        # AWS: confirm the signer is your load balancer, or another one's tokens would pass.
        if header.get("signer") != settings.auth_alb_arn.strip():
            raise InvalidToken("the token was not signed by the expected load balancer")
        claims = jwt.decode(
            token,
            self._alb_keys.get(header.get("kid")),
            algorithms=["ES256"],
            options={"verify_exp": False, "verify_iss": False, "verify_aud": False},
        )
        expires = _timestamp(claims.get("exp", header.get("exp")))
        if expires is None:
            raise InvalidToken("a required claim is missing")
        if expires + LEEWAY_SECONDS < time.time():
            raise InvalidToken("the token has expired")
        if claims.get("iss", header.get("iss")) != settings.auth_issuer.strip():
            raise InvalidToken("wrong issuer")
        if settings.auth_claim_user_id not in claims:
            raise InvalidToken("a required claim is missing")
        return claims

    def _is_instructor(self, user_id: str, claims: dict[str, Any]) -> bool:
        if user_id in self._instructor_ids:
            return True
        claim, wanted = self._settings.instructor_claim, self._settings.instructor_claim_value
        if not claim or not wanted:
            return False
        value = claims.get(claim)
        if isinstance(value, str):
            return value == wanted
        if isinstance(value, list):
            return any(isinstance(item, str) and item == wanted for item in value)
        return False


_SAFE_REASONS = {
    jwt.ExpiredSignatureError: "the token has expired",
    jwt.ImmatureSignatureError: "the token is not valid yet",
    jwt.InvalidIssuerError: "wrong issuer",
    jwt.InvalidAudienceError: "wrong audience",
    jwt.InvalidSignatureError: "the signature does not match",
    jwt.InvalidAlgorithmError: "the signing algorithm is not allowed",
    jwt.MissingRequiredClaimError: "a required claim is missing",
    jwt.PyJWKClientError: "no signing key matches the token",
    jwt.DecodeError: "the token could not be read",
}


def _reason(error: Exception) -> str:
    """A fixed description of the failure. Never the library's own text, which can echo input."""
    for kind, text in _SAFE_REASONS.items():
        if isinstance(error, kind):
            return text
    return "the token failed a check"
