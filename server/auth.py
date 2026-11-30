"""Who is making this request: read and verify the token the hosting environment adds.

Nothing in a token is trusted until its signature, expiry, issuer and audience have been checked.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jwt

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
    from cryptography.hazmat.primitives.serialization import load_pem_public_key

    return load_pem_public_key(path.read_bytes())


class TokenVerifier:
    """Turns a header value into an Identity, or raises."""

    def __init__(self, settings: Settings):
        self._settings = settings
        self._algorithms = settings.algorithms()
        self._instructor_ids = settings.instructor_id_set()
        self._key = None
        self._key_client = None
        if settings.auth_public_key_file is not None:
            self._key = load_public_key(settings.auth_public_key_file)
        else:
            self._key_client = jwt.PyJWKClient(
                settings.auth_jwks_url.strip(), cache_keys=True, timeout=5
            )

    def verify(self, header_value: str | None) -> Identity:
        settings = self._settings
        token = extract_token(header_value)
        try:
            key = self._key or self._key_client.get_signing_key_from_jwt(token).key
            claims = jwt.decode(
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
