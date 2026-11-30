# Tracking Mode, Slice 1: Identity Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** With tracking on, the server identifies the caller from a verified JWT in a configurable request header and reports it at `GET /api/me`.

**Architecture:** Settings gain the verification fields and a check that lists what is missing. A `TokenVerifier` built from the settings turns a header value into an `Identity` or raises. `create_app` refuses to build with tracking on and settings missing.

**Tech Stack:** FastAPI, pydantic-settings, PyJWT with `cryptography`.

**Spec:** `docs/superpowers/specs/2026-11-30-tracking-mode-design.md` and the "Progress and tracking" section of `docs/superpowers/specs/2026-11-19-kd-course-platform-design.md`.

## Global Constraints

- `TRACKING_ENABLED` defaults to `false`; with it off nothing in this plan changes behaviour except that `/api/me` answers `404`.
- Allowed algorithms: `RS256 RS384 RS512 PS256 PS384 PS512 ES256 ES384 ES512 EdDSA`. Nothing else.
- Never log a token or its claims. Never return the failure reason to the caller.
- Ruff line length 100. Python 3.12.

## Review Focus

- A token signed with `HS256` using the public key text as the secret must be rejected (algorithm confusion).
- A token with `alg: none` must be rejected.
- A token with no `exp` must be rejected even if otherwise valid.
- A header value with a `Bearer ` prefix in any letter case, and with surrounding spaces, must be accepted.
- A user ID claim that is missing, empty, or not a string or whole number must be rejected.

Each has a test in Task 2.

---

### Task 1: Settings and start-up check

**Files:**
- Modify: `server/config.py`, `pyproject.toml` (add `pyjwt[crypto]>=2.10` to the `server` group)
- Test: `tests/server/test_auth_settings.py`

**Interfaces:**
- Produces: `Settings` fields `auth_header_name: str = ""`, `auth_issuer: str = ""`, `auth_audience: str = ""`, `auth_verify_audience: bool = True`, `auth_public_key_file: Path | None = None`, `auth_jwks_url: str = ""`, `auth_algorithms: str = "RS256"`, `auth_claim_user_id: str = "sub"`, `auth_claim_name: str = "name"`, `auth_claim_email: str = "email"`, `instructor_claim: str = ""`, `instructor_claim_value: str = ""`, `instructor_ids: str = ""`.
- Produces: `Settings.algorithms() -> list[str]`, `Settings.instructor_id_set() -> frozenset[str]` (comma-separated, trimmed, empties dropped), `Settings.auth_problems() -> list[str]`, `ALLOWED_ALGORITHMS: frozenset[str]`.

- [ ] **Step 1: Write failing tests.** `auth_problems()` returns `[]` for a complete configuration, and one message naming the variable for each of: empty header name; empty issuer; empty audience while `auth_verify_audience` is true (and no message when it is false); neither key source; both key sources; key file that does not exist; JWKS address not starting with `https://`; empty algorithm list; an algorithm outside the allow-list (`HS256`, `none`).
- [ ] **Step 2: Run, see them fail.** `UV_NO_SYNC=1 uv run pytest tests/server/test_auth_settings.py -q`
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run, see them pass.**
- [ ] **Step 5: Commit.**

### Task 2: Token verification

**Files:**
- Create: `server/auth.py`
- Modify: `tests/server/conftest.py` (key pair and token-signing fixtures)
- Test: `tests/server/test_auth.py`

**Interfaces:**
- Consumes: Task 1's `Settings`.
- Produces: `@dataclass(frozen=True) Identity(user_id: str, name: str | None, email: str | None, is_instructor: bool)`; `class InvalidToken(Exception)`; `class KeysUnavailable(Exception)`; `extract_token(header_value: str | None) -> str` (raises `InvalidToken` when empty); `class TokenVerifier` with `__init__(self, settings: Settings)` and `verify(self, header_value: str | None) -> Identity`.
- Fixtures: `signing_key` (RSA 2048 private key), `public_key_file` (PEM path), `auth_settings` (complete `Settings` with issuer `https://issuer.test`, audience `kd-course`, header `X-Auth-Token`), `make_token(**overrides)` returning a signed token valid for five minutes with `sub="u-1"`, `name="Ada"`, `email="ada@example.test"`.

- [ ] **Step 1: Write failing tests.** A good token gives `Identity("u-1", "Ada", "ada@example.test", False)`. Rejected with `InvalidToken`: missing header, garbage text, expired, wrong issuer, wrong audience, signed by another key, no `exp`, and every Review Focus case. Accepted: `bearer <token>` with spaces; wrong audience when `auth_verify_audience` is false; custom claim names; a whole-number user ID (becomes its string); missing name and email (both `None`). Instructor: true when the claim equals the value, when the claim is a list containing it, or when the user ID is in `instructor_ids`; false otherwise. JWKS: with `auth_jwks_url` set and the key client's fetch patched to return the test key set, a token with a matching `kid` verifies; when the fetch raises, `KeysUnavailable`.
- [ ] **Step 2: Run, see them fail.**
- [ ] **Step 3: Implement** with `jwt.decode(..., algorithms=settings.algorithms(), issuer=..., audience=..., leeway=30, options={"require": ["exp", <user id claim>], "verify_aud": ...})`. The file key is loaded once in `__init__`; the JWKS client is `jwt.PyJWKClient(url, cache_keys=True, timeout=5)`. `PyJWKClientConnectionError` becomes `KeysUnavailable`; every other `jwt.PyJWTError` becomes `InvalidToken`.
- [ ] **Step 4: Run, see them pass.**
- [ ] **Step 5: Commit.**

### Task 3: `/api/me` and the start-up refusal

**Files:**
- Modify: `server/main.py`, `docs/operator-guide.md`
- Test: `tests/server/test_me_api.py`

**Interfaces:**
- Consumes: `TokenVerifier`, `InvalidToken`, `KeysUnavailable`, `Settings.auth_problems()`.
- Produces: `class TrackingConfigError(RuntimeError)`; `GET /api/me` returning `{"user_id", "name", "email", "is_instructor"}`.

- [ ] **Step 1: Write failing tests.** Tracking off: `/api/me` is `404` and `/api/config` is unchanged. Tracking on with incomplete settings: `create_app` raises `TrackingConfigError` whose message lists the problems. Tracking on: good token in the configured header gives `200` and the identity; no header gives `401` with body `{"detail": "Not authenticated."}`; a bad token gives the same body; the same token in the wrong header gives `401`; a key fetch failure gives `503`. The `401` response body never contains the failure reason.
- [ ] **Step 2: Run, see them fail.**
- [ ] **Step 3: Implement.** `run()` prints the `TrackingConfigError` message and exits with status 1, as it does for an unbuilt site. Log rejected tokens at warning level with the reason only.
- [ ] **Step 4: Run, see them pass; then `make test`.**
- [ ] **Step 5: Document** the new settings in the operator guide's table, with a "Turning tracking on" section that says storage and the instructor page are not built yet.
- [ ] **Step 6: Commit.**
