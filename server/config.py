"""Runtime settings, read from environment variables."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Only signatures made with a private key. Shared-secret algorithms and "none" are never allowed.
ALLOWED_ALGORITHMS = frozenset(
    {"RS256", "RS384", "RS512", "PS256", "PS384", "PS512", "ES256", "ES384", "ES512", "EdDSA"}
)


def _split(text: str) -> list[str]:
    return [part.strip() for part in text.split(",") if part.strip()]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    tracking_enabled: bool = False
    site_dist: Path = Path("site/dist")
    host: str = "127.0.0.1"
    port: int = 8000

    # Used only when tracking is on. The hosting environment adds a signed token to each
    # request; these say where it is and how to check it.
    auth_header_name: str = ""
    auth_issuer: str = ""
    auth_audience: str = ""
    auth_verify_audience: bool = True
    auth_public_key_file: Path | None = None
    auth_jwks_url: str = ""
    auth_algorithms: str = "RS256"
    auth_claim_user_id: str = "sub"
    auth_claim_name: str = "name"
    auth_claim_email: str = "email"
    instructor_claim: str = ""
    instructor_claim_value: str = ""
    instructor_ids: str = ""

    # Used only when tracking is on: where progress is stored.
    database_url: str = ""

    def algorithms(self) -> list[str]:
        return _split(self.auth_algorithms)

    def instructor_id_set(self) -> frozenset[str]:
        return frozenset(_split(self.instructor_ids))

    def database_problems(self) -> list[str]:
        """What is missing or wrong in the database setting."""
        url = self.database_url.strip()
        if not url:
            return ["DATABASE_URL is not set: the Postgres database that stores progress."]
        if not url.startswith("postgresql+psycopg://"):
            return ["DATABASE_URL must start with postgresql+psycopg://."]
        return []

    def auth_problems(self) -> list[str]:
        """What is missing or wrong in the token settings. Empty means tracking can start."""
        problems = []
        if not self.auth_header_name.strip():
            problems.append("AUTH_HEADER_NAME is not set: the request header that holds the token.")
        if not self.auth_issuer.strip():
            problems.append("AUTH_ISSUER is not set: the issuer the token must name.")
        if self.auth_verify_audience and not self.auth_audience.strip():
            problems.append(
                "AUTH_AUDIENCE is not set: the audience the token must name. If your tokens "
                "carry no audience, set AUTH_VERIFY_AUDIENCE=false."
            )
        if not self.auth_claim_user_id.strip():
            problems.append("AUTH_CLAIM_USER_ID is empty: the claim that holds the user's ID.")

        has_file = self.auth_public_key_file is not None
        has_url = bool(self.auth_jwks_url.strip())
        if has_file and has_url:
            problems.append("Set AUTH_PUBLIC_KEY_FILE or AUTH_JWKS_URL, not both.")
        elif has_file:
            if not self.auth_public_key_file.is_file():
                problems.append(
                    f"AUTH_PUBLIC_KEY_FILE points to '{self.auth_public_key_file}', "
                    "which is not a file."
                )
        elif has_url:
            if not self.auth_jwks_url.strip().startswith("https://"):
                problems.append("AUTH_JWKS_URL must start with https://.")
        else:
            problems.append(
                "Set AUTH_PUBLIC_KEY_FILE (a PEM public key) or AUTH_JWKS_URL (a key set address)."
            )

        algorithms = self.algorithms()
        if not algorithms:
            problems.append("AUTH_ALGORITHMS is empty.")
        for name in algorithms:
            if name not in ALLOWED_ALGORITHMS:
                allowed = ", ".join(sorted(ALLOWED_ALGORITHMS))
                problems.append(
                    f"AUTH_ALGORITHMS has '{name}', which is not allowed. Use {allowed}."
                )
        return problems
