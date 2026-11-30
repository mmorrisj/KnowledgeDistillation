"""Alembic entry point: connects to the tracking database and runs migrations."""

from alembic import context
from sqlalchemy import create_engine

from server.config import Settings
from server.db import Base

config = context.config
target_metadata = Base.metadata


def _url() -> str:
    # Tests pass an address directly; otherwise use the server's own setting.
    url = config.get_main_option("sqlalchemy.url") or Settings().database_url
    if not url:
        raise SystemExit("error: DATABASE_URL is not set, so there is no database to migrate.")
    return url


def run() -> None:
    if context.is_offline_mode():
        context.configure(url=_url(), target_metadata=target_metadata, literal_binds=True)
        with context.begin_transaction():
            context.run_migrations()
        return
    engine = create_engine(_url())
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


run()
