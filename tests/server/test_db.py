import sqlalchemy as sa
from alembic import command

from server.config import Settings
from server.db import Base, make_engine, schema_problems
from tests.server.conftest import alembic_config

TABLES = {"students", "lesson_progress", "quiz_attempts", "exercise_results"}


def test_database_setting_problems():
    def problems(url):
        return Settings(_env_file=None, database_url=url).database_problems()

    assert problems("postgresql+psycopg://u:p@localhost/db") == []
    assert "DATABASE_URL" in problems("")[0]
    assert "DATABASE_URL" in problems("   ")[0]
    assert "postgresql+psycopg://" in problems("sqlite:///x.db")[0]
    assert "postgresql+psycopg://" in problems("postgresql://u:p@localhost/db")[0]


def test_migration_makes_the_tables_and_matches_the_models(engine):
    inspector = sa.inspect(engine)
    assert TABLES <= set(inspector.get_table_names())
    assert schema_problems(engine) == []
    for table in Base.metadata.sorted_tables:
        in_database = {column["name"] for column in inspector.get_columns(table.name)}
        assert in_database == {column.name for column in table.columns}
        indexes = {index["name"] for index in inspector.get_indexes(table.name)}
        assert {index.name for index in table.indexes} <= indexes


def test_models_and_migration_do_not_drift(engine):
    from alembic.autogenerate import compare_metadata
    from alembic.runtime.migration import MigrationContext

    def ours(name, type_, parent_names):
        return type_ != "table" or name in TABLES

    with engine.connect() as connection:
        context = MigrationContext.configure(connection, opts={"include_name": ours})
        assert compare_metadata(context, Base.metadata) == []


def test_unmigrated_database_is_reported(migrated):
    engine = make_engine(migrated)
    try:
        command.downgrade(alembic_config(migrated), "base")
        assert not TABLES & set(sa.inspect(engine).get_table_names())
        (problem,) = schema_problems(engine)
        assert "make migrate" in problem
    finally:
        command.upgrade(alembic_config(migrated), "head")
        engine.dispose()


def test_unreachable_database_is_reported_without_the_password():
    engine = make_engine("postgresql+psycopg://kd:s3cret@127.0.0.1:1/nowhere")
    (problem,) = schema_problems(engine)
    assert "connect" in problem
    assert "s3cret" not in problem
