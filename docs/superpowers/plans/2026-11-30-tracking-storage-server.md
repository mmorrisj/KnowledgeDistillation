# Tracking Mode, Slice 2a: Storage on the Server Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** With tracking on, the server stores each identified student's completed lessons and quiz attempts in Postgres and serves them back.

**Architecture:** SQLAlchemy 2 models and an Alembic migration define three tables. A small set of functions reads and writes them. A router, mounted only when tracking is on, exposes them behind the token check from slice 1. `create_app` refuses to build if the database is unreachable or not migrated.

**Tech Stack:** FastAPI, SQLAlchemy 2 (sync, psycopg 3), Alembic, Postgres 16.

**Spec:** `docs/superpowers/specs/2026-11-30-tracking-mode-design.md`. Slice 2 is split: this plan is the server half; the site half (server-backed `ProgressStore`, student notice) follows in its own plan.

## Global Constraints

- With tracking off the server never imports a database driver or opens a connection.
- Every progress route requires a verified token; the student is the token's user, never a value from the request body or path.
- Responses match the site's `Progress` type exactly: `{"lessons": {id: {"completedAt": iso}}, "quizzes": {"<lessonId>#<quizId>": {"attempts": n, "correct": bool, "lastAnswer": text}}}`.
- Names and emails are personal data: never logged.
- Ruff line length 100. Python 3.12.

## Review Focus

- A cross-site page that makes the student's browser post to the API (the hosting environment adds the token to every request) must be refused: writes need the `X-KD-Course: 1` header, which a cross-site form cannot send.
- Completing the same lesson twice keeps the first completion time.
- Two students never see each other's progress.
- IDs with unexpected characters or lengths, and over-long answers, get `422`, not a database error.
- A client that posts attempts in a loop is stopped at 100 attempts per question with `429`.

Each has a test in Task 2 or 3.

---

### Task 1: Tables, migration, settings

**Files:**
- Create: `server/db.py`, `alembic.ini`, `server/migrations/env.py`, `server/migrations/script.py.mako`, `server/migrations/versions/0001_tracking_tables.py`
- Modify: `server/config.py`, `pyproject.toml` (`server` group gains `sqlalchemy>=2.0`, `psycopg[binary]>=3.2`, `alembic>=1.14`), `Makefile` (`migrate` target), `tests/server/conftest.py`, `.github/workflows/ci.yml` (Postgres service on the `python` job, `KD_COURSE_TEST_DATABASE_URL`, fail if a server test is skipped)
- Test: `tests/server/test_db.py`

**Interfaces:**
- Produces: `Settings.database_url: str = ""`; `Settings.database_problems() -> list[str]` (empty URL, or one not starting with `postgresql+psycopg://`).
- Produces in `server/db.py`: `Base`; models `Student(id, external_id unique, name, email, first_seen_at, last_seen_at)`, `LessonProgress(student_id, lesson_id, completed_at; primary key both)`, `QuizAttempt(id, student_id, lesson_id, quiz_id, answer, correct, created_at; index on (student_id, lesson_id, quiz_id))`; `make_engine(url: str) -> Engine`; `schema_problems(engine: Engine) -> list[str]` (cannot connect; or revision is not the newest, with "run `make migrate`").
- Fixtures: `database_url` (from `KD_COURSE_TEST_DATABASE_URL`, skip when unset), `engine` (migrated to newest once per session; the three tables emptied before each test).

- [ ] Tests: migration up from empty creates the three tables and `schema_problems` is empty; after downgrade to base the tables are gone and `schema_problems` names `make migrate`; an unreachable address gives one problem and no exception; `database_problems` cases.
- [ ] Implement. `env.py` takes the address from `Settings().database_url` unless the caller set `sqlalchemy.url`.
- [ ] Run, commit.

### Task 2: Reading and writing progress

**Files:**
- Create: `server/progress.py`
- Test: `tests/server/test_progress_store.py`

**Interfaces:**
- Consumes: Task 1 models; `server.auth.Identity`.
- Produces: `MAX_ATTEMPTS_PER_QUIZ = 100`; `class TooManyAttempts(Exception)`; `touch_student(session, identity: Identity) -> int` (insert or update name, email, `last_seen_at`; returns the row ID); `complete_lesson(session, student_id: int, lesson_id: str) -> datetime` (first completion time is kept); `record_quiz(session, student_id, lesson_id, quiz_id, answer, correct) -> dict` (the quiz record); `load_progress(session, student_id) -> dict` (the `Progress` shape).

- [ ] Tests: first sight creates a student, second updates name and `last_seen_at` without a second row; completing twice returns the same time; quiz record counts attempts, stays correct once correct, reports the last answer; `load_progress` returns only that student's rows, with ISO times ending in `Z` or an offset; the 101st attempt raises `TooManyAttempts`.
- [ ] Implement with `postgresql.insert(...).on_conflict_do_update` / `do_nothing`.
- [ ] Run, commit.

### Task 3: Progress API and the start-up check

**Files:**
- Create: `server/progress_api.py`
- Modify: `server/main.py`, `server/auth.py` (move the request-to-identity step into `identity_dependency(settings, verifier)`), `docs/operator-guide.md`
- Test: `tests/server/test_progress_api.py`

**Interfaces:**
- Produces: `GET /api/progress`; `POST /api/progress/lessons` with `{"lesson_id"}` returning `{"completedAt"}`; `POST /api/progress/quizzes` with `{"lesson_id", "quiz_id", "answer", "correct"}` returning the quiz record. `lesson_id` matches `^[a-z0-9][a-z0-9/_-]{0,119}$`; `quiz_id` matches `^[A-Za-z0-9][A-Za-z0-9:_.-]{0,119}$`; `answer` is at most 2000 characters; `correct` is a strict boolean. All responses carry `Cache-Control: no-store`.

- [ ] Tests: full round trip through the API equals the `Progress` shape; no token `401` on all three routes; write without `X-KD-Course: 1` is `403` and stores nothing; bad IDs, long answer, `"correct": "yes"`, extra student field in the body ignored or refused, all `422` or harmless; two tokens, two students, separate progress; 101st attempt `429`; tracking off: routes are `404` and `create_app` works with no database address; tracking on with no database address, an unreachable one, or an unmigrated one raises `TrackingConfigError` naming the fix.
- [ ] Implement.
- [ ] Operator guide: `DATABASE_URL`, creating the database, `make migrate`, what is stored.
- [ ] `make test`, start the real server against the local database and call the routes with curl, commit.
