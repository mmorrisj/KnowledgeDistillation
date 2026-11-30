# Tracking Mode, Slice 3: Instructor Page Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** An instructor opens `/instructor/` and sees completion per student and per lesson, and quiz results per question.

**Architecture:** One instructor-only route returns the whole class summary as JSON. A static page holds a React island that is given the course outline at build time, fetches the summary, and renders three tables. The page shell is public; the data is not.

**Tech Stack:** FastAPI, SQLAlchemy 2, React 19 island in Astro, Vitest, Playwright.

**Spec:** `docs/superpowers/specs/2026-11-30-tracking-mode-design.md` (slice 3).

## Global Constraints

- Only a caller whose verified token marks them as an instructor gets the summary. Everyone else gets `403`; no token gets `401`. The response is never cached.
- The page shows names and emails, so nothing about students is in the built HTML: it arrives only from the API.
- Quiz results are reported by students' browsers. The page says so.
- WCAG AA in both themes; tables have captions and header cells.

## Review Focus

- A student (valid token, not an instructor) calling the route or opening the page sees no other student's data.
- A class with no students, and a student with no activity, render without errors or divide-by-zero.
- Progress on a lesson or question the current course outline does not list (a renamed or hidden lesson) is still shown, not dropped.
- A student with no name in their token is listed by email, or by user ID if there is no email.
- "Right first time" counts the first attempt only, even after later attempts.

---

### Task 1: Summary route

**Files:** create `server/instructor.py`, `server/instructor_api.py`; modify `server/main.py`; tests `tests/server/test_instructor_api.py`.

**Interfaces:**
- `load_summary(session) -> dict` with `{"students": [{"id", "userId", "name", "email", "firstSeenAt", "lastSeenAt", "lessons": {lessonId: completedAt}, "questionsAnswered", "questionsCorrect"}], "questions": [{"lessonId", "quizId", "students", "correctFirstTry", "correctEventually", "attempts"}]}`. Students sorted by name then ID; questions by lesson then quiz ID.
- `GET /api/instructor/summary`.

### Task 2: Page

**Files:** create `site/src/lib/instructor.ts` (pure functions and types, with tests), `site/src/components/InstructorDashboard.tsx` (with tests), `site/src/pages/instructor.astro`; modify `site/src/components/TrackingNotice.tsx` (a link to the page for instructors), `site/src/styles/base.css`.

**Interfaces:**
- `displayName(student) -> string`; `lessonRows(outline, students)`; `questionRows(outline, questions)`; `percent(part, whole) -> number` (0 when whole is 0).
- `InstructorDashboard({ outline })` where `outline` is `{ title, lessons: { id, title }[] }[]`.

### Task 3: Browser test and docs

**Files:** modify `site/e2e/tracking_server.py` (an instructor token, `INSTRUCTOR_CLAIM`), `site/e2e/tracking.spec.ts`, `docs/operator-guide.md`.
