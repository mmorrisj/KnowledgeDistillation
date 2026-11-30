# Tracking Mode, Slice 2b: The Site Saves to the Server Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** When the server says tracking is on, the site loads and saves progress through the API instead of the browser, and tells the student their progress is visible to the instructor.

**Architecture:** `getProgressStore()` returns a store that asks `/api/config` once and then hands every call to either the existing `LocalProgressStore` or a new `ServerProgressStore`. Lessons and components do not change. A small notice in the page header appears only when tracking is on.

**Tech Stack:** TypeScript, React 19 island, Vitest, Playwright.

**Spec:** `docs/superpowers/specs/2026-11-30-tracking-mode-design.md` (slice 2); API in `docs/superpowers/plans/2026-11-30-tracking-storage-server.md`.

## Global Constraints

- With tracking off the site behaves exactly as before and makes no request other than `GET /api/config`.
- Writes send `X-KD-Course: 1` and a JSON body.
- A student must never be tracked without the notice showing.
- The notice text is exactly: "Your progress and quiz answers on this site are visible to your instructor."
- WCAG AA contrast in both themes; the notice passes the existing axe checks.

## Review Focus

- A save that fails (connection lost, server restarting) must not lose the student's click: the page keeps showing it, and it is sent again later, including after a reload.
- A save the server refuses for good (`422`, `403`, `429`) is dropped, not retried forever.
- `/api/config` failing on a tracked site must not quietly switch that page to browser storage: the last known answer is used.
- A subscriber added before the store has chosen still receives later changes.
- Stored retry data that is corrupt or of the wrong shape is ignored.

---

### Task 1: Site config and the server-backed store

**Files:**
- Create: `site/src/lib/siteConfig.ts`, `site/src/lib/serverProgress.ts`, tests beside each
- Modify: `site/src/lib/progress.ts`

**Interfaces:**
- `siteConfig.ts`: `TRACKING_KEY = "kd-course:tracking:v1"`; `loadSiteConfig(fetchFn?): Promise<{ trackingEnabled: boolean }>` (remembers the answer in the browser; on any failure returns the remembered answer, `false` if none); `getSiteConfig()` (one shared promise per page); `resetSiteConfig()` for tests.
- `serverProgress.ts`: `OUTBOX_KEY = "kd-course:outbox:v1"`; `class ServerProgressStore implements ProgressStore` with `constructor(fetchFn?, storage?)`, plus `pendingCount(): number` and `subscribePending(fn: (count: number) => void): () => void`.
- `progress.ts`: `class ChosenProgressStore implements ProgressStore` with `constructor(choose: () => Promise<ProgressStore>)`; `getProgressStore()` returns one built from `getSiteConfig()`; `getServerStore(): ServerProgressStore | null` (set once the choice is made).

- [ ] Tests, then implementation, then commit.

### Task 2: The notice

**Files:**
- Create: `site/src/components/TrackingNotice.tsx` and its test
- Modify: `site/src/layouts/BaseLayout.astro`, `site/src/styles/base.css`

- [ ] Renders nothing with tracking off. With tracking on, shows the exact notice text; when saves are waiting, also "Some progress is not saved yet. It will be sent when the connection returns." in a `role="status"` element.

### Task 3: Browser test against the real server with tracking on

**Files:**
- Create: `site/e2e/tracking_server.py`, `site/e2e/tracking.spec.ts`
- Modify: `site/playwright.config.ts`, `.github/workflows/ci.yml` (Postgres service on the `e2e` job), `.gitignore`, `docs/operator-guide.md`

- [ ] `tracking_server.py` makes a key pair, writes a one-hour token to `site/e2e/.tracking-token`, migrates the test database, empties the three tables, and serves the built site on port 8124 with tracking on. Playwright starts it only when `KD_COURSE_TEST_DATABASE_URL` is set; the spec is skipped otherwise.
- [ ] The spec sends the token in the configured header, checks the notice shows and passes axe, answers a quiz, completes a lesson, reloads with browser storage cleared, and still sees both; it then checks the rows through `GET /api/progress`.
- [ ] `make test`, `make e2e`, commit.
