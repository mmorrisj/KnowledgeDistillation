# Tracking Mode: Short Design

Date: 2026-11-30
Status: approved by the course owner in conversation

This note fills in the "Progress and tracking" section of
`2026-11-19-kd-course-platform-design.md`. That section still holds; this note
records how the work is sliced and the calls made since.

## Intent

On the purpose-built instance, the instructor can see each student's progress
and quiz results. Students do not log in: the hosting environment adds a signed
token (JWT) to every request, and the server reads the student's identity from
it. Everywhere else tracking stays off, with no database and no accounts.

## Goals, non-goals, anti-goals

- Goal: tracking is one switch, `TRACKING_ENABLED`, default `false`.
- Goal: the header name, key location and claim names are settings, because
  the course owner does not know them yet.
- Non-goal: a login page, sessions, or issuing tokens.
- Non-goal: grades or exports.
- Anti-goal: a server that accepts a token it has not verified, or that starts
  with tracking on and verification settings missing.
- Anti-goal: tracking that is on without the student being told.

## Approaches

The platform design fixed the shape (verify a token from a request header,
store in Postgres, instructor page). What was open is how to deliver it.

1. **One pull request with everything.** Fewest hand-offs, but a large change
   to review, and nothing usable until the end.
2. **Three slices, each usable alone: identity, storage, instructor page.**
   Chosen. The owner prefers small increments, and the identity slice can be
   tried against the real hosting environment as soon as the header and keys
   are known, before any database exists.
3. **Storage first with a fake identity.** Rejected: it would put an
   unauthenticated write path in the server, even if briefly.

## The three slices

1. **Identity.** Settings, token verification, and `GET /api/me`.
2. **Storage.** Postgres tables `students`, `lesson_progress`,
   `quiz_attempts` (SQLAlchemy 2, Alembic), the progress API, a server-backed
   `ProgressStore` in the site, and an on-screen notice that progress is
   visible to the instructor.
3. **Instructor page.** Completion per student and per lesson, quiz results
   per question, open only to instructors.

## Builder's calls for slice 1 (not confirmed by the course owner)

- Tokens are verified with PyJWT.
- The key comes from exactly one of `AUTH_PUBLIC_KEY_FILE` (a PEM file) or
  `AUTH_JWKS_URL` (an `https` address), or, added on 2026-12-01 at the owner's
  request, `AUTH_ALB_ARN` for tokens from an AWS Application Load Balancer,
  whose keys are fetched one address per key ID.
- Allowed algorithms: RS256/384/512, PS256/384/512, ES256/384/512, EdDSA.
  Default `RS256`. Shared-secret algorithms and `none` are refused at start-up.
- The issuer is always checked. The audience is checked unless the operator
  sets `AUTH_VERIFY_AUDIENCE=false`, for hosting environments whose tokens
  carry no audience.
- Tokens must carry an expiry. Clock differences of up to 30 seconds are
  tolerated.
- Claim names default to `sub`, `name` and `email`.
- A request with a missing or bad token gets `401` with one fixed message.
  The reason is logged without the token or its claims.
- If the key set cannot be fetched, the answer is `503`, not `401`.
- With tracking off, `/api/me` answers `404`.

## Left to the builder

- Module and function names, test layout.
- Table columns and API shapes for slices 2 and 3, to be set in their plans.
