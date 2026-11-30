# Operator guide

How to run the course site, on your own machine or on a server. No containers
are needed.

## What you need

- Python 3.12 or newer and [uv](https://docs.astral.sh/uv/)
- Node 22 or newer (only to build the site; not needed to serve it)

## Install, build, serve

```bash
make install
```

```bash
make build
```

```bash
make serve
```

Open http://127.0.0.1:8000. `make build` writes the site to `site/dist`;
`make serve` starts one Python process that serves those files and the API.

If you start the server before building, it stops with a message telling you
to build first.

## Settings

Set these as environment variables, or in a `.env` file in the repo root.

| Variable | Default | Meaning |
|---|---|---|
| `HOST` | `127.0.0.1` | Address to listen on. Use `0.0.0.0` to accept connections from other machines. |
| `PORT` | `8000` | Port to listen on. |
| `SITE_DIST` | `site/dist` | Folder holding the built site. |
| `TRACKING_ENABLED` | `false` | Instructor tracking. See "Turning tracking on" below. |

With tracking off, the site has no accounts and no database. Each student's
progress and quiz answers are saved in their own browser.

## Turning tracking on

With tracking on, the site saves each student's completed lessons and quiz
answers on the server instead of in their browser, and every page shows this
notice: "Your progress and quiz answers on this site are visible to your
instructor." Instructors get an "Instructor view" link in that notice.

Tracking needs two things: a way to know who each student is, and a Postgres
database to store their progress in.

### Who the student is

Tracking has no login page. It expects the hosting environment to add a signed
token (a JWT) to every request, in a request header. The server checks the
token's signature, expiry, issuer and audience before it trusts anything in it.

| Variable | Default | Meaning |
|---|---|---|
| `AUTH_HEADER_NAME` | none | The request header that holds the token. A `Bearer ` prefix is accepted. |
| `AUTH_ISSUER` | none | The issuer (`iss`) the token must name. |
| `AUTH_AUDIENCE` | none | The audience (`aud`) the token must name. |
| `AUTH_VERIFY_AUDIENCE` | `true` | Set to `false` only if your tokens carry no audience. |
| `AUTH_PUBLIC_KEY_FILE` | none | Path to the issuer's public key, in PEM format. |
| `AUTH_JWKS_URL` | none | Address of the issuer's key set. Must start with `https://`. |
| `AUTH_ALGORITHMS` | `RS256` | Signing algorithms to accept, separated by commas. |
| `AUTH_CLAIM_USER_ID` | `sub` | The claim that holds the user's ID. |
| `AUTH_CLAIM_NAME` | `name` | The claim that holds the user's name. Optional in the token. |
| `AUTH_CLAIM_EMAIL` | `email` | The claim that holds the user's email. Optional in the token. |
| `INSTRUCTOR_CLAIM` | none | A claim that marks instructors, such as `roles`. |
| `INSTRUCTOR_CLAIM_VALUE` | none | The value of that claim that means "instructor". The claim may be one value or a list. |
| `INSTRUCTOR_IDS` | none | User IDs that are instructors, separated by commas. Use this if the token has no role claim. |

Set exactly one of `AUTH_PUBLIC_KEY_FILE` and `AUTH_JWKS_URL`.

Accepted algorithms are RS256, RS384, RS512, PS256, PS384, PS512, ES256, ES384,
ES512 and EdDSA. Shared-secret algorithms such as HS256 are refused.

Keys published the way an AWS Application Load Balancer does it (one address
per key ID) are not supported yet.


To check your settings, open `/api/me` through the hosting environment. You
should see your own ID, name and email, and whether you count as an instructor.
A `401` answer means the token was missing or failed a check; the server log
says which check, without printing the token. A `503` answer means the key set
address could not be reached.

### The database

Tracking stores progress in Postgres 14 or newer. Create an empty database and
a user that owns it, then set:

| Variable | Default | Meaning |
|---|---|---|
| `DATABASE_URL` | none | For example `postgresql+psycopg://user:password@localhost/kd_course`. |

Create the tables, and run this again after every update of the course:

```bash
make migrate
```

Three tables are created. `students` holds each student's ID from the token,
their name and email, whether they are an instructor, and when they were first
and last seen. `lesson_progress`
holds which lessons each student completed and when. `quiz_attempts` holds
every answer a student gave to a question and whether it was right.

If a save cannot reach the server, the page keeps showing the student's work,
says that some progress is not saved yet, and sends it again later, including
after a reload. Progress a student made in their browser before tracking was
turned on stays in that browser; it is not copied to the server.

Quiz answers are marked in the student's browser, and the browser reports the
result. Treat the results as a guide to who needs help, not as grades.

### The instructor view

Instructors open `/instructor/`. It shows:

- each student, how many lessons they completed, how many questions they got
  right, and when they were last active;
- each lesson, and how many students completed it;
- each question, how many students answered it, how many were right the first
  time and in the end, and the average number of tries.

Who counts as an instructor comes from the token: set `INSTRUCTOR_CLAIM` and
`INSTRUCTOR_CLAIM_VALUE`, or list user IDs in `INSTRUCTOR_IDS`. Anyone else who
opens the page is told it is for instructors and gets no data.

Instructors can read lessons and try questions like anyone else. Their own
progress is kept for them but left out of the class numbers.

Questions are listed by the ID the lesson file gives them, such as `q1`, next
to the lesson's title.

### Start-up checks

If tracking is on and anything is missing or wrong, the server stops at
start-up and lists what to fix: a token setting, a database it cannot reach, or
tables that are missing or out of date. It never runs with tracking on and
tokens unchecked.

## Running as a service (Linux)

Build the site once, then create `/etc/systemd/system/kd-course.service`:

```ini
[Unit]
Description=Knowledge distillation course site
After=network.target

[Service]
User=kdcourse
WorkingDirectory=/opt/KnowledgeDistillation
Environment=HOST=0.0.0.0
Environment=PORT=8000
ExecStart=/usr/local/bin/uv run --no-dev kd-course-serve
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl enable --now kd-course
```

To publish new lessons: pull, run `make build`, then restart the service.

## Building on one machine, serving on another

The serving machine does not need Node. Build on any machine with Node, copy
`site/dist` to the server, and point `SITE_DIST` at it.

## Labs

Lab setup is described in `labs/README.md`. In short: on the GPU machine run
`make install-labs`, which installs PyTorch and the lab software. The site host
never needs these.

Labs are Jupyter notebooks in `labs/`. Students run them on a GPU machine they
reach over SSH. The site only links to them: on the Settings page a student can
save the address they use to open Jupyter (for example `http://localhost:8888`
with an SSH port forward), and lab buttons then open the notebook directly.

## Writing lessons

- Lessons are MDX files in `site/src/content/lessons/<module>/<lesson>.mdx`.
- Modules are listed in `site/src/content/modules.ts`.
- `site/src/content/lessons/00-sample/01-components.mdx` shows every building
  block. Use `client:load` on interactive components.
- `make dev` gives a live-reloading preview while you write.

## Checks

```bash
make test
```

```bash
make e2e
```

`make test` runs the linter, Python tests, site unit tests and type check.
`make e2e` builds the site and runs a browser test against the real server.

The tests for tracking mode need a throwaway Postgres database, and are skipped
without one. To run them, set `KD_COURSE_TEST_DATABASE_URL` to its address
before either command. The tests create, empty and drop the tracking tables in
that database, so never point it at one you use.
