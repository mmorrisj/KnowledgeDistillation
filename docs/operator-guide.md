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

Set exactly one of `AUTH_PUBLIC_KEY_FILE`, `AUTH_JWKS_URL` and `AUTH_ALB_ARN` (see below).

Accepted algorithms are RS256, RS384, RS512, PS256, PS384, PS512, ES256, ES384,
ES512 and EdDSA. Shared-secret algorithms such as HS256 are refused.

### Behind an AWS Application Load Balancer

If the load balancer signs users in (its "authenticate" listener action), it
adds the token itself. Use these settings in place of a key file or key set
address:

| Variable | Value |
|---|---|
| `AUTH_HEADER_NAME` | `x-amzn-oidc-data` |
| `AUTH_ALB_ARN` | The load balancer's ARN, such as `arn:aws:elasticloadbalancing:us-east-1:123456789012:loadbalancer/app/my-lb/50dc6c495c0c9188`. |
| `AUTH_ISSUER` | Your identity provider's issuer address, as configured on the load balancer. |

`AUTH_AUDIENCE` and `AUTH_ALGORITHMS` are not used: these tokens carry no
audience and are always signed with ES256. The server checks that each token
was signed by the load balancer named in `AUTH_ALB_ARN`, which stops a token
from someone else's load balancer being accepted.

The server fetches the load balancer's public keys from AWS over HTTPS, so the
site host needs outbound access to `public-keys.auth.elb.<region>.amazonaws.com`
(in GovCloud, `s3-<region>.amazonaws.com`). The China regions are not supported.

Make sure the site can only be reached through the load balancer. Otherwise
someone could reach it directly and the token check would be the only thing in
their way.

The claim names depend on your identity provider. `sub` is always present; name
and email usually are. Open `/api/me` to see what the server reads.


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

Four tables are created. `students` holds each student's ID from the token,
their name and email, whether they are an instructor, and when they were first
and last seen. `lesson_progress`
holds which lessons each student completed and when. `quiz_attempts` holds
every answer a student gave to a question and whether it was right. `exercise_results`
holds which exercises each student has reported passing.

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

The page also shows exercises: how many each student has reported passing, and
for each exercise how many students passed it. Students write the exercises in
notebooks on the GPU machine, which the site cannot see. So the last cell of
each exercise notebook prints a short code, such as `KD03-7-X2PM`, and the
student pastes it into a box on that module's lab lesson. The code records
which exercises passed. It is the student's own report: it is not secret and
could be made up, so treat it like the quiz results, as a guide and not a
grade. A student who has not pasted a code may still have done the work.

Selecting a student's name opens that student: every lesson with the date they
completed it, and every answer they gave to each question, in order, marked
right or wrong. The address changes to `/instructor/?student=<number>`, so it
can be bookmarked, and the browser's Back button returns to the class.

The page also offers four CSV files to download, for use in a spreadsheet:

| File | One row per | Columns |
|---|---|---|
| Students | student | ID, user ID, name, email, lessons completed, questions answered, questions right, first seen, last active |
| Lessons completed | lesson a student completed | student, lesson ID, when |
| Answers | answer a student gave | student, lesson ID, question ID, attempt number, answer, right or not, when |
| Exercises | exercise a student has reported | student, module, exercise, passed or not, when |

Lessons and questions appear by ID, as in the lesson files, and times are in
UTC. Instructors are left out, as on the page. The files hold students' names
and emails, so store and share them as carefully as a class list.

Text that a spreadsheet would treat as a formula (starting with `=`, `+`, `-`
or `@`) is written with a leading apostrophe, so it is shown, not run.

Who counts as an instructor comes from the token: set `INSTRUCTOR_CLAIM` and
`INSTRUCTOR_CLAIM_VALUE`, or list user IDs in `INSTRUCTOR_IDS`. Anyone else who
opens the page is told it is for instructors and gets no data.

Instructors can read lessons and try questions like anyone else. Their own
progress is kept for them but left out of the class numbers.

Each question is shown with its wording, which is read from the lesson files
when the site is built. For a sorting drill, each statement is its own row. A
question that has since been removed or renamed in the lesson shows only its
ID.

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

## Public preview on GitHub Pages

The repository can publish the lessons to GitHub Pages, as a preview anyone
with the address can read. It is the site with tracking off: lessons,
interactive parts, and progress saved in the reader's browser. There is no
server behind it, so there is no instructor view and nothing is recorded.

To turn it on, open the repository on GitHub and go to Settings, then Pages,
and set the source to "GitHub Actions". Do not choose "Deploy from a branch": with
that setting GitHub also tries to build the repository with Jekyll on every
push, which fails on this project's files and sends a failure email each time,
even though the real site still publishes. After that, every change merged to
`main` is published by the "Pages preview" workflow. You can also run that
workflow by hand from the Actions tab. To turn the preview off, disable the
workflow or unpublish the site on the same Pages settings page.

Pages serves the site from a sub-path, `https://<owner>.github.io/<repository>/`.
Two build settings handle that, and you can use them for any other static host:

| Variable | Meaning |
|---|---|
| `SITE_BASE` | The sub-path the site is served from, such as `/KnowledgeDistillation`. Leave unset to serve from the root of a domain. |
| `PUBLIC_STATIC_PREVIEW` | Set to `true` for a build with no server. The site then never asks for the API. |

Both are read when the site is built, not when it is served. The Python server
serves the site from the root of a domain, so leave both unset for it.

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
- Link to the site's own pages with `pagePath()` from `site/src/lib/paths.ts`, so
  links also work when the site is served from a sub-path. A check in CI fails
  if a link points at the root of the domain.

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
