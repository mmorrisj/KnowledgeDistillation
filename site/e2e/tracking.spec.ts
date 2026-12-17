import { readFileSync } from "node:fs";
import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";

const TRACKED = "http://127.0.0.1:8124";
const LESSON = "/modules/00-sample/01-components/";
const LESSON_ID = "00-sample/01-components";
const NOTICE = "Your progress and quiz answers on this site are visible to your instructor.";

test.skip(!process.env.KD_COURSE_TEST_DATABASE_URL, "needs KD_COURSE_TEST_DATABASE_URL");

// The hosting environment adds the token to every request; here the browser does.
const read = (name: string) => readFileSync(new URL(`./${name}`, import.meta.url), "utf8").trim();
const token = () => read(".tracking-token");
test.use({
  baseURL: TRACKED,
  extraHTTPHeaders: process.env.KD_COURSE_TEST_DATABASE_URL ? { "X-Test-Identity": token() } : {},
});

async function hydrated(page: Page) {
  await expect(page.locator("astro-island[ssr]")).toHaveCount(0);
  await page.waitForFunction(() =>
    [...document.querySelectorAll("astro-island")].every((island) => {
      const first = island.firstElementChild;
      return !first || Object.keys(first).some((key) => key.startsWith("__react"));
    }),
  );
}

test("with tracking on, progress is kept on the server and the student is told", async ({ page }) => {
  await page.goto(LESSON);
  await hydrated(page);
  await expect(page.getByText(NOTICE)).toBeVisible();

  await page.getByRole("button", { name: "Train on teacher-generated labels" }).click();
  await expect(page.getByText("Correct.")).toBeVisible();
  await page.getByRole("button", { name: "Mark lesson complete" }).click();
  await expect(page.getByText("Completed", { exact: true })).toBeVisible();

  // The server has it, under this student.
  await expect
    .poll(async () => Object.keys((await (await page.request.get("/api/progress")).json()).lessons))
    .toEqual([LESSON_ID]);
  const saved = await (await page.request.get("/api/progress")).json();
  const quiz = Object.values(saved.quizzes)[0] as { attempts: number; correct: boolean };
  expect(quiz).toMatchObject({ attempts: 1, correct: true });

  // Nothing was kept in the browser: wipe its storage and the progress is still there.
  expect(await page.evaluate(() => localStorage.getItem("kd-course:progress:v1"))).toBeNull();
  await page.evaluate(() => localStorage.clear());
  await page.reload();
  await hydrated(page);
  await expect(page.getByText("Completed", { exact: true })).toBeVisible();
  await expect(page.getByText("Correct.")).toBeVisible();
});

for (const scheme of ["light", "dark"] as const) {
  test(`the tracking notice has no accessibility violations (${scheme})`, async ({ page }) => {
    await page.emulateMedia({ colorScheme: scheme });
    await page.goto(LESSON);
    await hydrated(page);
    await expect(page.getByText(NOTICE)).toBeVisible();
    const results = await new AxeBuilder({ page }).include(".tracking-notice").analyze();
    expect(results.violations).toEqual([]);
  });
}

test("without a token the site still reads, but nothing is saved", async ({ browser }) => {
  const context = await browser.newContext({ baseURL: TRACKED, extraHTTPHeaders: {} });
  const page = await context.newPage();
  await page.goto(LESSON);
  await hydrated(page);
  await expect(page.getByRole("heading", { level: 1, name: "Component sampler" })).toBeVisible();
  expect((await page.request.get("/api/progress")).status()).toBe(401);
  await context.close();
});

test("a student reports exercise results by pasting a code", async ({ page }) => {
  await page.goto("/modules/03-white-box/05-lab-white-box/");
  await hydrated(page);
  const box = page.getByRole("region", { name: "Report your exercise results" });
  await expect(box).toBeVisible();

  // A mistyped code is refused with an explanation, and nothing is recorded.
  await box.getByLabel("Completion code").fill("KD03-7-0000");
  await box.getByRole("button", { name: "Record" }).click();
  await expect(box.getByText(/Copy it again/)).toBeVisible();
  await expect(box.getByText(/Recorded so far/)).toHaveCount(0);

  // The code a notebook printed is recorded, typed in lower case with stray spaces.
  await box.getByLabel("Completion code").fill(`  ${read(".tracking-code").toLowerCase()} `);
  await box.getByRole("button", { name: "Record" }).click();
  await expect(box.getByText("Recorded so far: 2 of 3 exercises passed.")).toBeVisible();
  await expect(box.getByRole("listitem")).toHaveText(["soften passed", "kl_divergence not yet", "kd_loss passed"]);

  // It is still there after a reload, and the box passes the accessibility checks.
  await page.reload();
  await hydrated(page);
  await expect(box.getByText("Recorded so far: 2 of 3 exercises passed.")).toBeVisible();
  for (const scheme of ["light", "dark"] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    const results = await new AxeBuilder({ page }).include(".exercise-code").analyze();
    expect(results.violations).toEqual([]);
  }
});

test("an instructor sees the class; a student does not", async ({ page, browser }) => {
  // The student (this test's default identity) does some work.
  const write = { "X-KD-Course": "1" };
  await page.request.post("/api/progress/lessons", { data: { lesson_id: "01-foundations/01-why-distill" }, headers: write });
  await page.request.post("/api/progress/quizzes", {
    data: { lesson_id: "01-foundations/01-why-distill", quiz_id: "e2e-q", answer: "x", correct: false },
    headers: write,
  });

  // The student is refused, on the page and at the API, and is offered no link.
  await page.goto("/instructor/");
  await hydrated(page);
  await expect(page.getByText("This page is for instructors.")).toBeVisible();
  await expect(page.getByRole("table")).toHaveCount(0);
  await expect(page.getByRole("link", { name: "Instructor view" })).toHaveCount(0);
  expect((await page.request.get("/api/instructor/summary")).status()).toBe(403);

  // The instructor gets a link from any page, and the tables.
  const context = await browser.newContext({
    baseURL: TRACKED,
    extraHTTPHeaders: { "X-Test-Identity": read(".tracking-instructor-token") },
  });
  const teacher = await context.newPage();
  await teacher.goto(LESSON);
  await hydrated(teacher);
  await teacher.getByRole("link", { name: "Instructor view" }).click();
  await expect(teacher.getByRole("heading", { level: 1, name: "Instructor view" })).toBeVisible();
  await hydrated(teacher);

  const student = teacher.getByRole("row", { name: /Test Student/ });
  await expect(student).toBeVisible();
  await expect(student).toContainText(/1 of \d+ \(/);
  await expect(teacher.getByRole("row", { name: /Why distill/ }).first()).toContainText(/[12] of \d+ \(/);
  await expect(teacher.getByRole("row", { name: /e2e-q/ })).toContainText("0 of 1 (0%)");

  // A real question shows its wording, read from the lesson file when the site was built.
  await page.request.post("/api/progress/quizzes", {
    data: { lesson_id: "01-foundations/01-why-distill", quiz_id: "when-to-distill", answer: "x", correct: true },
    headers: write,
  });
  await teacher.reload();
  await hydrated(teacher);
  await expect(
    teacher.getByRole("row", { name: /Which of these is the best candidate for distillation\?/ }),
  ).toContainText("ID when-to-distill");

  // The exercises the student reported with a code show in the class view.
  await expect(student).toContainText(/2 of 30 \(7%\)/);
  const softenRow = teacher.getByRole("row", { name: /soften/ });
  await expect(softenRow).toContainText("White-box distillation");
  await expect(softenRow).toContainText("1 of 1 (100%)");
  await expect(teacher.getByRole("row", { name: /kl_divergence/ })).toContainText("0 of 1 (0%)");

  // The instructor can download the class as CSV files; the student cannot.
  const [download] = await Promise.all([
    teacher.waitForEvent("download"),
    teacher.getByRole("link", { name: "Answers (CSV)" }).click(),
  ]);
  expect(download.suggestedFilename()).toMatch(/^kd-course-answers-\d{4}-\d{2}-\d{2}\.csv$/);
  const csv = readFileSync(await download.path(), "utf8");
  expect(csv.split("\r\n")[0]).toContain("student_id,user_id,name,lesson_id,question_id,attempt,answer,right,answered_at");
  expect(csv).toContain("Test Student,01-foundations/01-why-distill,when-to-distill,1,x,yes");
  expect(csv).not.toContain("Test Instructor");
  expect((await page.request.get("/api/instructor/export/answers.csv")).status()).toBe(403);

  // Opening the student shows their lessons and the answers they gave.
  await teacher.getByRole("link", { name: "Test Student" }).click();
  await expect(teacher.getByRole("heading", { level: 2, name: "Test Student" })).toBeVisible();
  await expect(teacher).toHaveURL(/\?student=\d+$/);
  const answered = teacher.getByRole("row", { name: /Which of these is the best candidate for distillation\?/ });
  await expect(answered).toContainText("Right first time");
  await expect(answered.getByRole("listitem")).toHaveText(["x (right)"]);
  await expect(teacher.getByRole("row", { name: /e2e-q/ })).toContainText("Not right yet");
  const reported = teacher.getByText(/What Test Student has reported/).locator("xpath=ancestor::table");
  await expect(reported.getByRole("row", { name: /kd_loss/ })).toContainText("Passed");
  await expect(reported.getByRole("row", { name: /kl_divergence/ })).toContainText("Not yet");

  // The student cannot read that record, even with its address.
  const studentAddress = new URL(teacher.url()).search;
  const record = `/api/instructor/students/${studentAddress.split("=")[1]}`;
  expect((await page.request.get(record)).status()).toBe(403);
  await page.goto(`/instructor/${studentAddress}`);
  await hydrated(page);
  await expect(page.getByText("This page is for instructors.")).toBeVisible();
  await expect(page.getByRole("table")).toHaveCount(0);

  for (const scheme of ["light", "dark"] as const) {
    await teacher.emulateMedia({ colorScheme: scheme });
    const results = await new AxeBuilder({ page: teacher }).analyze();
    expect(results.violations.filter((v) => v.impact === "serious" || v.impact === "critical")).toEqual([]);
  }

  // Back to the class, with the browser's own button.
  await teacher.goBack();
  await expect(teacher.getByRole("row", { name: /Test Student/ })).toBeVisible();
  for (const scheme of ["light", "dark"] as const) {
    await teacher.emulateMedia({ colorScheme: scheme });
    const results = await new AxeBuilder({ page: teacher }).analyze();
    expect(results.violations.filter((v) => v.impact === "serious" || v.impact === "critical")).toEqual([]);
  }
  await context.close();
});
