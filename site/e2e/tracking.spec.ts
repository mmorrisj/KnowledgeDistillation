import { readFileSync } from "node:fs";
import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";

const TRACKED = "http://127.0.0.1:8124";
const LESSON = "/modules/00-sample/01-components/";
const LESSON_ID = "00-sample/01-components";
const NOTICE = "Your progress and quiz answers on this site are visible to your instructor.";

test.skip(!process.env.KD_COURSE_TEST_DATABASE_URL, "needs KD_COURSE_TEST_DATABASE_URL");

// The hosting environment adds the token to every request; here the browser does.
const token = () => readFileSync(new URL("./.tracking-token", import.meta.url), "utf8").trim();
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
