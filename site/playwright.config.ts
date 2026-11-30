import { defineConfig } from "@playwright/test";

const PORT = 8123;
const TRACKING_PORT = 8124;
// The tracking test needs a throwaway Postgres database. Without one it is skipped.
const DATABASE = process.env.KD_COURSE_TEST_DATABASE_URL;

const site = {
  command: "uv run kd-course-serve",
  cwd: "..",
  env: { PORT: String(PORT), TRACKING_ENABLED: "false" },
  url: `http://127.0.0.1:${PORT}/api/health`,
  reuseExistingServer: false,
};

const trackedSite = {
  command: "uv run python site/e2e/tracking_server.py",
  cwd: "..",
  env: { PORT: String(TRACKING_PORT) },
  url: `http://127.0.0.1:${TRACKING_PORT}/api/health`,
  reuseExistingServer: false,
};

export default defineConfig({
  testDir: "e2e",
  use: { baseURL: `http://127.0.0.1:${PORT}`, trace: "off" },
  reporter: "list",
  webServer: DATABASE ? [site, trackedSite] : [site],
});
