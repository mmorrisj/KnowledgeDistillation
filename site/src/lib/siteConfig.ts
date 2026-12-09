import { STATIC_PREVIEW } from "./paths";

export type SiteConfig = { trackingEnabled: boolean };

/** The last answer the server gave, so one failed request does not change how a page behaves. */
export const TRACKING_KEY = "kd-course:tracking:v1";

function remembered(): boolean {
  try {
    return localStorage.getItem(TRACKING_KEY) === "true";
  } catch {
    return false;
  }
}

function remember(value: boolean): void {
  try {
    localStorage.setItem(TRACKING_KEY, String(value));
  } catch {
    // Without storage the next failed request falls back to "off".
  }
}

/**
 * Ask the server whether instructor tracking is on.
 * If the request fails, use the last answer it gave; with no earlier answer, tracking is off.
 */
export async function loadSiteConfig(
  fetchFn: typeof fetch = fetch,
  staticPreview: boolean = STATIC_PREVIEW,
): Promise<SiteConfig> {
  // A build with no server behind it has nothing to ask.
  if (staticPreview) return { trackingEnabled: false };
  try {
    const response = await fetchFn("/api/config", { headers: { Accept: "application/json" } });
    if (!response.ok) throw new Error(`status ${response.status}`);
    const data: unknown = await response.json();
    const value = (data as { tracking_enabled?: unknown } | null)?.tracking_enabled;
    if (typeof value !== "boolean") throw new Error("unexpected answer");
    remember(value);
    return { trackingEnabled: value };
  } catch {
    return { trackingEnabled: remembered() };
  }
}

let shared: Promise<SiteConfig> | null = null;

/** One request per page view, shared by everything that needs the answer. */
export function getSiteConfig(): Promise<SiteConfig> {
  shared ??= loadSiteConfig();
  return shared;
}

/** Test hook. */
export function resetSiteConfig(config?: SiteConfig): void {
  shared = config ? Promise.resolve(config) : null;
}
