import { loadSiteConfig, TRACKING_KEY } from "./siteConfig";

const answer = (body: unknown, ok = true) =>
  (async () => ({ ok, status: ok ? 200 : 500, json: async () => body })) as unknown as typeof fetch;
const failing = (async () => {
  throw new Error("offline");
}) as unknown as typeof fetch;

describe("loadSiteConfig", () => {
  beforeEach(() => localStorage.clear());

  it("reads the server's answer and remembers it", async () => {
    expect(await loadSiteConfig(answer({ tracking_enabled: true }))).toEqual({ trackingEnabled: true });
    expect(localStorage.getItem(TRACKING_KEY)).toBe("true");
    expect(await loadSiteConfig(answer({ tracking_enabled: false }))).toEqual({ trackingEnabled: false });
    expect(localStorage.getItem(TRACKING_KEY)).toBe("false");
  });

  it("is off when the server cannot be asked and nothing is remembered", async () => {
    expect(await loadSiteConfig(failing)).toEqual({ trackingEnabled: false });
    expect(await loadSiteConfig(answer({}, false))).toEqual({ trackingEnabled: false });
  });

  it("uses the last answer when a later request fails", async () => {
    await loadSiteConfig(answer({ tracking_enabled: true }));
    expect(await loadSiteConfig(failing)).toEqual({ trackingEnabled: true });
    expect(await loadSiteConfig(answer({ tracking_enabled: true }, false))).toEqual({ trackingEnabled: true });
  });

  it("does not trust an answer of the wrong shape", async () => {
    for (const body of [null, {}, { tracking_enabled: "true" }, { tracking_enabled: 1 }, []]) {
      expect(await loadSiteConfig(answer(body))).toEqual({ trackingEnabled: false });
    }
    expect(localStorage.getItem(TRACKING_KEY)).toBeNull();
  });

  it("asks nothing and is off in a build with no server, whatever was remembered", async () => {
    localStorage.setItem(TRACKING_KEY, "true");
    let asked = 0;
    const counting = (async () => {
      asked += 1;
      return { ok: true, status: 200, json: async () => ({ tracking_enabled: true }) };
    }) as unknown as typeof fetch;
    expect(await loadSiteConfig(counting, true)).toEqual({ trackingEnabled: false });
    expect(asked).toBe(0);
  });
});
