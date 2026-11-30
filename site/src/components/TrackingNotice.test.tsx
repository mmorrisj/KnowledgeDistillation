import { act, render, screen, waitFor } from "@testing-library/react";
import { getProgressStore, setProgressStore } from "../lib/progress";
import { resetSiteConfig } from "../lib/siteConfig";
import TrackingNotice, { NOTICE, UNSAVED } from "./TrackingNotice";

describe("TrackingNotice", () => {
  beforeEach(() => {
    localStorage.clear();
    setProgressStore(null);
  });
  afterEach(() => {
    vi.unstubAllGlobals();
    resetSiteConfig();
  });

  it("renders nothing with tracking off", async () => {
    resetSiteConfig({ trackingEnabled: false });
    const { container } = render(<TrackingNotice />);
    await act(async () => {});
    expect(container).toBeEmptyDOMElement();
  });

  it("tells the student when tracking is on", async () => {
    resetSiteConfig({ trackingEnabled: true });
    vi.stubGlobal("fetch", async () => ({
      ok: true,
      status: 200,
      json: async () => ({ lessons: {}, quizzes: {} }),
    }));
    render(<TrackingNotice />);
    expect(await screen.findByText(NOTICE)).toBeInTheDocument();
    expect(screen.getByRole("status")).toBeEmptyDOMElement();
  });

  it("says so while saves are waiting, and stops once they are sent", async () => {
    resetSiteConfig({ trackingEnabled: true });
    let online = false;
    vi.stubGlobal("fetch", async () => {
      if (!online) throw new TypeError("Failed to fetch");
      return { ok: true, status: 200, json: async () => ({ lessons: {}, quizzes: {} }) };
    });
    render(<TrackingNotice />);
    await screen.findByText(NOTICE);
    await act(() => getProgressStore().completeLesson("m/a"));
    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent(UNSAVED));
    online = true;
    await act(() => getProgressStore().completeLesson("m/b"));
    await waitFor(() => expect(screen.getByRole("status")).toBeEmptyDOMElement());
  });
});
