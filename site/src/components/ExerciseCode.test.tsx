import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { resetSiteConfig } from "../lib/siteConfig";
import ExerciseCode, { CODE_MESSAGES } from "./ExerciseCode";

type Reply = [number, unknown];

/** A stand-in server. `get` answers the first load; `post` answers a pasted code. */
function serve(get: Reply, post?: Reply | Error) {
  const calls: { url: string; method: string; headers: Record<string, string>; body: unknown }[] = [];
  vi.stubGlobal("fetch", async (url: string, init?: RequestInit) => {
    const method = init?.method ?? "GET";
    calls.push({
      url,
      method,
      headers: (init?.headers ?? {}) as Record<string, string>,
      body: init?.body ? JSON.parse(String(init.body)) : undefined,
    });
    const reply = method === "GET" ? get : post;
    if (reply instanceof Error) throw reply;
    const [status, body] = reply ?? [500, null];
    return { ok: status >= 200 && status < 300, status, json: async () => body };
  });
  return calls;
}

async function paste(text: string) {
  fireEvent.change(screen.getByLabelText("Completion code"), { target: { value: text } });
  await act(async () => {
    fireEvent.click(screen.getByRole("button", { name: "Record" }));
  });
}

const stored = { soften: true, kl_divergence: false, kd_loss: true };

describe("ExerciseCode", () => {
  beforeEach(() => resetSiteConfig({ trackingEnabled: true }));
  afterEach(() => {
    vi.unstubAllGlobals();
    resetSiteConfig();
  });

  it("renders nothing, and asks for nothing, when the site does not record progress", async () => {
    resetSiteConfig({ trackingEnabled: false });
    const calls = serve([200, {}]);
    const { container } = render(<ExerciseCode module="03-white-box" />);
    await act(async () => {});
    expect(container).toBeEmptyDOMElement();
    expect(calls).toEqual([]);
  });

  it("shows what is already recorded for this module only", async () => {
    serve([200, { "03-white-box": stored, "05-lora": { lora_forward: true } }]);
    render(<ExerciseCode module="03-white-box" />);
    expect(await screen.findByText("Recorded so far: 2 of 3 exercises passed.")).toBeInTheDocument();
    expect(screen.getAllByRole("listitem").map((item) => item.textContent)).toEqual([
      "soften passed",
      "kl_divergence not yet",
      "kd_loss passed",
    ]);
    expect(screen.queryByText(/lora_forward/)).toBeNull();
  });

  it("records a pasted code with the header the server requires, and shows the result", async () => {
    const calls = serve([200, {}], [200, { module: "03-white-box", exercises: stored, passed: 2, total: 3 }]);
    render(<ExerciseCode module="03-white-box" />);
    await screen.findByLabelText("Completion code");
    expect(screen.getByRole("button", { name: "Record" })).toBeDisabled();
    await paste("  kd03-5-abcd ");
    const post = calls.find((call) => call.method === "POST")!;
    expect(post.url).toBe("/api/progress/exercises");
    expect(post.body).toEqual({ code: "kd03-5-abcd" });
    expect(post.headers["X-KD-Course"]).toBe("1");
    expect(await screen.findByText("Recorded.")).toBeInTheDocument();
    expect(screen.getByText("Recorded so far: 2 of 3 exercises passed.")).toBeInTheDocument();
    expect(screen.getByLabelText("Completion code")).toHaveValue("");
  });

  it("says so when the code is for another module, and keeps this module's list as it was", async () => {
    serve([200, { "03-white-box": stored }], [200, { module: "05-lora", exercises: { lora_forward: true } }]);
    render(<ExerciseCode module="03-white-box" />);
    await screen.findByText("Recorded so far: 2 of 3 exercises passed.");
    await paste("KD05-1-ABCD");
    expect(await screen.findByText(/for another module \(05-lora\)/)).toBeInTheDocument();
    expect(screen.getByText("Recorded so far: 2 of 3 exercises passed.")).toBeInTheDocument();
  });

  it("shows the server's explanation for a code that is not valid, and keeps what was typed", async () => {
    serve([200, {}], [422, { detail: "That is not a valid code. Copy it again from the last cell of the exercise notebook." }]);
    render(<ExerciseCode module="03-white-box" />);
    await screen.findByLabelText("Completion code");
    await paste("KD03-7-0000");
    expect(await screen.findByText(/Copy it again/)).toBeInTheDocument();
    expect(screen.getByLabelText("Completion code")).toHaveValue("KD03-7-0000");
  });

  it.each([
    ["a server error", [500, null] as Reply, CODE_MESSAGES.failed],
    ["no connection", new TypeError("Failed to fetch"), CODE_MESSAGES.failed],
    ["no identity", [401, { detail: "Not authenticated." }] as Reply, CODE_MESSAGES.signedOut],
    ["a validation list, not a sentence", [422, { detail: [{ msg: "x" }] }] as Reply, "That is not a valid code."],
  ])("explains %s", async (_name, reply, message) => {
    serve([200, {}], reply);
    render(<ExerciseCode module="03-white-box" />);
    await screen.findByLabelText("Completion code");
    await paste("KD03-7-ABCD");
    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent(message));
  });

  it("still offers the box when the first load fails", async () => {
    serve(new Error("down") as unknown as Reply);
    vi.stubGlobal("fetch", async () => {
      throw new TypeError("Failed to fetch");
    });
    render(<ExerciseCode module="03-white-box" />);
    expect(await screen.findByLabelText("Completion code")).toBeInTheDocument();
  });
});
