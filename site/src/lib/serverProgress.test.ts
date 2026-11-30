import { ChosenProgressStore, LocalProgressStore, type Progress, type ProgressStore } from "./progress";
import { OUTBOX_KEY, ServerProgressStore } from "./serverProgress";

type Call = { url: string; method: string; headers: Record<string, string>; body: unknown };

/** A stand-in for the course server: stores progress the way the real API does. */
function fakeServer() {
  const state: Progress = { lessons: {}, quizzes: {} };
  const calls: Call[] = [];
  let mode: "ok" | "offline" | "error" | "refuse" = "ok";

  const reply = (status: number, body: unknown) =>
    ({ ok: status >= 200 && status < 300, status, json: async () => body }) as Response;

  const fetchFn = (async (url: string, init?: RequestInit) => {
    const call = {
      url,
      method: init?.method ?? "GET",
      headers: (init?.headers ?? {}) as Record<string, string>,
      body: init?.body ? JSON.parse(String(init.body)) : undefined,
    };
    calls.push(call);
    if (mode === "offline") throw new TypeError("Failed to fetch");
    if (mode === "error") return reply(503, { detail: "down" });
    if (call.method === "GET") return reply(200, structuredClone(state));
    if (mode === "refuse") return reply(422, { detail: "bad" });
    const body = call.body as { lesson_id: string; quiz_id: string; answer: string; correct: boolean };
    if (url === "/api/progress/lessons") {
      state.lessons[body.lesson_id] ??= { completedAt: "2026-11-30T10:00:00+00:00" };
      return reply(200, state.lessons[body.lesson_id]);
    }
    const key = `${body.lesson_id}#${body.quiz_id}`;
    const previous = state.quizzes[key];
    state.quizzes[key] = {
      attempts: (previous?.attempts ?? 0) + 1,
      correct: body.correct || (previous?.correct ?? false),
      lastAnswer: body.answer,
    };
    return reply(200, state.quizzes[key]);
  }) as unknown as typeof fetch;

  return {
    fetchFn,
    state,
    calls,
    writes: () => calls.filter((call) => call.method === "POST"),
    set: (next: typeof mode) => (mode = next),
  };
}

describe("ServerProgressStore", () => {
  beforeEach(() => localStorage.clear());

  it("loads what the server has", async () => {
    const server = fakeServer();
    server.state.lessons["m/a"] = { completedAt: "2026-11-01T00:00:00+00:00" };
    server.state.quizzes["m/a#q1"] = { attempts: 2, correct: true, lastAnswer: "b" };
    const progress = await new ServerProgressStore(server.fetchFn).load();
    expect(progress).toEqual(server.state);
  });

  it("asks the server once however many parts of the page load", async () => {
    const server = fakeServer();
    const store = new ServerProgressStore(server.fetchFn);
    await Promise.all([store.load(), store.load(), store.load()]);
    expect(server.calls).toHaveLength(1);
  });

  it("saves a completed lesson with the header the server requires", async () => {
    const server = fakeServer();
    const store = new ServerProgressStore(server.fetchFn);
    await store.completeLesson("m/a");
    const [write] = server.writes();
    expect(write.url).toBe("/api/progress/lessons");
    expect(write.body).toEqual({ lesson_id: "m/a" });
    expect(write.headers["X-KD-Course"]).toBe("1");
    expect(write.headers["Content-Type"]).toBe("application/json");
    expect((await store.load()).lessons["m/a"]).toBeDefined();
    expect(store.pendingCount()).toBe(0);
  });

  it("does not send a lesson that is already complete", async () => {
    const server = fakeServer();
    server.state.lessons["m/a"] = { completedAt: "2026-11-01T00:00:00+00:00" };
    const store = new ServerProgressStore(server.fetchFn);
    await store.completeLesson("m/a");
    await store.completeLesson("m/a");
    expect(server.writes()).toHaveLength(0);
    expect((await store.load()).lessons["m/a"].completedAt).toBe("2026-11-01T00:00:00+00:00");
  });

  it("saves quiz answers and keeps the same record the browser store would", async () => {
    const server = fakeServer();
    const store = new ServerProgressStore(server.fetchFn);
    const local = new LocalProgressStore();
    for (const [answer, correct] of [["first", false], ["second", true], ["third", false]] as const) {
      await store.recordQuiz("m/a", "q1", answer, correct);
      await local.recordQuiz("m/a", "q1", answer, correct);
    }
    expect(server.writes().map((write) => write.body)).toEqual([
      { lesson_id: "m/a", quiz_id: "q1", answer: "first", correct: false },
      { lesson_id: "m/a", quiz_id: "q1", answer: "second", correct: true },
      { lesson_id: "m/a", quiz_id: "q1", answer: "third", correct: false },
    ]);
    const expected = { attempts: 3, correct: true, lastAnswer: "third" };
    expect((await store.load()).quizzes["m/a#q1"]).toEqual(expected);
    expect((await local.load()).quizzes["m/a#q1"]).toEqual(expected);
    expect(server.state.quizzes["m/a#q1"]).toEqual(expected);
  });

  it("notifies subscribers until they unsubscribe", async () => {
    const store = new ServerProgressStore(fakeServer().fetchFn);
    const seen: Progress[] = [];
    const unsubscribe = store.subscribe((progress) => seen.push(progress));
    await store.completeLesson("m/a");
    unsubscribe();
    await store.completeLesson("m/b");
    expect(seen).toHaveLength(1);
    expect(seen[0].lessons["m/a"]).toBeDefined();
  });

  for (const failure of ["offline", "error"] as const) {
    it(`keeps a save when the server is ${failure}, and sends it later`, async () => {
      const server = fakeServer();
      const store = new ServerProgressStore(server.fetchFn);
      await store.load();
      const pending: number[] = [];
      store.subscribePending((count) => pending.push(count));

      server.set(failure);
      await store.completeLesson("m/a");
      await store.recordQuiz("m/a", "q1", "x", true);
      expect((await store.load()).lessons["m/a"]).toBeDefined(); // the page still shows it
      expect(store.pendingCount()).toBe(2);
      expect(server.state.lessons).toEqual({});

      server.set("ok");
      await store.recordQuiz("m/a", "q2", "y", false);
      expect(store.pendingCount()).toBe(0);
      expect(Object.keys(server.state.lessons)).toEqual(["m/a"]);
      expect(Object.keys(server.state.quizzes)).toEqual(["m/a#q1", "m/a#q2"]); // in order
      expect(pending.at(-1)).toBe(0);
      expect(Math.max(...pending)).toBe(3);
    });
  }

  it("sends waiting saves after a reload, and shows them meanwhile", async () => {
    const server = fakeServer();
    const before = new ServerProgressStore(server.fetchFn);
    await before.load();
    server.set("offline");
    await before.completeLesson("m/a");
    await before.recordQuiz("m/a", "q1", "x", true);

    const stillOffline = new ServerProgressStore(server.fetchFn);
    const shown = await stillOffline.load();
    expect(shown.lessons["m/a"]).toBeDefined();
    expect(shown.quizzes["m/a#q1"]).toEqual({ attempts: 1, correct: true, lastAnswer: "x" });
    expect(stillOffline.pendingCount()).toBe(2);

    server.set("ok");
    const after = new ServerProgressStore(server.fetchFn);
    const loaded = await after.load();
    expect(after.pendingCount()).toBe(0);
    expect(loaded).toEqual(server.state);
    expect(loaded.quizzes["m/a#q1"].attempts).toBe(1); // sent once, not twice
    expect(localStorage.getItem(OUTBOX_KEY)).toBe("[]");
  });

  it("drops a save the server refuses for good, and carries on with the rest", async () => {
    const server = fakeServer();
    const store = new ServerProgressStore(server.fetchFn);
    await store.load();
    server.set("refuse");
    await store.completeLesson("m/a");
    expect(store.pendingCount()).toBe(0);
    server.set("ok");
    await store.completeLesson("m/b");
    expect(server.writes()).toHaveLength(2);
    expect(Object.keys(server.state.lessons)).toEqual(["m/b"]);
  });

  it("ignores stored retry data that is corrupt or the wrong shape", async () => {
    for (const stored of ["{not json", "null", '{"kind":"lesson"}', "[1, null, {}, {\"kind\":\"quiz\",\"lessonId\":\"m/a\"}]"]) {
      localStorage.setItem(OUTBOX_KEY, stored);
      const server = fakeServer();
      const store = new ServerProgressStore(server.fetchFn);
      expect(store.pendingCount()).toBe(0);
      expect(await store.load()).toEqual({ lessons: {}, quizzes: {} });
      expect(server.writes()).toHaveLength(0);
    }
  });

  it("ignores a server answer of the wrong shape", async () => {
    const fetchFn = (async () => ({ ok: true, status: 200, json: async () => ({ lessons: [] }) })) as unknown as typeof fetch;
    expect(await new ServerProgressStore(fetchFn).load()).toEqual({ lessons: {}, quizzes: {} });
  });

  it("works for this page view when browser storage is blocked", async () => {
    const blocked = {
      getItem: () => {
        throw new Error("blocked");
      },
      setItem: () => {
        throw new Error("blocked");
      },
    } as unknown as Storage;
    const server = fakeServer();
    const store = new ServerProgressStore(server.fetchFn, blocked);
    server.set("offline");
    await store.completeLesson("m/a");
    expect(store.pendingCount()).toBe(1);
    server.set("ok");
    await store.completeLesson("m/b");
    expect(Object.keys(server.state.lessons)).toEqual(["m/a", "m/b"]);
  });
});

describe("ChosenProgressStore", () => {
  beforeEach(() => localStorage.clear());

  it("hands calls to the chosen store, including ones made before the choice", async () => {
    let choose!: (store: ProgressStore) => void;
    const store = new ChosenProgressStore(() => new Promise((resolve) => (choose = resolve)));
    const seen: Progress[] = [];
    store.subscribe((progress) => seen.push(progress));
    const early = store.completeLesson("m/a");
    const server = fakeServer();
    choose(new ServerProgressStore(server.fetchFn));
    await early;
    expect(Object.keys(server.state.lessons)).toEqual(["m/a"]);
    expect(seen).toHaveLength(1);
    await store.recordQuiz("m/a", "q1", "x", true);
    expect(seen).toHaveLength(2);
    expect((await store.load()).quizzes["m/a#q1"].correct).toBe(true);
  });

  it("stops notifying after unsubscribe", async () => {
    const store = new ChosenProgressStore(async () => new LocalProgressStore());
    const seen: Progress[] = [];
    const unsubscribe = store.subscribe((progress) => seen.push(progress));
    await store.completeLesson("m/a");
    unsubscribe();
    await store.completeLesson("m/b");
    expect(seen).toHaveLength(1);
  });
});
