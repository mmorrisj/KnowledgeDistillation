import { fireEvent, render, screen, within } from "@testing-library/react";
import type { ClassSummary, Outline, StudentDetail as Detail } from "../lib/instructor";
import { resetSiteConfig } from "../lib/siteConfig";
import InstructorDashboard from "./InstructorDashboard";
import StudentDetail, { DETAIL_MESSAGES } from "./StudentDetail";

const outline: Outline = [
  { title: "Foundations", lessons: [{ id: "m1/a", title: "Why distill" }, { id: "m1/b", title: "The map" }] },
];

const detail: Detail = {
  student: {
    id: 7,
    userId: "u-7",
    name: "Ada",
    email: "ada@example.test",
    firstSeenAt: "2026-11-01T10:00:00+00:00",
    lastSeenAt: "2026-11-20T10:00:00+00:00",
  },
  lessons: { "m1/a": "2026-11-02T10:00:00+00:00" },
  questions: [
    {
      lessonId: "m1/a",
      quizId: "q1",
      correctFirstTry: false,
      correctEventually: true,
      answers: [
        { answer: "A research assistant", correct: false, at: "2026-11-02T10:00:00+00:00" },
        { answer: "A classifier", correct: true, at: "2026-11-02T10:01:00+00:00" },
      ],
    },
    {
      lessonId: "m1/a",
      quizId: "q2",
      correctFirstTry: true,
      correctEventually: true,
      answers: [{ answer: "Yes", correct: true, at: "2026-11-02T10:02:00+00:00" }],
    },
    {
      lessonId: "m1/b",
      quizId: "q1",
      correctFirstTry: false,
      correctEventually: false,
      answers: [{ answer: "<b>odd</b> & text", correct: false, at: "2026-11-02T10:03:00+00:00" }],
    },
  ],
};

const summary: ClassSummary = {
  students: [
    {
      ...detail.student,
      lessons: detail.lessons,
      questionsAnswered: 3,
      questionsCorrect: 2,
    },
  ],
  questions: [],
};

/** Answers each address with a status and body; records what was asked for. */
function serve(routes: Record<string, [number, unknown]>) {
  const calls: string[] = [];
  vi.stubGlobal("fetch", async (url: string) => {
    calls.push(url);
    const [status, body] = routes[url] ?? [500, null];
    return { ok: status >= 200 && status < 300, status, json: async () => body };
  });
  return calls;
}

describe("StudentDetail", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("shows who the student is, each lesson, and every answer in order", async () => {
    const calls = serve({ "/api/instructor/students/7": [200, detail] });
    render(
      <StudentDetail studentId={7} outline={outline} questionText={{ "m1/a#q1": "Which task suits distillation?" }} onBack={() => {}} />,
    );
    expect(await screen.findByRole("heading", { name: "Ada" })).toBeInTheDocument();
    expect(calls).toEqual(["/api/instructor/students/7"]);
    expect(screen.getByText(/ada@example\.test/)).toHaveTextContent("1 of 2 lessons completed");

    const lessons = screen.getByText("Foundations", { selector: "caption" }).closest("table")!;
    expect(within(lessons).getByRole("row", { name: /Why distill/ })).not.toHaveTextContent("Not yet");
    expect(within(lessons).getByRole("row", { name: /The map/ })).toHaveTextContent("Not yet");

    const answers = screen.getByText(/Every answer Ada gave/).closest("table")!;
    const first = within(answers).getByRole("row", { name: /Which task suits distillation/ });
    expect(first).toHaveTextContent("Right after 2 tries");
    const given = within(first).getAllByRole("listitem").map((item) => item.textContent);
    expect(given).toEqual(["A research assistant (wrong)", "A classifier (right)"]);

    const rows = within(answers).getAllByRole("row");
    expect(rows[2]).toHaveTextContent("Right first time");
    expect(rows[3]).toHaveTextContent("Not right yet");
    // Answer text is shown as text, never as markup.
    expect(rows[3]).toHaveTextContent("<b>odd</b> & text (wrong)");
    expect(rows[3].querySelector("b")).toBeNull();
    expect(screen.getByText(/not as a grade/)).toBeInTheDocument();
  });

  it("shows the exercises the student reported, by module", async () => {
    serve({
      "/api/instructor/students/7": [
        200,
        { ...detail, exercises: { m1: { count_parameters: true, weights_gb: false } } },
      ],
    });
    render(<StudentDetail studentId={7} outline={outline} onBack={() => {}} />);
    const table = (await screen.findByText(/What Ada has reported/)).closest("table")!;
    expect(within(table).getAllByRole("row").slice(1).map((row) => row.textContent)).toEqual([
      "Foundationscount_parametersPassed",
      "Foundationsweights_gbNot yet",
    ]);
  });

  it("says so when the student has reported no exercises", async () => {
    serve({ "/api/instructor/students/7": [200, detail] });
    render(<StudentDetail studentId={7} outline={outline} onBack={() => {}} />);
    expect(await screen.findByText(DETAIL_MESSAGES.noExercises)).toBeInTheDocument();
  });

  it("handles a student who has done nothing", async () => {
    serve({ "/api/instructor/students/7": [200, { ...detail, lessons: {}, questions: [] }] });
    render(<StudentDetail studentId={7} outline={outline} onBack={() => {}} />);
    expect(await screen.findByText(DETAIL_MESSAGES.noAnswers)).toBeInTheDocument();
    expect(screen.getByText(/0 of 2 lessons completed/)).toBeInTheDocument();
  });

  it.each([
    [404, DETAIL_MESSAGES.missing],
    [500, DETAIL_MESSAGES.failed],
    [403, DETAIL_MESSAGES.failed],
  ])("explains a %i answer and still offers the way back", async (status, message) => {
    serve({ "/api/instructor/students/7": [status, { detail: "x" }] });
    const onBack = vi.fn();
    render(<StudentDetail studentId={7} outline={outline} onBack={onBack} />);
    expect(await screen.findByText(message)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("link", { name: "Back to the class" }));
    expect(onBack).toHaveBeenCalledTimes(1);
  });

  it("loads the other student when the ID changes", async () => {
    const other = { ...detail, student: { ...detail.student, id: 8, name: "Grace" } };
    const calls = serve({ "/api/instructor/students/7": [200, detail], "/api/instructor/students/8": [200, other] });
    const view = render(<StudentDetail studentId={7} outline={outline} onBack={() => {}} />);
    await screen.findByRole("heading", { name: "Ada" });
    view.rerender(<StudentDetail studentId={8} outline={outline} onBack={() => {}} />);
    expect(await screen.findByRole("heading", { name: "Grace" })).toBeInTheDocument();
    expect(calls).toEqual(["/api/instructor/students/7", "/api/instructor/students/8"]);
  });
});

describe("opening a student from the class", () => {
  beforeEach(() => {
    resetSiteConfig({ trackingEnabled: true });
    vi.spyOn(window, "scrollTo").mockImplementation(() => {});
    window.history.replaceState(null, "", "/instructor/");
  });
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
    resetSiteConfig();
    window.history.replaceState(null, "", "/");
  });

  const routes = {
    "/api/instructor/summary": [200, summary] as [number, unknown],
    "/api/instructor/students/7": [200, detail] as [number, unknown],
  };

  it("opens the student, puts them in the address, and comes back", async () => {
    serve(routes);
    render(<InstructorDashboard outline={outline} />);
    fireEvent.click(await screen.findByRole("link", { name: "Ada" }));
    expect(await screen.findByText(/Every answer Ada gave/)).toBeInTheDocument();
    expect(window.location.search).toBe("?student=7");
    expect(screen.queryByText(/has opened the course/)).toBeNull();

    fireEvent.click(screen.getByRole("link", { name: "Back to the class" }));
    expect(await screen.findByText(/1 student has opened the course/)).toBeInTheDocument();
    expect(window.location.search).toBe("");
    expect(window.location.pathname).toBe("/instructor/");
  });

  it("opens straight to a student when the address names one", async () => {
    window.history.replaceState(null, "", "/instructor/?student=7");
    serve(routes);
    render(<InstructorDashboard outline={outline} />);
    expect(await screen.findByText(/Every answer Ada gave/)).toBeInTheDocument();
  });

  it("follows the browser's back button", async () => {
    serve(routes);
    render(<InstructorDashboard outline={outline} />);
    fireEvent.click(await screen.findByRole("link", { name: "Ada" }));
    await screen.findByText(/Every answer Ada gave/);
    window.history.replaceState(null, "", "/instructor/");
    fireEvent.popState(window);
    expect(await screen.findByText(/1 student has opened the course/)).toBeInTheDocument();
  });

  it("ignores a malformed student in the address", async () => {
    window.history.replaceState(null, "", "/instructor/?student=abc");
    const calls = serve(routes);
    render(<InstructorDashboard outline={outline} />);
    expect(await screen.findByText(/1 student has opened the course/)).toBeInTheDocument();
    expect(calls).toEqual(["/api/instructor/summary"]);
  });

  it("does not ask for a student's answers when the viewer is not an instructor", async () => {
    window.history.replaceState(null, "", "/instructor/?student=7");
    const calls = serve({ "/api/instructor/summary": [403, { detail: "no" }] });
    render(<InstructorDashboard outline={outline} />);
    expect(await screen.findByText("This page is for instructors.")).toBeInTheDocument();
    expect(calls).toEqual(["/api/instructor/summary"]);
  });
});
