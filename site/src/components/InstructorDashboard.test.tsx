import { render, screen, within } from "@testing-library/react";
import type { ClassSummary, Outline } from "../lib/instructor";
import { resetSiteConfig } from "../lib/siteConfig";
import InstructorDashboard, { MESSAGES } from "./InstructorDashboard";

const outline: Outline = [
  { title: "Foundations", lessons: [{ id: "m1/a", title: "Why distill" }, { id: "m1/b", title: "The map" }] },
];

const summary: ClassSummary = {
  students: [
    {
      id: 1,
      userId: "u-1",
      name: "Ada",
      email: "ada@example.test",
      firstSeenAt: "2026-11-01T10:00:00+00:00",
      lastSeenAt: "2026-11-20T10:00:00+00:00",
      lessons: { "m1/a": "2026-11-02T10:00:00+00:00", "old/x": "2026-11-02T10:00:00+00:00" },
      questionsAnswered: 4,
      questionsCorrect: 3,
    },
    {
      id: 2,
      userId: "u-2",
      name: null,
      email: null,
      firstSeenAt: "2026-11-01T10:00:00+00:00",
      lastSeenAt: "2026-11-05T10:00:00+00:00",
      lessons: {},
      questionsAnswered: 0,
      questionsCorrect: 0,
    },
  ],
  questions: [
    { lessonId: "m1/a", quizId: "q1", students: 1, correctFirstTry: 0, correctEventually: 1, attempts: 3 },
  ],
};

function serve(status: number, body: unknown = null) {
  const calls: string[] = [];
  vi.stubGlobal("fetch", async (url: string) => {
    calls.push(url);
    return { ok: status >= 200 && status < 300, status, json: async () => body };
  });
  return calls;
}

describe("InstructorDashboard", () => {
  beforeEach(() => resetSiteConfig({ trackingEnabled: true }));
  afterEach(() => {
    vi.unstubAllGlobals();
    resetSiteConfig();
  });

  it("says tracking is off, and asks the server for nothing", async () => {
    resetSiteConfig({ trackingEnabled: false });
    const calls = serve(200, summary);
    render(<InstructorDashboard outline={outline} />);
    expect(await screen.findByText(MESSAGES.off)).toBeInTheDocument();
    expect(calls).toEqual([]);
  });

  it.each([
    [401, MESSAGES.signedOut],
    [403, MESSAGES.notInstructor],
    [500, MESSAGES.failed],
  ])("explains a %i answer without showing a table", async (status, message) => {
    serve(status, { detail: "x" });
    render(<InstructorDashboard outline={outline} />);
    expect(await screen.findByText(message)).toBeInTheDocument();
    expect(screen.queryByRole("table")).toBeNull();
  });

  it("explains a failed request and an answer of the wrong shape", async () => {
    vi.stubGlobal("fetch", async () => {
      throw new TypeError("Failed to fetch");
    });
    const first = render(<InstructorDashboard outline={outline} />);
    expect(await screen.findByText(MESSAGES.failed)).toBeInTheDocument();
    first.unmount();
    serve(200, { students: "none" });
    render(<InstructorDashboard outline={outline} />);
    expect(await screen.findByText(MESSAGES.failed)).toBeInTheDocument();
  });

  it("says so when the class is empty", async () => {
    serve(200, { students: [], questions: [] });
    render(<InstructorDashboard outline={outline} />);
    expect(await screen.findByText(MESSAGES.empty)).toBeInTheDocument();
  });

  it("shows each student, with a fallback name and counts that cannot exceed the course", async () => {
    serve(200, summary);
    render(<InstructorDashboard outline={outline} />);
    const table = (await screen.findByText(/2 students have opened/)).closest("table")!;
    const ada = within(table).getByRole("row", { name: /Ada/ });
    expect(ada).toHaveTextContent("ada@example.test");
    expect(ada).toHaveTextContent("1 of 2 (50%)"); // old/x is not in the outline
    expect(ada).toHaveTextContent("3 of 4 (75%)");
    const unnamed = within(table).getByRole("row", { name: /u-2/ });
    expect(unnamed).toHaveTextContent("0 of 2 (0%)");
    expect(unnamed).toHaveTextContent("None answered");
  });

  it("shows completion per lesson, including lessons the outline does not list", async () => {
    serve(200, summary);
    render(<InstructorDashboard outline={outline} />);
    const foundations = (await screen.findByText("Foundations", { selector: "caption" })).closest("table")!;
    expect(within(foundations).getByRole("row", { name: /Why distill/ })).toHaveTextContent("1 of 2 (50%)");
    expect(within(foundations).getByRole("row", { name: /The map/ })).toHaveTextContent("0 of 2 (0%)");
    expect(screen.getByRole("row", { name: /old\/x/ })).toHaveTextContent("1 of 2 (50%)");
  });

  it("shows results per question and warns they are not grades", async () => {
    serve(200, summary);
    render(<InstructorDashboard outline={outline} />);
    const table = (await screen.findByText(/Results per question/)).closest("table")!;
    const row = within(table).getByRole("row", { name: /Why distill/ });
    expect(row).toHaveTextContent("q1");
    expect(row).toHaveTextContent("0 of 1 (0%)");
    expect(row).toHaveTextContent("1 of 1 (100%)");
    expect(row).toHaveTextContent("3.0");
    expect(screen.getByText(/not as grades/)).toBeInTheDocument();
  });

  it("says so when nobody has answered a question", async () => {
    serve(200, { ...summary, questions: [] });
    render(<InstructorDashboard outline={outline} />);
    expect(await screen.findByText(MESSAGES.noAnswers)).toBeInTheDocument();
  });

  it("shows a question's wording when the site knows it, and its ID otherwise", async () => {
    serve(200, {
      ...summary,
      questions: [
        ...summary.questions,
        { lessonId: "m1/a", quizId: "q2", students: 1, correctFirstTry: 1, correctEventually: 1, attempts: 1 },
      ],
    });
    render(<InstructorDashboard outline={outline} questionText={{ "m1/a#q1": "Which task suits distillation?" }} />);
    const table = (await screen.findByText(/Results per question/)).closest("table")!;
    const known = within(table).getByRole("row", { name: /Which task suits distillation\?/ });
    expect(known).toHaveTextContent("ID q1");
    const rows = within(table).getAllByRole("row");
    expect(rows.at(-1)).toHaveTextContent("q2");
    expect(rows.at(-1)).not.toHaveTextContent("ID q2");
  });

  it("offers the four downloads to an instructor, and none before the class has loaded", async () => {
    serve(200, summary);
    render(<InstructorDashboard outline={outline} />);
    expect(screen.queryByRole("link", { name: /CSV/ })).toBeNull();
    await screen.findByText(/2 students have opened/);
    const links = screen.getAllByRole("link", { name: /CSV/ });
    expect(links.map((link) => link.getAttribute("href"))).toEqual([
      "/api/instructor/export/students.csv",
      "/api/instructor/export/lessons.csv",
      "/api/instructor/export/answers.csv",
      "/api/instructor/export/exercises.csv",
    ]);
  });

  it("offers no downloads to someone who is not an instructor", async () => {
    serve(403, { detail: "no" });
    render(<InstructorDashboard outline={outline} />);
    await screen.findByText(MESSAGES.notInstructor);
    expect(screen.queryByRole("link", { name: /CSV/ })).toBeNull();
  });

  const exerciseModules = [
    { module: "m1", exercises: ["count_parameters", "weights_gb"] },
    { module: "m9", exercises: ["normalize_rows"] },
  ];

  it("shows exercises passed per student and per exercise", async () => {
    const withExercises = {
      ...summary,
      exerciseModules,
      students: [
        { ...summary.students[0], exercises: { m1: ["weights_gb"], m9: ["normalize_rows"] } },
        { ...summary.students[1], exercises: {} },
      ],
    };
    serve(200, withExercises);
    render(<InstructorDashboard outline={outline} />);
    const students = (await screen.findByText(/2 students have opened/)).closest("table")!;
    expect(within(students).getByRole("row", { name: /Ada/ })).toHaveTextContent("2 of 3 (67%)");
    expect(within(students).getByRole("row", { name: /u-2/ })).toHaveTextContent("None reported");

    const table = screen.getByText(/reported passing each exercise/).closest("table")!;
    const rows = within(table).getAllByRole("row").slice(1);
    expect(rows.map((row) => row.textContent)).toEqual([
      "Foundationscount_parameters0 of 2 (0%)",
      "Foundationsweights_gb1 of 2 (50%)",
      "m9normalize_rows1 of 2 (50%)", // a module the outline does not list keeps its folder name
    ]);
    expect(screen.getByText(/may still have done the work/)).toBeInTheDocument();
  });

  it("leaves the exercises section out when the server sends none", async () => {
    serve(200, summary);
    render(<InstructorDashboard outline={outline} />);
    const students = (await screen.findByText(/2 students have opened/)).closest("table")!;
    expect(within(students).getByRole("row", { name: /Ada/ })).toHaveTextContent("None set");
    expect(screen.queryByText(/reported passing each exercise/)).toBeNull();
  });
});
