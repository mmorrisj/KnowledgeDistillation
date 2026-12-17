import {
  displayName,
  isClassSummary,
  lessonRows,
  lessonsDone,
  OTHER,
  percent,
  questionRows,
  exerciseRows,
  exercisesPassed,
  moduleTitle,
  selectedStudent,
  studentLessonRows,
  studentQuestionRows,
  isStudentDetail,
  type Outline,
  type QuestionSummary,
  type StudentSummary,
} from "./instructor";

const outline: Outline = [
  { title: "Foundations", lessons: [{ id: "m1/a", title: "Why" }, { id: "m1/b", title: "How" }] },
  { title: "Baselines", lessons: [{ id: "m2/a", title: "Measure" }] },
];

const student = (userId: string, lessons: string[], extra: Partial<StudentSummary> = {}): StudentSummary => ({
  id: 1,
  userId,
  name: null,
  email: null,
  firstSeenAt: "2026-11-01T00:00:00+00:00",
  lastSeenAt: "2026-11-02T00:00:00+00:00",
  lessons: Object.fromEntries(lessons.map((id) => [id, "2026-11-01T00:00:00+00:00"])),
  questionsAnswered: 0,
  questionsCorrect: 0,
  ...extra,
});

const question = (lessonId: string, quizId: string, extra: Partial<QuestionSummary> = {}): QuestionSummary => ({
  lessonId,
  quizId,
  students: 2,
  correctFirstTry: 1,
  correctEventually: 2,
  attempts: 5,
  ...extra,
});

describe("percent", () => {
  it("rounds to a whole number and survives an empty class", () => {
    expect(percent(1, 3)).toBe(33);
    expect(percent(2, 3)).toBe(67);
    expect(percent(3, 3)).toBe(100);
    expect(percent(0, 0)).toBe(0);
    expect(percent(5, 0)).toBe(0);
  });
});

describe("displayName", () => {
  it("prefers the name, then the email, then the ID", () => {
    expect(displayName({ name: "Ada", email: "a@x.test", userId: "u-1" })).toBe("Ada");
    expect(displayName({ name: null, email: "a@x.test", userId: "u-1" })).toBe("a@x.test");
    expect(displayName({ name: "  ", email: null, userId: "u-1" })).toBe("u-1");
  });
});

describe("lessonRows", () => {
  it("counts completions per lesson in course order, including lessons nobody finished", () => {
    const groups = lessonRows(outline, [student("u-1", ["m1/a", "m2/a"]), student("u-2", ["m1/a"])]);
    expect(groups).toEqual([
      {
        title: "Foundations",
        lessons: [
          { id: "m1/a", title: "Why", completed: 2 },
          { id: "m1/b", title: "How", completed: 0 },
        ],
      },
      { title: "Baselines", lessons: [{ id: "m2/a", title: "Measure", completed: 1 }] },
    ]);
  });

  it("keeps progress on lessons the outline does not list", () => {
    const groups = lessonRows(outline, [student("u-1", ["old/z", "m1/a", "old/b"])]);
    expect(groups.at(-1)).toEqual({
      title: OTHER,
      lessons: [
        { id: "old/b", title: "old/b", completed: 1 },
        { id: "old/z", title: "old/z", completed: 1 },
      ],
    });
  });

  it("handles an empty class", () => {
    expect(lessonRows(outline, []).flatMap((g) => g.lessons).every((l) => l.completed === 0)).toBe(true);
    expect(lessonRows([], [])).toEqual([]);
  });
});

describe("lessonsDone", () => {
  it("counts only lessons in the outline, so it never exceeds the total", () => {
    expect(lessonsDone(student("u-1", ["m1/a", "old/z"]), ["m1/a", "m1/b", "m2/a"])).toBe(1);
  });
});

describe("questionRows", () => {
  it("orders by course order, then question ID, with unlisted lessons last", () => {
    const rows = questionRows(outline, [
      question("old/z", "q1"),
      question("m2/a", "q1"),
      question("m1/a", "q10"),
      question("m1/a", "q2"),
    ]);
    expect(rows.map((row) => `${row.lessonId}#${row.quizId}`)).toEqual([
      "m1/a#q2",
      "m1/a#q10",
      "m2/a#q1",
      "old/z#q1",
    ]);
    expect(rows[0].lessonTitle).toBe("Why");
    expect(rows[3].lessonTitle).toBe("old/z");
  });

  it("attaches the wording when it is known", () => {
    const rows = questionRows(outline, [question("m1/a", "q1"), question("m1/a", "q2")], {
      "m1/a#q1": "Why distill?",
      "m2/a#q2": "Same ID, another lesson",
    });
    expect(rows.map((row) => row.text)).toEqual(["Why distill?", null]);
  });

  it("gives average tries to one decimal place, and zero for no students", () => {
    expect(questionRows(outline, [question("m1/a", "q1")])[0].averageTries).toBe(2.5);
    expect(questionRows(outline, [question("m1/a", "q1", { students: 3, attempts: 4 })])[0].averageTries).toBe(1.3);
    expect(questionRows(outline, [question("m1/a", "q1", { students: 0, attempts: 0 })])[0].averageTries).toBe(0);
  });
});

describe("isClassSummary", () => {
  it("accepts the server's shape and nothing else", () => {
    expect(isClassSummary({ students: [], questions: [] })).toBe(true);
    for (const bad of [null, [], {}, { students: [] }, { students: {}, questions: [] }, "x"]) {
      expect(isClassSummary(bad)).toBe(false);
    }
  });
});

describe("studentLessonRows", () => {
  it("lists every lesson in course order with the completion time or null", () => {
    const groups = studentLessonRows(outline, { "m1/b": "2026-11-02T00:00:00+00:00", "old/x": "2026-10-01T00:00:00+00:00" });
    expect(groups).toEqual([
      {
        title: "Foundations",
        lessons: [
          { id: "m1/a", title: "Why", completedAt: null },
          { id: "m1/b", title: "How", completedAt: "2026-11-02T00:00:00+00:00" },
        ],
      },
      { title: "Baselines", lessons: [{ id: "m2/a", title: "Measure", completedAt: null }] },
      { title: OTHER, lessons: [{ id: "old/x", title: "old/x", completedAt: "2026-10-01T00:00:00+00:00" }] },
    ]);
  });
});

describe("studentQuestionRows", () => {
  it("orders by course order and attaches titles and wording", () => {
    const base = { correctFirstTry: false, correctEventually: true, answers: [] };
    const rows = studentQuestionRows(
      outline,
      [
        { ...base, lessonId: "m2/a", quizId: "q1" },
        { ...base, lessonId: "gone/x", quizId: "q1" },
        { ...base, lessonId: "m1/a", quizId: "q1" },
      ],
      { "m1/a#q1": "Why distill?" },
    );
    expect(rows.map((row) => [row.lessonTitle, row.text])).toEqual([
      ["Why", "Why distill?"],
      ["Measure", null],
      ["gone/x", null],
    ]);
  });
});

describe("selectedStudent", () => {
  it("reads a whole-number ID from the address and nothing else", () => {
    expect(selectedStudent("?student=12")).toBe(12);
    expect(selectedStudent("?x=1&student=7")).toBe(7);
    for (const bad of ["", "?student=", "?student=abc", "?student=-1", "?student=0", "?student=1.5", "?student=1e3", "?other=3"]) {
      expect(selectedStudent(bad)).toBeNull();
    }
  });
});

describe("isStudentDetail", () => {
  it("accepts the server's shape and nothing else", () => {
    expect(isStudentDetail({ student: {}, lessons: {}, questions: [] })).toBe(true);
    for (const bad of [null, {}, { student: {}, lessons: {} }, { student: [], lessons: {}, questions: [] }]) {
      expect(isStudentDetail(bad)).toBe(false);
    }
  });
});

describe("exercises", () => {
  const modules = [
    { module: "m1", exercises: ["a", "b"] },
    { module: "zz", exercises: ["c"] },
  ];

  it("finds a module's title from its lessons' folder, or keeps the folder name", () => {
    expect(moduleTitle(outline, "m1")).toBe("Foundations");
    expect(moduleTitle(outline, "m2")).toBe("Baselines");
    expect(moduleTitle(outline, "zz")).toBe("zz");
  });

  it("counts what a student passed, including for a student from an older server", () => {
    expect(exercisesPassed(student("u-1", [], { exercises: { m1: ["a", "b"], zz: ["c"] } }))).toBe(3);
    expect(exercisesPassed(student("u-1", [], { exercises: {} }))).toBe(0);
    expect(exercisesPassed(student("u-1", []))).toBe(0);
  });

  it("counts students per exercise in course order, zero included", () => {
    const rows = exerciseRows(outline, modules, [
      student("u-1", [], { exercises: { m1: ["b"] } }),
      student("u-2", [], { exercises: { m1: ["b"], zz: ["c"] } }),
      student("u-3", []),
    ]);
    expect(rows.map((row) => [row.moduleTitle, row.exercise, row.passed])).toEqual([
      ["Foundations", "a", 0],
      ["Foundations", "b", 2],
      ["zz", "c", 1],
    ]);
    expect(exerciseRows(outline, [], [])).toEqual([]);
  });
});
