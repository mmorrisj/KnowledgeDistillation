/** What `/api/instructor/summary` returns. */
export type StudentSummary = {
  id: number;
  userId: string;
  name: string | null;
  email: string | null;
  firstSeenAt: string;
  lastSeenAt: string;
  lessons: Record<string, string>;
  questionsAnswered: number;
  questionsCorrect: number;
  /** Exercises reported as passed, by module. Missing on an older server. */
  exercises?: Record<string, string[]>;
};
export type QuestionSummary = {
  lessonId: string;
  quizId: string;
  students: number;
  correctFirstTry: number;
  correctEventually: number;
  attempts: number;
};
/** One module's exercises, in the order its notebook has them. */
export type ExerciseModule = { module: string; exercises: string[] };
export type ClassSummary = {
  students: StudentSummary[];
  questions: QuestionSummary[];
  exerciseModules?: ExerciseModule[];
};

/** The course as the site was built: modules in order, each with its lessons in order. */
export type Outline = { title: string; lessons: { id: string; title: string }[] }[];

/** Heading for progress on lessons the current outline does not list, such as renamed ones. */
export const OTHER = "Not in the current course outline";

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function isClassSummary(value: unknown): value is ClassSummary {
  return isRecord(value) && Array.isArray(value.students) && Array.isArray(value.questions);
}

/** A whole-number percentage. Zero when there is nothing to take a share of. */
export function percent(part: number, whole: number): number {
  return whole > 0 ? Math.round((part / whole) * 100) : 0;
}

/** What to call a student: their name, else their email, else the ID from their token. */
export function displayName(student: Pick<StudentSummary, "name" | "email" | "userId">): string {
  return student.name?.trim() || student.email?.trim() || student.userId;
}

export function outlineLessonIds(outline: Outline): string[] {
  return outline.flatMap((module) => module.lessons.map((lesson) => lesson.id));
}

/** How many of the outline's lessons this student has completed. */
export function lessonsDone(student: StudentSummary, lessonIds: string[]): number {
  return lessonIds.filter((id) => id in student.lessons).length;
}

export type LessonRow = { id: string; title: string; completed: number };
export type LessonGroup = { title: string; lessons: LessonRow[] };

/** Per lesson, how many students completed it, grouped by module in course order. */
export function lessonRows(outline: Outline, students: StudentSummary[]): LessonGroup[] {
  const completed = new Map<string, number>();
  for (const student of students) {
    for (const id of Object.keys(student.lessons)) completed.set(id, (completed.get(id) ?? 0) + 1);
  }
  const groups: LessonGroup[] = outline.map((module) => ({
    title: module.title,
    lessons: module.lessons.map(({ id, title }) => ({ id, title, completed: completed.get(id) ?? 0 })),
  }));
  const known = new Set(outlineLessonIds(outline));
  const other = [...completed.keys()].filter((id) => !known.has(id)).sort();
  if (other.length > 0) {
    groups.push({
      title: OTHER,
      lessons: other.map((id) => ({ id, title: id, completed: completed.get(id) ?? 0 })),
    });
  }
  return groups;
}

export type QuestionRow = QuestionSummary & {
  lessonTitle: string;
  /** The question's wording, when the built site knows it. */
  text: string | null;
  averageTries: number;
};

/** Question wording by "<lessonId>#<quizId>", collected from the lesson files when the site is built. */
export type QuestionText = Record<string, string>;

/** Questions in course order, each with its lesson's title. Unlisted lessons come last. */
export function questionRows(
  outline: Outline,
  questions: QuestionSummary[],
  texts: QuestionText = {},
): QuestionRow[] {
  const lessons = outline.flatMap((module) => module.lessons);
  const position = new Map(lessons.map((lesson, index) => [lesson.id, index]));
  const title = new Map(lessons.map((lesson) => [lesson.id, lesson.title]));
  const place = (id: string) => position.get(id) ?? Number.MAX_SAFE_INTEGER;
  return questions
    .map((question) => ({
      ...question,
      lessonTitle: title.get(question.lessonId) ?? question.lessonId,
      text: texts[`${question.lessonId}#${question.quizId}`] ?? null,
      averageTries:
        question.students > 0 ? Math.round((question.attempts / question.students) * 10) / 10 : 0,
    }))
    .sort(
      (a, b) =>
        place(a.lessonId) - place(b.lessonId) ||
        a.lessonId.localeCompare(b.lessonId) ||
        a.quizId.localeCompare(b.quizId, undefined, { numeric: true }),
    );
}

/** What `/api/instructor/students/<id>` returns. */
export type GivenAnswer = { answer: string; correct: boolean; at: string };
export type StudentQuestion = {
  lessonId: string;
  quizId: string;
  correctFirstTry: boolean;
  correctEventually: boolean;
  answers: GivenAnswer[];
};
export type StudentDetail = {
  student: Pick<StudentSummary, "id" | "userId" | "name" | "email" | "firstSeenAt" | "lastSeenAt">;
  lessons: Record<string, string>;
  questions: StudentQuestion[];
  /** For each module the student reported, each exercise and whether it passed. */
  exercises?: Record<string, Record<string, boolean>>;
  exerciseModules?: ExerciseModule[];
};

export function isStudentDetail(value: unknown): value is StudentDetail {
  return (
    isRecord(value) && isRecord(value.student) && isRecord(value.lessons) && Array.isArray(value.questions)
  );
}

export type StudentLessonRow = { id: string; title: string; completedAt: string | null };
export type StudentLessonGroup = { title: string; lessons: StudentLessonRow[] };

/** Every lesson in course order with when this student completed it, or null if they have not. */
export function studentLessonRows(outline: Outline, lessons: Record<string, string>): StudentLessonGroup[] {
  const groups: StudentLessonGroup[] = outline.map((module) => ({
    title: module.title,
    lessons: module.lessons.map(({ id, title }) => ({ id, title, completedAt: lessons[id] ?? null })),
  }));
  const known = new Set(outlineLessonIds(outline));
  const other = Object.keys(lessons)
    .filter((id) => !known.has(id))
    .sort();
  if (other.length > 0) {
    groups.push({
      title: OTHER,
      lessons: other.map((id) => ({ id, title: id, completedAt: lessons[id] })),
    });
  }
  return groups;
}

export type StudentQuestionRow = StudentQuestion & { lessonTitle: string; text: string | null };

/** This student's questions in course order, with lesson titles and wording. */
export function studentQuestionRows(
  outline: Outline,
  questions: StudentQuestion[],
  texts: QuestionText = {},
): StudentQuestionRow[] {
  const lessons = outline.flatMap((module) => module.lessons);
  const position = new Map(lessons.map((lesson, index) => [lesson.id, index]));
  const title = new Map(lessons.map((lesson) => [lesson.id, lesson.title]));
  const place = (id: string) => position.get(id) ?? Number.MAX_SAFE_INTEGER;
  return questions
    .map((question) => ({
      ...question,
      lessonTitle: title.get(question.lessonId) ?? question.lessonId,
      text: texts[`${question.lessonId}#${question.quizId}`] ?? null,
    }))
    .sort(
      (a, b) =>
        place(a.lessonId) - place(b.lessonId) ||
        a.lessonId.localeCompare(b.lessonId) ||
        a.quizId.localeCompare(b.quizId, undefined, { numeric: true }),
    );
}

/** The student ID in a page address such as `?student=12`, or null. */
export function selectedStudent(search: string): number | null {
  const raw = new URLSearchParams(search).get("student");
  return raw !== null && /^[1-9]\d{0,15}$/.test(raw) ? Number(raw) : null;
}

/** A module's title from the course outline, given its folder name such as "03-white-box". */
export function moduleTitle(outline: Outline, module: string): string {
  const found = outline.find((entry) => entry.lessons.some((lesson) => lesson.id.split("/")[0] === module));
  return found?.title ?? module;
}

/** How many exercises a student has reported as passed, across all modules. */
export function exercisesPassed(student: StudentSummary): number {
  return Object.values(student.exercises ?? {}).reduce((total, names) => total + names.length, 0);
}

export type ExerciseRow = { module: string; moduleTitle: string; exercise: string; passed: number };

/** Per exercise, how many students reported passing it, in course order. */
export function exerciseRows(
  outline: Outline,
  modules: ExerciseModule[],
  students: StudentSummary[],
): ExerciseRow[] {
  return modules.flatMap(({ module, exercises }) =>
    exercises.map((exercise) => ({
      module,
      moduleTitle: moduleTitle(outline, module),
      exercise,
      passed: students.filter((student) => student.exercises?.[module]?.includes(exercise)).length,
    })),
  );
}
