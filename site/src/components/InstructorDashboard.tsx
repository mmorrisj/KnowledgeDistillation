import { useEffect, useState } from "react";
import {
  displayName,
  exerciseRows,
  exercisesPassed,
  isClassSummary,
  lessonRows,
  lessonsDone,
  outlineLessonIds,
  percent,
  questionRows,
  selectedStudent,
  type ClassSummary,
  type Outline,
  type QuestionText,
} from "../lib/instructor";
import { pagePath } from "../lib/paths";
import { getSiteConfig } from "../lib/siteConfig";
import StudentDetail from "./StudentDetail";
import "./components.css";

export const MESSAGES = {
  loading: "Loading the class summary.",
  off: "Instructor tracking is off on this site, so there is nothing to show here.",
  signedOut: "The site could not tell who you are. Open it the way your organisation provides, then reload.",
  notInstructor: "This page is for instructors.",
  failed: "Could not load the class summary. Reload the page to try again.",
  empty: "No students have opened the course yet.",
  noAnswers: "No student has answered a question yet.",
} as const;

/** The files an instructor can download. The server builds them. */
export const EXPORTS = [
  { name: "students", label: "Students", about: "One row per student, with totals." },
  { name: "lessons", label: "Lessons completed", about: "One row per lesson a student completed." },
  { name: "answers", label: "Answers", about: "One row per answer a student gave, in order." },
  { name: "exercises", label: "Exercises", about: "One row per exercise a student has reported." },
] as const;

type State =
  | { kind: Exclude<keyof typeof MESSAGES, "empty" | "noAnswers"> }
  | { kind: "ready"; summary: ClassSummary };

async function loadState(): Promise<State> {
  const { trackingEnabled } = await getSiteConfig();
  if (!trackingEnabled) return { kind: "off" };
  try {
    const response = await fetch("/api/instructor/summary", { headers: { Accept: "application/json" } });
    if (response.status === 401) return { kind: "signedOut" };
    if (response.status === 403) return { kind: "notInstructor" };
    const data: unknown = response.ok ? await response.json() : null;
    return isClassSummary(data) ? { kind: "ready", summary: data } : { kind: "failed" };
  } catch {
    return { kind: "failed" };
  }
}

function day(iso: string): string {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? "" : date.toLocaleDateString(undefined, { dateStyle: "medium" });
}

/** A count with its share of the whole, such as "3 of 20 (15%)". */
function Share({ part, whole }: { part: number; whole: number }) {
  return (
    <>
      {part} of {whole} <span className="share">({percent(part, whole)}%)</span>
    </>
  );
}

interface Props {
  outline: Outline;
  /** Wording of each question, so the table can show more than its ID. */
  questionText?: QuestionText;
}

/** Completion per student and per lesson, and results per question. Instructors only. */
export default function InstructorDashboard({ outline, questionText = {} }: Props) {
  const [state, setState] = useState<State>({ kind: "loading" });
  // Which student is open, if any. Kept in the address so it can be linked and "Back" works.
  const [selected, setSelected] = useState<number | null>(null);

  useEffect(() => {
    let active = true;
    loadState().then((next) => active && setState(next));
    const fromAddress = () => setSelected(selectedStudent(window.location.search));
    fromAddress();
    window.addEventListener("popstate", fromAddress);
    return () => {
      active = false;
      window.removeEventListener("popstate", fromAddress);
    };
  }, []);

  function open(studentId: number | null) {
    window.history.pushState(null, "", studentId === null ? pagePath("/instructor/") : `?student=${studentId}`);
    setSelected(studentId);
    window.scrollTo(0, 0);
  }

  if (state.kind !== "ready") {
    return (
      <p className="card" role="status">
        {MESSAGES[state.kind]}
      </p>
    );
  }

  if (selected !== null) {
    return (
      <StudentDetail
        studentId={selected}
        outline={outline}
        questionText={questionText}
        onBack={() => open(null)}
      />
    );
  }

  const { students, questions } = state.summary;
  const lessonIds = outlineLessonIds(outline);
  const groups = lessonRows(outline, students);
  const rows = questionRows(outline, questions, questionText);
  const exerciseModules = state.summary.exerciseModules ?? [];
  const exercises = exerciseRows(outline, exerciseModules, students);
  const exerciseTotal = exercises.length;

  if (students.length === 0) {
    return (
      <p className="card" role="status">
        {MESSAGES.empty}
      </p>
    );
  }

  return (
    <div className="instructor">
      <section aria-labelledby="downloads-title" className="downloads">
        <h2 id="downloads-title">Download</h2>
        <p className="feedback">
          The same information as files you can open in a spreadsheet. They hold students' names
          and emails, so keep them as carefully as you would a class list.
        </p>
        <ul>
          {EXPORTS.map(({ name, label, about }) => (
            <li key={name}>
              {/* No download attribute: the server names the file, with the date. */}
              <a href={`/api/instructor/export/${name}.csv`}>{label} (CSV)</a>
              <span className="sub">{about}</span>
            </li>
          ))}
        </ul>
      </section>

      <section aria-labelledby="students-title">
        <h2 id="students-title">Students</h2>
        <div className="table-wrap">
          <table className="data-table">
            <caption>
              {students.length} {students.length === 1 ? "student has" : "students have"} opened the course.
            </caption>
            <thead>
              <tr>
                <th scope="col">Student</th>
                <th scope="col">Lessons completed</th>
                <th scope="col">Questions right</th>
                <th scope="col">Exercises passed</th>
                <th scope="col">Last active</th>
              </tr>
            </thead>
            <tbody>
              {students.map((student) => (
                <tr key={student.id}>
                  <th scope="row">
                    <a
                      href={`?student=${student.id}`}
                      onClick={(event) => {
                        event.preventDefault();
                        open(student.id);
                      }}
                    >
                      {displayName(student)}
                    </a>
                    {student.email && student.email !== displayName(student) && (
                      <span className="sub">{student.email}</span>
                    )}
                  </th>
                  <td>
                    <Share part={lessonsDone(student, lessonIds)} whole={lessonIds.length} />
                  </td>
                  <td>
                    {student.questionsAnswered === 0 ? (
                      "None answered"
                    ) : (
                      <Share part={student.questionsCorrect} whole={student.questionsAnswered} />
                    )}
                  </td>
                  <td>
                    {exerciseTotal === 0 ? (
                      "None set"
                    ) : exercisesPassed(student) === 0 ? (
                      "None reported"
                    ) : (
                      <Share part={exercisesPassed(student)} whole={exerciseTotal} />
                    )}
                  </td>
                  <td>{day(student.lastSeenAt)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section aria-labelledby="lessons-title">
        <h2 id="lessons-title">Lessons</h2>
        {groups.map((group) => (
          <div className="table-wrap" key={group.title}>
            <table className="data-table">
              <caption>{group.title}</caption>
              <thead>
                <tr>
                  <th scope="col">Lesson</th>
                  <th scope="col">Students who completed it</th>
                </tr>
              </thead>
              <tbody>
                {group.lessons.map((lesson) => (
                  <tr key={lesson.id}>
                    <th scope="row">{lesson.title}</th>
                    <td>
                      <Share part={lesson.completed} whole={students.length} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ))}
      </section>

      {exerciseTotal > 0 && (
        <section aria-labelledby="exercises-title">
          <h2 id="exercises-title">Exercises</h2>
          <p className="feedback">
            Students write these functions in the exercise notebooks and paste a code here to
            report which ones pass. It is each student's own report, not a grade, and a student
            who has not pasted a code may still have done the work.
          </p>
          <div className="table-wrap">
            <table className="data-table">
              <caption>Students who reported passing each exercise.</caption>
              <thead>
                <tr>
                  <th scope="col">Module</th>
                  <th scope="col">Exercise</th>
                  <th scope="col">Students who passed it</th>
                </tr>
              </thead>
              <tbody>
                {exercises.map((row) => (
                  <tr key={`${row.module}#${row.exercise}`}>
                    <th scope="row">{row.moduleTitle}</th>
                    <td>
                      <code>{row.exercise}</code>
                    </td>
                    <td>
                      <Share part={row.passed} whole={students.length} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      <section aria-labelledby="questions-title">
        <h2 id="questions-title">Questions</h2>
        <p className="feedback">
          Each student's browser marks their answers and reports the result. Use these numbers to
          see where the class is stuck, not as grades.
        </p>
        {rows.length === 0 ? (
          <p className="card" role="status">
            {MESSAGES.noAnswers}
          </p>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <caption>Results per question, among the students who answered it.</caption>
              <thead>
                <tr>
                  <th scope="col">Lesson</th>
                  <th scope="col">Question</th>
                  <th scope="col">Students who answered</th>
                  <th scope="col">Right first time</th>
                  <th scope="col">Right in the end</th>
                  <th scope="col">Average tries</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => (
                  <tr key={`${row.lessonId}#${row.quizId}`}>
                    <th scope="row">{row.lessonTitle}</th>
                    <td className="question-cell">
                      {row.text ?? <code>{row.quizId}</code>}
                      {row.text && (
                        <span className="sub">
                          ID <code>{row.quizId}</code>
                        </span>
                      )}
                    </td>
                    <td>{row.students}</td>
                    <td>
                      <Share part={row.correctFirstTry} whole={row.students} />
                    </td>
                    <td>
                      <Share part={row.correctEventually} whole={row.students} />
                    </td>
                    <td>{row.averageTries.toFixed(1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
