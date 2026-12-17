import { useEffect, useState } from "react";
import {
  displayName,
  isStudentDetail,
  moduleTitle,
  outlineLessonIds,
  studentLessonRows,
  studentQuestionRows,
  type Outline,
  type QuestionText,
  type StudentDetail as Detail,
} from "../lib/instructor";
import { pagePath } from "../lib/paths";

export const DETAIL_MESSAGES = {
  loading: "Loading this student.",
  missing: "There is no student with this address. They may have been removed.",
  failed: "Could not load this student. Reload the page to try again.",
  noAnswers: "This student has not answered a question yet.",
  noExercises: "This student has not reported any exercises yet.",
} as const;

type State = { kind: "loading" | "missing" | "failed" } | { kind: "ready"; detail: Detail };

async function loadStudent(id: number): Promise<State> {
  try {
    const response = await fetch(`/api/instructor/students/${id}`, {
      headers: { Accept: "application/json" },
    });
    if (response.status === 404) return { kind: "missing" };
    const data: unknown = response.ok ? await response.json() : null;
    return isStudentDetail(data) ? { kind: "ready", detail: data } : { kind: "failed" };
  } catch {
    return { kind: "failed" };
  }
}

function day(iso: string): string {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? "" : date.toLocaleDateString(undefined, { dateStyle: "medium" });
}

interface Props {
  studentId: number;
  outline: Outline;
  questionText?: QuestionText;
  /** Called when the instructor asks to go back to the whole class. */
  onBack: () => void;
}

/** One student: which lessons they completed, and every answer they gave. */
export default function StudentDetail({ studentId, outline, questionText = {}, onBack }: Props) {
  const [state, setState] = useState<State>({ kind: "loading" });

  useEffect(() => {
    let active = true;
    setState({ kind: "loading" });
    loadStudent(studentId).then((next) => active && setState(next));
    return () => {
      active = false;
    };
  }, [studentId]);

  const back = (
    <p>
      <a
        href={pagePath("/instructor/")}
        onClick={(event) => {
          event.preventDefault();
          onBack();
        }}
      >
        Back to the class
      </a>
    </p>
  );

  if (state.kind !== "ready") {
    return (
      <div className="instructor">
        {back}
        <p className="card" role="status">
          {DETAIL_MESSAGES[state.kind]}
        </p>
      </div>
    );
  }

  const { student, lessons, questions } = state.detail;
  const groups = studentLessonRows(outline, lessons);
  const rows = studentQuestionRows(outline, questions, questionText);
  const lessonIds = outlineLessonIds(outline);
  const done = lessonIds.filter((id) => id in lessons).length;
  const name = displayName(student);
  const reported = Object.entries(state.detail.exercises ?? {});

  return (
    <div className="instructor">
      {back}
      <section aria-labelledby="student-title">
        <h2 id="student-title">{name}</h2>
        <p className="feedback">
          {student.email && student.email !== name && <>{student.email} · </>}
          First opened the course {day(student.firstSeenAt)} · Last active {day(student.lastSeenAt)} ·{" "}
          {done} of {lessonIds.length} lessons completed
        </p>
      </section>

      <section aria-labelledby="student-lessons-title">
        <h2 id="student-lessons-title">Lessons</h2>
        {groups.map((group) => (
          <div className="table-wrap" key={group.title}>
            <table className="data-table">
              <caption>{group.title}</caption>
              <thead>
                <tr>
                  <th scope="col">Lesson</th>
                  <th scope="col">Completed</th>
                </tr>
              </thead>
              <tbody>
                {group.lessons.map((lesson) => (
                  <tr key={lesson.id}>
                    <th scope="row">{lesson.title}</th>
                    <td>{lesson.completedAt ? day(lesson.completedAt) : <span className="share">Not yet</span>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ))}
      </section>

      <section aria-labelledby="student-exercises-title">
        <h2 id="student-exercises-title">Exercises</h2>
        {reported.length === 0 ? (
          <p className="card" role="status">
            {DETAIL_MESSAGES.noExercises}
          </p>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <caption>What {name} has reported from the exercise notebooks.</caption>
              <thead>
                <tr>
                  <th scope="col">Module</th>
                  <th scope="col">Exercise</th>
                  <th scope="col">Result</th>
                </tr>
              </thead>
              <tbody>
                {reported.flatMap(([module, results]) =>
                  Object.entries(results).map(([exercise, passed]) => (
                    <tr key={`${module}#${exercise}`}>
                      <th scope="row">{moduleTitle(outline, module)}</th>
                      <td>
                        <code>{exercise}</code>
                      </td>
                      <td>{passed ? "Passed" : <span className="share">Not yet</span>}</td>
                    </tr>
                  )),
                )}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <section aria-labelledby="student-questions-title">
        <h2 id="student-questions-title">Answers</h2>
        <p className="feedback">
          The student's browser marks each answer and reports the result. Use this to see where
          they are stuck, not as a grade.
        </p>
        {rows.length === 0 ? (
          <p className="card" role="status">
            {DETAIL_MESSAGES.noAnswers}
          </p>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <caption>Every answer {name} gave, in the order they gave them.</caption>
              <thead>
                <tr>
                  <th scope="col">Lesson</th>
                  <th scope="col">Question</th>
                  <th scope="col">Result</th>
                  <th scope="col">Answers given</th>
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
                    <td>
                      {row.correctFirstTry
                        ? "Right first time"
                        : row.correctEventually
                          ? `Right after ${row.answers.findIndex((answer) => answer.correct) + 1} tries`
                          : "Not right yet"}
                    </td>
                    <td className="answers-cell">
                      <ol className="answers">
                        {row.answers.map((answer, index) => (
                          <li key={index}>
                            {answer.answer}{" "}
                            <span className={answer.correct ? "mark-right" : "mark-wrong"}>
                              ({answer.correct ? "right" : "wrong"})
                            </span>
                          </li>
                        ))}
                      </ol>
                    </td>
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
