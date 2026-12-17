import { useEffect, useState, type FormEvent } from "react";
import { getSiteConfig } from "../lib/siteConfig";
import "./components.css";

export const CODE_MESSAGES = {
  failed: "Could not record the code. Check your connection and try again.",
  signedOut: "The site could not tell who you are, so the code was not recorded.",
} as const;

type Results = Record<string, boolean>;

interface Props {
  /** The module's folder name on the site, such as "03-white-box". */
  module: string;
}

/**
 * Where a student pastes the completion code an exercise notebook printed.
 * Shown only when the site records progress; renders nothing otherwise.
 */
export default function ExerciseCode({ module }: Props) {
  const [tracking, setTracking] = useState(false);
  const [recorded, setRecorded] = useState<Results | null>(null);
  const [code, setCode] = useState("");
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    let active = true;
    getSiteConfig().then(async ({ trackingEnabled }) => {
      if (!active || !trackingEnabled) return;
      setTracking(true);
      try {
        const response = await fetch("/api/progress/exercises", { headers: { Accept: "application/json" } });
        const stored: unknown = response.ok ? await response.json() : null;
        const mine = (stored as Record<string, Results> | null)?.[module];
        if (active && mine) setRecorded(mine);
      } catch {
        // The box still works; it just starts without the earlier result.
      }
    });
    return () => {
      active = false;
    };
  }, [module]);

  if (!tracking) return null;

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!code.trim() || busy) return;
    setBusy(true);
    setMessage("");
    try {
      const response = await fetch("/api/progress/exercises", {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-KD-Course": "1" },
        body: JSON.stringify({ code: code.trim() }),
      });
      const body = (await response.json().catch(() => null)) as
        | { module?: string; exercises?: Results; detail?: unknown }
        | null;
      if (response.ok && body?.exercises && body.module) {
        if (body.module === module) {
          setRecorded(body.exercises);
          setMessage("Recorded.");
        } else {
          setMessage(`Recorded, but that code is for another module (${body.module}), so it is not shown here.`);
        }
        setCode("");
      } else if (response.status === 401) {
        setMessage(CODE_MESSAGES.signedOut);
      } else if (response.status === 422) {
        setMessage(
          typeof body?.detail === "string"
            ? body.detail
            : "That is not a valid code. Copy it again from the last cell of the exercise notebook.",
        );
      } else {
        setMessage(CODE_MESSAGES.failed);
      }
    } catch {
      setMessage(CODE_MESSAGES.failed);
    } finally {
      setBusy(false);
    }
  }

  const names = recorded ? Object.keys(recorded) : [];
  const passed = names.filter((name) => recorded?.[name]).length;

  return (
    <section className="card exercise-code" aria-label="Report your exercise results">
      <p className="card-kicker">Report your exercise results</p>
      <p className="feedback">
        The last cell of the exercise notebook prints a code such as <code>KD03-7-X2PM</code>. Paste it
        here to record which exercises you have passed. Your instructor can see this. It is your own
        report, not a grade.
      </p>
      <form onSubmit={submit} className="exercise-code-form">
        <label htmlFor={`exercise-code-${module}`}>Completion code</label>
        <input
          id={`exercise-code-${module}`}
          value={code}
          onChange={(event) => setCode(event.target.value)}
          autoComplete="off"
          autoCapitalize="characters"
          spellCheck={false}
          maxLength={64}
        />
        <button type="submit" className="btn btn-primary" disabled={busy || !code.trim()}>
          Record
        </button>
      </form>
      <p role="status" className="feedback">
        {message}
      </p>
      {recorded && (
        <div>
          <p className="feedback">
            Recorded so far: {passed} of {names.length} exercises passed.
          </p>
          <ul className="exercise-list">
            {names.map((name) => (
              <li key={name}>
                <code>{name}</code> <span className="share">{recorded[name] ? "passed" : "not yet"}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  );
}
