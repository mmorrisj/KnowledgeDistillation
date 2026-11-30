import type { Progress, ProgressStore, QuizRecord } from "./progress";

/** Saves that have not reached the server yet. Kept in the browser so a reload does not lose them. */
export const OUTBOX_KEY = "kd-course:outbox:v1";
const OUTBOX_LIMIT = 200;

type PendingSave =
  | { kind: "lesson"; lessonId: string }
  | { kind: "quiz"; lessonId: string; quizId: string; answer: string; correct: boolean };

const empty = (): Progress => ({ lessons: {}, quizzes: {} });

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isPendingSave(value: unknown): value is PendingSave {
  if (!isRecord(value) || typeof value.lessonId !== "string") return false;
  if (value.kind === "lesson") return true;
  return (
    value.kind === "quiz" &&
    typeof value.quizId === "string" &&
    typeof value.answer === "string" &&
    typeof value.correct === "boolean"
  );
}

function isProgress(value: unknown): value is Progress {
  return isRecord(value) && isRecord(value.lessons) && isRecord(value.quizzes);
}

/** The server will never accept this save, so sending it again is pointless. */
function refusedForGood(status: number): boolean {
  return status >= 400 && status < 500 && status !== 401 && status !== 408;
}

/** Keeps progress on the course server. Used when instructor tracking is on. */
export class ServerProgressStore implements ProgressStore {
  private progress: Progress = empty();
  private loading: Promise<Progress> | null = null;
  private outbox: PendingSave[];
  private sending: Promise<void> = Promise.resolve();
  private listeners = new Set<(progress: Progress) => void>();
  private pendingListeners = new Set<(count: number) => void>();
  private fetchFn: typeof fetch;
  private storage: Storage | null;

  constructor(fetchFn?: typeof fetch, storage?: Storage) {
    this.fetchFn = fetchFn ?? ((...args) => fetch(...args));
    this.storage = storage ?? (typeof localStorage === "undefined" ? null : localStorage);
    this.outbox = this.readOutbox();
  }

  private readOutbox(): PendingSave[] {
    try {
      const data: unknown = JSON.parse(this.storage?.getItem(OUTBOX_KEY) ?? "[]");
      return Array.isArray(data) ? data.filter(isPendingSave).slice(0, OUTBOX_LIMIT) : [];
    } catch {
      return [];
    }
  }

  private writeOutbox(): void {
    try {
      this.storage?.setItem(OUTBOX_KEY, JSON.stringify(this.outbox));
    } catch {
      // Storage is blocked or full: the saves are still retried during this page view.
    }
    this.pendingListeners.forEach((fn) => fn(this.outbox.length));
  }

  private publish(progress: Progress): void {
    this.progress = progress;
    this.listeners.forEach((fn) => fn(progress));
  }

  /** Show a save on the page straight away, before the server has confirmed it. */
  private applyLocally(save: PendingSave): void {
    const { lessons, quizzes } = this.progress;
    if (save.kind === "lesson") {
      if (lessons[save.lessonId]) return;
      const completedAt = new Date().toISOString();
      this.publish({ lessons: { ...lessons, [save.lessonId]: { completedAt } }, quizzes });
      return;
    }
    const key = `${save.lessonId}#${save.quizId}`;
    const previous = quizzes[key];
    const record: QuizRecord = {
      attempts: (previous?.attempts ?? 0) + 1,
      correct: save.correct || (previous?.correct ?? false),
      lastAnswer: save.answer,
    };
    this.publish({ lessons, quizzes: { ...quizzes, [key]: record } });
  }

  private async post(save: PendingSave): Promise<Response> {
    const [path, body] =
      save.kind === "lesson"
        ? ["/api/progress/lessons", { lesson_id: save.lessonId }]
        : [
            "/api/progress/quizzes",
            {
              lesson_id: save.lessonId,
              quiz_id: save.quizId,
              answer: save.answer,
              correct: save.correct,
            },
          ];
    return this.fetchFn(path, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-KD-Course": "1" },
      body: JSON.stringify(body),
    });
  }

  /** Send waiting saves in order. Stops at the first one the server cannot take right now. */
  private flush(): Promise<void> {
    this.sending = this.sending.then(async () => {
      while (this.outbox.length > 0) {
        let response: Response;
        try {
          response = await this.post(this.outbox[0]);
        } catch {
          return; // No connection: keep everything and try again later.
        }
        if (!response.ok && !refusedForGood(response.status)) return;
        this.outbox = this.outbox.slice(1);
        this.writeOutbox();
      }
    });
    return this.sending;
  }

  private async save(save: PendingSave): Promise<void> {
    this.applyLocally(save);
    if (this.outbox.length >= OUTBOX_LIMIT) return;
    this.outbox = [...this.outbox, save];
    this.writeOutbox();
    await this.flush();
  }

  load(): Promise<Progress> {
    this.loading ??= (async () => {
      await this.flush();
      try {
        const response = await this.fetchFn("/api/progress", {
          headers: { Accept: "application/json" },
        });
        const data: unknown = response.ok ? await response.json() : null;
        if (isProgress(data)) this.progress = data;
      } catch {
        // Offline: start from what this page knows.
      }
      // Saves still waiting are not in the server's answer yet; show them anyway.
      this.outbox.forEach((save) => this.applyLocally(save));
      return this.progress;
    })();
    return this.loading.then(() => this.progress);
  }

  async completeLesson(lessonId: string): Promise<void> {
    await this.load();
    if (this.progress.lessons[lessonId]) return;
    await this.save({ kind: "lesson", lessonId });
  }

  async recordQuiz(lessonId: string, quizId: string, answer: string, correct: boolean): Promise<void> {
    await this.load();
    await this.save({ kind: "quiz", lessonId, quizId, answer, correct });
  }

  subscribe(fn: (progress: Progress) => void): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  /** How many saves have not reached the server yet. */
  pendingCount(): number {
    return this.outbox.length;
  }

  subscribePending(fn: (count: number) => void): () => void {
    this.pendingListeners.add(fn);
    return () => this.pendingListeners.delete(fn);
  }
}
