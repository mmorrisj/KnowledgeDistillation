import { extractQuestions } from "./questionText";

describe("extractQuestions", () => {
  it("reads quiz questions by ID", () => {
    const source = `
Some text.

<Quiz
  client:load
  lessonId="m/a"
  id="when"
  question="Which of these is the best candidate?"
  options={[
    { text: "A research assistant", feedback: "Too broad." },
    { text: "A classifier", correct: true, feedback: "Yes." },
  ]}
/>

<Quiz client:load lessonId="m/a" id="second" question="Why does a \\"soft\\" label help?" options={[]} />
`;
    expect(extractQuestions(source)).toEqual({
      when: "Which of these is the best candidate?",
      second: 'Why does a "soft" label help?',
    });
  });

  it("reads each statement of a sorting drill, numbered from zero in order", () => {
    const source = `
<SortDrill
  client:load
  lessonId="m/a"
  id="sort"
  categories={["Fine-tuning", "LoRA"]}
  items={[
    { text: "You train further on labels.", answer: "Fine-tuning", why: "Plain fine-tuning." },
    {
      text: "You freeze the model and add small matrices.",
      answer: "LoRA",
      why: "That is LoRA.",
    },
  ]}
/>
`;
    expect(extractQuestions(source)).toEqual({
      "sort:0": "You train further on labels.",
      "sort:1": "You freeze the model and add small matrices.",
    });
  });

  it("ignores components that do not save answers, example code, and incomplete tags", () => {
    const source = `
<PredictReveal client:load id="guess" question="What will happen?" />
<ReviewCard id="card" question="What is temperature?" answer="A divisor." />
<Quiz client:load lessonId="m/a" id="no-question" options={[]} />
<Quiz client:load lessonId="m/a" question="No ID here?" options={[]} />

\`\`\`mdx
<Quiz client:load lessonId="m/a" id="in-code" question="Only an example?" options={[]} />
\`\`\`
`;
    expect(extractQuestions(source)).toEqual({});
  });

  it("returns nothing for a lesson with no questions", () => {
    expect(extractQuestions("# Title\n\nJust prose.")).toEqual({});
  });
});

describe("the course's own lessons", () => {
  // The raw text of every lesson file.
  const lessons = import.meta.glob<string>("../content/lessons/**/*.mdx", {
    query: "?raw",
    import: "default",
    eager: true,
  });
  const files = Object.keys(lessons);

  it("every quiz and every sorting statement in every lesson gets its wording", () => {
    let quizzes = 0;
    let statements = 0;
    for (const file of files) {
      const source = lessons[file];
      const found = extractQuestions(source);
      const quizTags = source.match(/<Quiz\b/g)?.length ?? 0;
      const drillItems = [...source.matchAll(/<SortDrill\b[\s\S]*?\/>/g)]
        .map((tag) => tag[0].match(/\banswer:/g)?.length ?? 0)
        .reduce((a, b) => a + b, 0);
      const ids = Object.keys(found);
      expect(ids.filter((id) => !id.includes(":")), file).toHaveLength(quizTags);
      expect(ids.filter((id) => id.includes(":")), file).toHaveLength(drillItems);
      for (const text of Object.values(found)) expect(text.trim().length, file).toBeGreaterThan(10);
      quizzes += quizTags;
      statements += drillItems;
    }
    expect(files.length).toBeGreaterThan(40);
    expect(quizzes).toBeGreaterThan(40);
    expect(statements).toBeGreaterThan(10);
  });
});
