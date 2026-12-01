/**
 * Pull the wording of each recorded question out of a lesson's MDX source, so the
 * instructor view can show it next to the results. Keys are the IDs progress is saved under.
 */

const STRING = /"((?:[^"\\]|\\.)*)"/;

function unescape(raw: string): string {
  try {
    return JSON.parse(`"${raw}"`) as string;
  } catch {
    return raw;
  }
}

/** The value of a plain `name="..."` attribute inside one component tag. */
function attribute(tag: string, name: string): string | null {
  const match = tag.match(new RegExp(`\\s${name}=${STRING.source}`));
  return match ? unescape(match[1]) : null;
}

/** Every `<Name ... />` tag in the source. Fenced code is skipped: it may show example tags. */
function tags(source: string, name: string): string[] {
  const prose = source.replace(/^(`{3,}|~{3,})[\s\S]*?^\1.*$/gm, "");
  return prose.match(new RegExp(`<${name}\\b[\\s\\S]*?\\/>`, "g")) ?? [];
}

export function extractQuestions(source: string): Record<string, string> {
  const found: Record<string, string> = {};

  for (const tag of tags(source, "Quiz")) {
    const id = attribute(tag, "id");
    const question = attribute(tag, "question");
    if (id && question) found[id] = question;
  }

  // A sorting drill saves each statement separately, as "<id>:<position>".
  for (const tag of tags(source, "SortDrill")) {
    const id = attribute(tag, "id");
    const items = tag.match(/items=\{\[([\s\S]*)\]\}/)?.[1];
    if (!id || !items) continue;
    const texts = [...items.matchAll(new RegExp(`\\btext:\\s*${STRING.source}`, "g"))];
    texts.forEach((match, index) => {
      found[`${id}:${index}`] = unescape(match[1]);
    });
  }
  return found;
}
