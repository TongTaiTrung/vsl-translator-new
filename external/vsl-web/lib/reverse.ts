/** Text-to-sign: fingerspells Vietnamese text as letters, shape marks and a final tone mark. */

export interface SignEntry {
  file: string;
}

export type Manifest = Record<string, SignEntry>;

export interface SignStep {
  label: string;
  cls: string;
  entry: SignEntry | null;
}

export interface SignWord {
  text: string;
  steps: SignStep[];
}

const TONES: Record<string, string> = {
  "́": "dấu sắc",
  "̀": "dấu huyền",
  "̉": "dấu hỏi",
  "̃": "dấu ngã",
  "̣": "dấu nặng",
};

const SHAPES: Record<string, string> = {
  "̆": "dấu ă",
  "̂": "dấu â,ô,ê",
  "̛": "dấu ơ,ư",
};

export function tokenize(text: string): string[] {
  return text
    .normalize("NFC")
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s]/gu, " ")
    .split(/\s+/)
    .filter(Boolean);
}

function step(cls: string, manifest: Manifest, label?: string): SignStep {
  return { cls, label: label ?? cls, entry: manifest[cls] ?? null };
}

export function spell(word: string, manifest: Manifest): SignStep[] {
  const steps: SignStep[] = [];
  let tone: string | null = null;
  for (const char of word.normalize("NFC")) {
    const parts = Array.from(char.normalize("NFD"));
    const base = parts[0] === "đ" ? "đ" : parts[0];
    steps.push(step(base, manifest, base.toUpperCase()));
    for (const mark of parts.slice(1)) {
      if (SHAPES[mark]) steps.push(step(SHAPES[mark], manifest));
      else if (TONES[mark]) tone = TONES[mark];
    }
  }
  if (tone) steps.push(step(tone, manifest));
  return steps;
}

export function translate(text: string, manifest: Manifest): SignWord[] {
  return tokenize(text).map((word) => ({ text: word, steps: spell(word, manifest) }));
}
