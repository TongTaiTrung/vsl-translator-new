/** Splits Vietnamese text into VSL sign tokens: fingerspelled letters, diacritic marks, tones and word signs. */

export type TokenKind = "letter" | "mark" | "tone" | "word";

export interface SignToken {
  kind: TokenKind;
  key: string;
  label: string;
  hint: string;
  image?: string;
}

export interface SignGroup {
  text: string;
  tokens: SignToken[];
}

export interface SignClip {
  frames: { p: number[][]; h: (number[][] | null)[] }[];
  span: [number, number];
  key: number;
}

export const WORD_SIGNS: Record<string, { key: string; label: string }> = {
  "xin chào": { key: "xin chào", label: "xin chào" },
  "cảm ơn": { key: "cảm ơn", label: "cảm ơn" },
  "gặp": { key: "gặp", label: "gặp" },
  "địa chỉ": { key: "địa chỉ", label: "địa chỉ" },
  "tôi": { key: "toi", label: "tôi" },
  "tên là": { key: "ten_la", label: "tên là" },
};

const LETTERS = "abcdđeghiklmnopqrstuvxy";

const MARKS: Record<string, SignToken> = {
  "̆": { kind: "mark", key: "dấu ă", label: "ă", hint: "dấu ă", image: "mark-breve" },
  "̂": { kind: "mark", key: "dấu â,ô,ê", label: "â ô ê", hint: "dấu mũ", image: "mark-circ" },
  "̛": { kind: "mark", key: "dấu ơ,ư", label: "ơ ư", hint: "dấu móc", image: "mark-horn" },
};

const TONES: Record<string, SignToken> = {
  "́": { kind: "tone", key: "dấu sắc", label: "sắc", hint: "dấu thanh", image: "tone-sac" },
  "̀": { kind: "tone", key: "dấu huyền", label: "huyền", hint: "dấu thanh", image: "tone-huyen" },
  "̉": { kind: "tone", key: "dấu hỏi", label: "hỏi", hint: "dấu thanh", image: "tone-hoi" },
  "̃": { kind: "tone", key: "dấu ngã", label: "ngã", hint: "dấu thanh", image: "tone-nga" },
  "̣": { kind: "tone", key: "dấu nặng", label: "nặng", hint: "dấu thanh", image: "tone-nang" },
};

export function letterToken(c: string): SignToken | null {
  if (!LETTERS.includes(c)) return null;
  return { kind: "letter", key: c, label: c.toUpperCase(), hint: "chữ cái", image: c === "đ" ? "dd" : c };
}

function wordToken(text: string): SignToken {
  const { key, label } = WORD_SIGNS[text];
  return { kind: "word", key, label, hint: "ký hiệu từ" };
}

function spell(word: string): SignToken[] {
  const out: SignToken[] = [];
  let tone: SignToken | null = null;
  for (const ch of word) {
    const [base, ...marks] = ch.normalize("NFD");
    const letter = letterToken(base);
    if (letter) out.push(letter);
    for (const m of marks) {
      if (MARKS[m]) out.push({ ...MARKS[m], label: (base + m).normalize("NFC").toUpperCase() });
      else if (TONES[m]) tone = TONES[m];
    }
  }
  if (tone) out.push(tone);
  return out;
}

export function tokenize(text: string, useWords: boolean): SignGroup[] {
  const words = text.normalize("NFC").toLowerCase().split(/[^\p{L}\p{M}]+/u).filter(Boolean);
  const groups: SignGroup[] = [];
  for (let i = 0; i < words.length; i++) {
    const pair = words.slice(i, i + 2).join(" ");
    if (useWords && i + 1 < words.length && WORD_SIGNS[pair]) {
      groups.push({ text: pair, tokens: [wordToken(pair)] });
      i++;
    } else if (useWords && WORD_SIGNS[words[i]]) {
      groups.push({ text: words[i], tokens: [wordToken(words[i])] });
    } else {
      const tokens = spell(words[i]);
      if (tokens.length) groups.push({ text: words[i], tokens });
    }
  }
  return groups;
}

export function referenceTokens(): SignToken[] {
  return [
    ...[...LETTERS].map((c) => letterToken(c)!),
    ...Object.values(MARKS),
    ...Object.values(TONES),
    ...Object.keys(WORD_SIGNS).map(wordToken),
  ];
}
