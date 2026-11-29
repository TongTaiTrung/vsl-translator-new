/** Text-to-sign page: type Vietnamese and get fingerspelling drawings, marks, tones and animated word signs. */

"use client";

import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { useDictation } from "@/lib/dictation";
import { type SignClip, type SignGroup, type SignToken, referenceTokens, tokenize } from "@/lib/text2sign";
import { ModeNav } from "../mode-nav";
import { Switch } from "../switch";
import { ThemeToggle } from "../theme-toggle";

const EXAMPLES = ["xin chào", "cảm ơn", "tôi tên là Việt", "hẹn gặp lại", "địa chỉ"];
const FINGERS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]];
const PALM = [0, 1, 5, 9, 13, 17, 0];
const FPS = 15;
const HOLD = 5;

type Clips = Record<string, SignClip>;

function viewOf(clip: SignClip) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  const add = (p: number[]) => {
    x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]);
    y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]);
  };
  for (let i = clip.span[0]; i <= clip.span[1]; i++) {
    add(clip.frames[i].p[0]);
    for (const h of clip.frames[i].h) h?.forEach(add);
  }
  const size = Math.max(x1 - x0, y1 - y0, 60) * 1.7 + 40;
  return { x: (x0 + x1) / 2 - size / 2, y: (y0 + y1) / 2 + size * 0.08 - size / 2, size };
}

function SignCanvas({ clip, still, speed }: { clip: SignClip; still: boolean; speed: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const settings = useRef({ still, speed });
  settings.current = { still, speed };

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const view = viewOf(clip);
    const lo = Math.max(0, clip.span[0] - 1);
    const hi = Math.min(clip.frames.length - 1, clip.span[1] + 1);
    let raf = 0;
    let last = -1;

    const draw = (ms: number) => {
      raf = requestAnimationFrame(draw);
      const { still, speed } = settings.current;
      const n = hi - lo + 1 + HOLD;
      const idx = still ? clip.key : lo + Math.min(Math.floor((ms / 1000) * FPS * speed) % n, hi - lo);
      const dpr = window.devicePixelRatio || 1;
      const w = Math.round(canvas.clientWidth * dpr);
      if (!w || (idx === last && canvas.width === w)) return;
      last = idx;
      if (canvas.width !== w) canvas.width = canvas.height = w;

      const style = getComputedStyle(canvas);
      const color = (name: string) => style.getPropertyValue(name).trim();
      const ctx = canvas.getContext("2d")!;
      const k = w / view.size;
      const P = (p: number[]): [number, number] => [(p[0] - view.x) * k, (p[1] - view.y) * k];
      const f = clip.frames[idx];
      const [nose, earL, earR, shL, shR, elL, elR, wrL, wrR] = f.p.map(P);

      ctx.clearRect(0, 0, w, w);
      ctx.lineCap = ctx.lineJoin = "round";
      ctx.strokeStyle = ctx.fillStyle = color("--sk-body");
      ctx.globalAlpha = 0.45;
      ctx.beginPath();
      ctx.moveTo(...shL); ctx.lineTo(...shR);
      ctx.lineTo(...P([f.p[4][0] + 8, 150])); ctx.lineTo(...P([f.p[3][0] - 8, 150]));
      ctx.closePath(); ctx.fill();
      ctx.globalAlpha = 1;
      ctx.lineWidth = 5 * dpr;
      for (const [s, e, wr] of [[shL, elL, wrL], [shR, elR, wrR]]) {
        ctx.beginPath(); ctx.moveTo(...s); ctx.lineTo(...e); ctx.lineTo(...wr); ctx.stroke();
      }
      const r = Math.hypot(earL[0] - earR[0], earL[1] - earR[1]) * 0.62;
      ctx.strokeStyle = ctx.fillStyle = color("--sk-head");
      ctx.lineWidth = 2 * dpr;
      ctx.beginPath(); ctx.arc(nose[0], nose[1] - r * 0.15, r, 0, Math.PI * 2); ctx.stroke();
      ctx.beginPath(); ctx.arc(nose[0], nose[1], 2.5 * dpr, 0, Math.PI * 2); ctx.fill();

      for (const hand of f.h) {
        if (!hand) continue;
        const pts = hand.map(P);
        ctx.strokeStyle = color("--sk-body");
        ctx.lineWidth = 2 * dpr;
        ctx.beginPath();
        PALM.forEach((i, j) => (j ? ctx.lineTo(...pts[i]) : ctx.moveTo(...pts[i])));
        ctx.stroke();
        FINGERS.forEach((finger, fi) => {
          ctx.strokeStyle = ctx.fillStyle = color(`--sk-f${fi}`);
          ctx.lineWidth = 3 * dpr;
          ctx.beginPath();
          ctx.moveTo(...pts[fi === 0 ? 1 : 0]);
          finger.forEach((i) => ctx.lineTo(...pts[i]));
          ctx.stroke();
          for (const i of finger) { ctx.beginPath(); ctx.arc(...pts[i], 2.2 * dpr, 0, Math.PI * 2); ctx.fill(); }
        });
      }
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [clip]);

  return <canvas ref={ref} className="sign-media" aria-hidden="true" />;
}

function SignTile({ token, clips, still, speed }: { token: SignToken; clips: Clips | null; still: boolean; speed: number }) {
  const clip = token.kind === "word" ? clips?.[token.key] : undefined;
  return (
    <figure className={`sign-tile is-${token.kind}`}>
      {token.image ? (
        <img className="sign-media is-drawing" src={`/signs/${token.image}.png`} alt={`Ký hiệu ${token.key}`} loading="lazy" />
      ) : clip ? (
        <SignCanvas clip={clip} still={still} speed={speed} />
      ) : (
        <div className="sign-media is-loading" />
      )}
      <figcaption>
        <b>{token.label}</b>
        <span>{token.hint}</span>
      </figcaption>
    </figure>
  );
}

export default function TextToSignPage() {
  const [text, setText] = useState("xin chào, tôi tên là Việt");
  const [query, setQuery] = useState(text);
  const [useWords, setUseWords] = useState(false);
  const [still, setStill] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [clips, setClips] = useState<Clips | null>(null);

  const field = useRef<HTMLTextAreaElement>(null);
  const base = useRef("");

  useLayoutEffect(() => {
    const el = field.current;
    if (!el) return;
    const fit = () => {
      el.style.height = "auto";
      el.style.height = `${el.scrollHeight + 2}px`;
    };
    fit();
    window.addEventListener("resize", fit);
    return () => window.removeEventListener("resize", fit);
  }, [text]);
  const dictation = useDictation((finalText, interim) => {
    const spoken = [finalText, interim].filter(Boolean).join(" ");
    setText([base.current, spoken].filter(Boolean).join(" "));
  });
  const toggleDictation = () => {
    if (dictation.listening) return dictation.stop();
    base.current = text.trim();
    dictation.start();
  };

  useEffect(() => {
    fetch("/signs/words.json").then((r) => r.json()).then(setClips).catch(() => setClips({}));
  }, []);

  useEffect(() => {
    const timer = setTimeout(() => setQuery(text), 150);
    return () => clearTimeout(timer);
  }, [text]);

  const groups: SignGroup[] = useMemo(() => tokenize(query, useWords), [query, useWords]);
  const reference = useMemo(referenceTokens, []);
  const count = groups.reduce((n, g) => n + g.tokens.length, 0);

  return (
    <div className="shell">
      <header className="topbar">
        <ModeNav />
        <div className="topbar-right">
          <ThemeToggle />
        </div>
      </header>

      <main className="t2s">
        <section className="t2s-input">
          <div className={`t2s-field${dictation.listening ? " is-listening" : ""}`}>
          <textarea
            ref={field}
            value={text}
            onChange={(e) => setText(e.target.value)}
            rows={2}
            placeholder="Nhập câu tiếng Việt, ví dụ: tôi tên là Việt"
            spellCheck={false}
            aria-label="Văn bản cần chuyển"
          />
          {dictation.supported && (
            <button
              type="button"
              className="t2s-mic"
              onClick={toggleDictation}
              aria-pressed={dictation.listening}
              aria-label={dictation.listening ? "Dừng ghi âm" : "Ghi âm giọng nói"}
              title={dictation.listening ? "Dừng ghi âm" : "Ghi âm giọng nói"}
            >
              <svg className="icon" viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
                {dictation.listening ? (
                  <rect x="7" y="7" width="10" height="10" rx="2" />
                ) : (
                  <>
                    <rect x="9" y="3" width="6" height="11" rx="3" />
                    <path d="M5 11a7 7 0 0 0 14 0M12 18v3" />
                  </>
                )}
              </svg>
              {dictation.listening && <span>Đang nghe…</span>}
            </button>
          )}
          </div>
          {dictation.error && <p className="t2s-error" role="alert">{dictation.error}</p>}
          <div className="t2s-examples">
            {EXAMPLES.map((ex) => (
              <button key={ex} onClick={() => { setText(ex); setQuery(ex); }}>{ex}</button>
            ))}
          </div>
          <div className="t2s-controls">
            <Switch checked={useWords} onChange={setUseWords} label="Ký hiệu cả từ" />
            <Switch checked={still} onChange={setStill} label="Dừng chuyển động" />
            <label className="t2s-speed">
              Tốc độ
              <input type="range" min={0.25} max={2} step={0.25} value={speed} onChange={(e) => setSpeed(+e.target.value)} />
              <output>{speed}×</output>
            </label>
          </div>
        </section>

        <section className="t2s-result" aria-live="polite">
          {groups.length === 0 ? (
            <p className="t2s-empty">Nhập văn bản để xem ký hiệu.</p>
          ) : (
            <>
              <p className="t2s-count">{groups.length} từ · {count} ký hiệu</p>
              {groups.map((g, gi) => (
                <div className="t2s-group" key={`${gi}-${g.text}`}>
                  <h3>{g.text}</h3>
                  <div className="sign-row">
                    {g.tokens.map((t, ti) => <SignTile key={ti} token={t} clips={clips} still={still} speed={speed} />)}
                  </div>
                </div>
              ))}
            </>
          )}
        </section>

        <details className="t2s-reference">
          <summary>Bảng ký hiệu</summary>
          <div className="sign-row">
            {reference.map((t) => <SignTile key={t.key} token={t} clips={clips} still={true} speed={speed} />)}
          </div>
        </details>
      </main>
    </div>
  );
}
