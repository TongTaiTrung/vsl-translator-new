/** Reverse page: voice or typed Vietnamese turned into a sequence of still sign images. */

"use client";

import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";
import { type Manifest, type SignStep, translate } from "@/lib/reverse";
import { ThemeToggle } from "../theme-toggle";

interface Recognition {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  onresult: ((event: { resultIndex: number; results: ArrayLike<{ isFinal: boolean; 0: { transcript: string } }> }) => void) | null;
  onerror: ((event: { error: string }) => void) | null;
  onend: (() => void) | null;
  start(): void;
  stop(): void;
}

type RecognitionCtor = new () => Recognition;

function recognitionCtor(): RecognitionCtor | null {
  if (typeof window === "undefined") return null;
  const w = window as unknown as { SpeechRecognition?: RecognitionCtor; webkitSpeechRecognition?: RecognitionCtor };
  return w.SpeechRecognition ?? w.webkitSpeechRecognition ?? null;
}

function SignCard({ step }: { step: SignStep }) {
  return (
    <figure className={`sign-card${step.entry ? "" : " missing"}`}>
      {step.entry ? (
        <img src={`/signs/${step.entry.file}`} alt={`Kí hiệu ${step.label}`} loading="lazy" />
      ) : (
        <span className="sign-missing">Chưa có ảnh</span>
      )}
      <figcaption className="sign-label">{step.label}</figcaption>
    </figure>
  );
}

export default function Reverse() {
  const [manifest, setManifest] = useState<Manifest | null>(null);
  const [text, setText] = useState("");
  const [interim, setInterim] = useState("");
  const [listening, setListening] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const recognitionRef = useRef<Recognition | null>(null);
  const [canListen, setCanListen] = useState(false);

  useEffect(() => {
    setCanListen(recognitionCtor() !== null);
    fetch("/signs/manifest.json")
      .then((r) => r.json())
      .then(setManifest)
      .catch(() => setError("Không tải được bộ ảnh kí hiệu"));
    return () => recognitionRef.current?.stop();
  }, []);

  const words = useMemo(() => (manifest ? translate(`${text} ${interim}`, manifest) : []), [text, interim, manifest]);

  const toggleListen = () => {
    if (listening) {
      recognitionRef.current?.stop();
      return;
    }
    const Ctor = recognitionCtor();
    if (!Ctor) return;
    const recognition = new Ctor();
    recognition.lang = "vi-VN";
    recognition.continuous = true;
    recognition.interimResults = true;
    recognition.onresult = (event) => {
      let finalText = "";
      let pending = "";
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const result = event.results[i];
        if (result.isFinal) finalText += result[0].transcript;
        else pending += result[0].transcript;
      }
      if (finalText) setText((prev) => `${prev} ${finalText}`.trim());
      setInterim(pending);
    };
    recognition.onerror = (event) => {
      setError(event.error === "not-allowed" ? "Trình duyệt chưa cho phép dùng micro" : `Lỗi nhận giọng nói: ${event.error}`);
    };
    recognition.onend = () => {
      setListening(false);
      setInterim("");
    };
    setError(null);
    recognitionRef.current = recognition;
    recognition.start();
    setListening(true);
  };

  const speak = () => {
    if (!text.trim() || typeof speechSynthesis === "undefined") return;
    speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = "vi-VN";
    const voice = speechSynthesis.getVoices().find((v) => v.lang.toLowerCase().startsWith("vi"));
    if (voice) utterance.voice = voice;
    speechSynthesis.speak(utterance);
  };

  return (
    <div className="shell">
      <header className="topbar">
        <Link className="nav-pill" href="/">← Kí hiệu → Văn bản</Link>
        <div className="topbar-right">
          <ThemeToggle />
        </div>
      </header>

      <main className="reverse">
        <section className="reverse-input">
          <h1 className="reverse-title">Văn bản / giọng nói → Kí hiệu</h1>
          <textarea
            className="reverse-text"
            value={listening && interim ? `${text} ${interim}`.trim() : text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Nhập câu, ví dụ: xin chào"
            rows={3}
            readOnly={listening}
          />
          <div className="reverse-actions">
            <button className={`pill-button${listening ? " recording" : ""}`} onClick={toggleListen} disabled={!canListen}
              title={canListen ? undefined : "Trình duyệt này không hỗ trợ nhận giọng nói (hãy dùng Chrome/Edge/Safari)"}>
              <i className="rec-dot" />
              {listening ? "Dừng thu âm" : "Thu âm"}
            </button>
            <button className="pill-button" onClick={speak} disabled={!text.trim()}>Đọc to</button>
            <button className="pill-button" onClick={() => setText("")} disabled={!text}>
              Xoá
            </button>
          </div>
          {error && <p className="reverse-error">{error}</p>}
          {!canListen && <p className="reverse-hint">Trình duyệt này không hỗ trợ thu âm nhận giọng nói; vẫn có thể gõ chữ.</p>}
        </section>

        <section className="sign-words">
          {words.length === 0 && <p className="reverse-hint">Kí hiệu sẽ hiện ở đây.</p>}
          {words.map((word, w) => (
            <div className="sign-word" key={`${w}-${word.text}`}>
              <span className="sign-word-text">{word.text}</span>
              <div className="sign-row">
                {word.steps.map((s, k) => (
                  <SignCard key={k} step={s} />
                ))}
              </div>
            </div>
          ))}
        </section>
      </main>
    </div>
  );
}
