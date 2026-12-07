"use client";

import { useCallback, useRef, useState } from "react";
import { motion } from "framer-motion";
import Nav from "../components/Nav";
import Footer from "../components/Footer";
import { STORY_STARTERS } from "../lib/pebble";

type GenState = "idle" | "generating" | "done" | "error";

const LENGTHS = [
  { label: "Short", tokens: 60 },
  { label: "Medium", tokens: 120 },
  { label: "Long", tokens: 220 },
];

const TEMPS = [
  { label: "0.5", value: 0.5 },
  { label: "0.8", value: 0.8 },
  { label: "1.0", value: 1.0 },
];

const reveal = {
  hidden: { opacity: 0, y: 16 },
  visible: (i: number) => ({
    opacity: 1,
    y: 0,
    transition: {
      delay: i * 0.06,
      duration: 0.55,
      ease: [0.16, 1, 0.3, 1] as const,
    },
  }),
};

export default function PlaygroundPage() {
  const [prompt, setPrompt] = useState("");
  const [shownPrompt, setShownPrompt] = useState("");
  const [completion, setCompletion] = useState("");
  const [state, setState] = useState<GenState>("idle");
  const [error, setError] = useState("");
  const [copied, setCopied] = useState(false);
  const [tokenCount, setTokenCount] = useState(0);
  const [tokPerSec, setTokPerSec] = useState(0);
  const [length, setLength] = useState(1);
  const [temp, setTemp] = useState(1);
  const abortControllerRef = useRef<AbortController | null>(null);

  const generate = useCallback(
    async (text?: string) => {
      const input = (text ?? prompt).trim();
      if (!input || state === "generating") return;

      if (text !== undefined) setPrompt(text);
      abortControllerRef.current?.abort();
      const controller = new AbortController();
      abortControllerRef.current = controller;

      setShownPrompt(input);
      setCompletion("");
      setError("");
      setCopied(false);
      setTokenCount(0);
      setTokPerSec(0);
      setState("generating");

      const t0 = performance.now();

      try {
        const res = await fetch("/api/generate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            prompt: input,
            max_tokens: LENGTHS[length].tokens,
            temperature: TEMPS[temp].value,
            stream: true,
          }),
          signal: controller.signal,
        });

        if (!res.ok || !res.body) {
          const data = await res.json().catch(() => ({}));
          throw new Error(data.error || "Generation failed.");
        }

        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        let acc = "";

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });

          let nl = buffer.indexOf("\n");
          while (nl !== -1) {
            const line = buffer.slice(0, nl).trim();
            buffer = buffer.slice(nl + 1);
            if (line) {
              const evt = JSON.parse(line) as { t: string; n: number };
              acc += evt.t;
              setCompletion(acc);
              setTokenCount(evt.n);
              const elapsedSec = Math.max((performance.now() - t0) / 1000, 0.05);
              setTokPerSec(Math.round(evt.n / elapsedSec));
            }
            nl = buffer.indexOf("\n");
          }
        }

        setState("done");
      } catch (e) {
        if (e instanceof DOMException && e.name === "AbortError") {
          setState("done");
          return;
        }
        setError(e instanceof Error ? e.message : "Something went wrong.");
        setState("error");
      }
    },
    [prompt, state, length, temp],
  );

  const stop = () => {
    abortControllerRef.current?.abort();
    setState("done");
  };

  const clear = () => {
    abortControllerRef.current?.abort();
    setPrompt("");
    setShownPrompt("");
    setCompletion("");
    setTokenCount(0);
    setTokPerSec(0);
    setState("idle");
  };

  const copy = () => {
    navigator.clipboard?.writeText(shownPrompt + completion);
    setCopied(true);
    setTimeout(() => setCopied(false), 1600);
  };

  return (
    <>
      <Nav />

      <main className="container">
        <div className="play-wrap">
          {/* ── Header ─────────────────────────────────────────────── */}
          <motion.div
            className="play-header"
            initial="hidden"
            animate="visible"
            custom={0}
            variants={reveal}
          >
            <span className="mono-label">Interactive Studio · 24M Mamba-2 · Step 20,000</span>
            <h1 className="play-title">Write a story.</h1>
            <p className="play-sub">
              Pick a starter below or write your own opening line to stream live tokens directly
              from Pebble&apos;s trained Mamba-2 weights.
            </p>
          </motion.div>

          {/* ── Starter Prompts ────────────────────────────────────── */}
          <motion.div
            className="starter-row"
            initial="hidden"
            animate="visible"
            custom={1}
            variants={reveal}
          >
            {STORY_STARTERS.map((s) => (
              <button
                key={s}
                className={`starter-chip ${prompt === s ? "selected" : ""}`}
                onClick={() => generate(s)}
                disabled={state === "generating"}
              >
                {s}
              </button>
            ))}
          </motion.div>

          {/* ── Studio Frame (Input + Output) ──────────────────────── */}
          <motion.div
            className="studio"
            initial="hidden"
            animate="visible"
            custom={2}
            variants={reveal}
          >
            {/* Prompt Composer */}
            <div className="studio-composer">
              <div className="studio-composer-top">
                <span className="mono-label">Prompt</span>
                {prompt && state !== "generating" && (
                  <button className="text-btn" onClick={clear}>
                    Clear
                  </button>
                )}
              </div>

              <textarea
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    generate();
                  }
                }}
                placeholder="Once upon a time, a little dog..."
                maxLength={500}
                rows={2}
                aria-label="Story prompt"
              />

              <div className="studio-controls">
                <div className="control-cluster">
                  <div className="control-pill">
                    <span className="control-label">Length</span>
                    {LENGTHS.map((l, i) => (
                      <button
                        key={l.label}
                        className="pill-opt"
                        aria-pressed={length === i}
                        onClick={() => setLength(i)}
                      >
                        {l.label}
                      </button>
                    ))}
                  </div>

                  <div className="control-pill">
                    <span className="control-label">Temp</span>
                    {TEMPS.map((t, i) => (
                      <button
                        key={t.label}
                        className="pill-opt"
                        aria-pressed={temp === i}
                        onClick={() => setTemp(i)}
                      >
                        {t.label}
                      </button>
                    ))}
                  </div>
                </div>

                {state === "generating" ? (
                  <button className="studio-run stop" onClick={stop}>
                    Stop
                  </button>
                ) : (
                  <button
                    className="studio-run"
                    onClick={() => generate()}
                    disabled={!prompt.trim()}
                  >
                    Generate ↵
                  </button>
                )}
              </div>
            </div>

            {/* Dark Ink Reading Stage */}
            <div className="studio-stage" aria-live="polite">
              <div className="studio-stage-head">
                <span>Output · Pebble 24M</span>
                {tokenCount > 0 ? (
                  <span>
                    {tokenCount} tokens · {tokPerSec} tok/s
                  </span>
                ) : (
                  <span>O(1) recurrent state</span>
                )}
              </div>

              {shownPrompt ? (
                <>
                  <p className="studio-story">
                    <span>{shownPrompt}</span>
                    {completion}
                    {state === "generating" && <i className="cursor" />}
                  </p>

                  {state === "error" && (
                    <p style={{ marginTop: 16, color: "#d98a76", fontSize: "0.875rem" }}>
                      {error}
                    </p>
                  )}

                  {state === "done" && (
                    <div className="studio-stage-foot">
                      <span>
                        step 20,000 · temp {TEMPS[temp].label} · {tokenCount} tok
                      </span>
                      <div className="stage-actions">
                        <button className="stage-btn" onClick={copy}>
                          {copied ? "Copied" : "Copy"}
                        </button>
                        <button className="stage-btn" onClick={() => generate(shownPrompt)}>
                          Regenerate
                        </button>
                      </div>
                    </div>
                  )}
                </>
              ) : (
                <div className="studio-empty">
                  <p>
                    Select one of the prompts above or type an opening sentence and press{" "}
                    <kbd>Enter</kbd>.
                  </p>
                </div>
              )}
            </div>
          </motion.div>
        </div>
      </main>

      <Footer />
    </>
  );
}
