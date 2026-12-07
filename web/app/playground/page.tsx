"use client";

import { useCallback, useMemo, useRef, useState } from "react";
import { motion } from "framer-motion";
import Nav from "../components/Nav";
import Footer from "../components/Footer";
import { STORY_STARTERS } from "../lib/pebble";

type GenState = "idle" | "generating" | "done" | "error";

const LENGTHS = [
  { label: "Short", tokens: 70 },
  { label: "Medium", tokens: 130 },
  { label: "Long", tokens: 220 },
];

const STYLES = [
  { label: "Focused", temp: 0.5 },
  { label: "Balanced", temp: 0.8 },
  { label: "Creative", temp: 1.0 },
];

const PLACE_WORDS = new Set([
  "park",
  "forest",
  "beach",
  "garden",
  "castle",
  "woods",
  "lake",
  "school",
  "house",
  "village",
  "zoo",
  "farm",
  "town",
  "river",
  "mountain",
  "cave",
  "kitchen",
  "room",
]);

const CHAT_GREETINGS = /^(hi|hello|hey|yo|sup|namaste|hola|good\s+(morning|evening|afternoon))\b/i;
const CHAT_QUESTIONS = /^(who|what|why|how|when|where|can\s+you|are\s+you|do\s+you)\b/i;
const STORY_REQUEST = /^(?:please\s+)?(?:write|tell|make|give)(?:\s+me)?\s+(?:a\s+)?(?:short\s+)?story\s+(?:about|on|of)\s+(.+)$/i;

function getSmartSuggestion(raw: string): { reason: string; suggestion: string } | null {
  const clean = raw.trim();
  if (!clean) return null;

  // "write a story about a brave dog" -> turn directly into a story opening
  const reqMatch = clean.match(STORY_REQUEST);
  if (reqMatch && reqMatch[1]) {
    const topic = reqMatch[1].replace(/[.!?]+$/, "").trim();
    if (topic) {
      const hasArticle = /^(a|an|the|two|three)\b/i.test(topic);
      return {
        reason: "Write the first line instead of an instruction:",
        suggestion: hasArticle
          ? `Once upon a time, there was ${topic}`
          : `Once upon a time, there was a ${topic}`,
      };
    }
  }

  // Greetings or Q&A questions
  if (CHAT_GREETINGS.test(clean) || CHAT_QUESTIONS.test(clean) || clean.endsWith("?")) {
    return {
      reason: "Pebble isn't a Q&A chatbot — try a story opening:",
      suggestion: "Once upon a time, a curious little fox walked into the",
    };
  }

  // Bare single word (e.g. "park", "dragon", "cat")
  const words = clean.split(/\s+/);
  if (words.length === 1) {
    const w = words[0].replace(/[^a-zA-Z'-]/g, "").toLowerCase();
    if (w.length >= 2) {
      const suggestion = PLACE_WORDS.has(w)
        ? `One sunny day at the ${w},`
        : `Once upon a time, a little ${w}`;
      return {
        reason: "Single words work best inside an opening phrase:",
        suggestion,
      };
    }
  }

  return null;
}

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
  const [starterPage, setStarterPage] = useState(0);
  const [prompt, setPrompt] = useState(STORY_STARTERS[0]);
  const [shownPrompt, setShownPrompt] = useState("");
  const [completion, setCompletion] = useState("");
  const [state, setState] = useState<GenState>("idle");
  const [error, setError] = useState("");
  const [copied, setCopied] = useState(false);
  const [tokenCount, setTokenCount] = useState(0);
  const [tokPerSec, setTokPerSec] = useState(0);
  const [length, setLength] = useState(1);
  const [styleIdx, setStyleIdx] = useState(1);
  const abortControllerRef = useRef<AbortController | null>(null);

  const visibleStarters = useMemo(() => {
    const start = (starterPage * 4) % STORY_STARTERS.length;
    const items: string[] = [];
    for (let i = 0; i < 4; i++) {
      items.push(STORY_STARTERS[(start + i) % STORY_STARTERS.length]);
    }
    return items;
  }, [starterPage]);

  const helper = useMemo(() => getSmartSuggestion(prompt), [prompt]);

  const runStream = useCallback(
    async (opts: { fullInput: string; displayPrompt: string; initialCompletion: string; priorTokens: number }) => {
      if (state === "generating") return;

      abortControllerRef.current?.abort();
      const controller = new AbortController();
      abortControllerRef.current = controller;

      setShownPrompt(opts.displayPrompt);
      setCompletion(opts.initialCompletion);
      setError("");
      setCopied(false);
      setTokenCount(opts.priorTokens);
      setTokPerSec(0);
      setState("generating");

      const t0 = performance.now();

      try {
        // Keep last ~2000 chars so context fits comfortably within Mamba-2's training window
        const modelInput =
          opts.fullInput.length > 2000 ? opts.fullInput.slice(opts.fullInput.length - 2000) : opts.fullInput;

        const res = await fetch("/api/generate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            prompt: modelInput,
            max_tokens: LENGTHS[length].tokens,
            temperature: STYLES[styleIdx].temp,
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
        let acc = opts.initialCompletion;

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
              setTokenCount(opts.priorTokens + evt.n);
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
    [state, length, styleIdx],
  );

  const generate = useCallback(
    (text?: string) => {
      const input = (text ?? prompt).trim();
      if (!input || state === "generating") return;
      if (text !== undefined) setPrompt(text);
      void runStream({
        fullInput: input,
        displayPrompt: input,
        initialCompletion: "",
        priorTokens: 0,
      });
    },
    [prompt, state, runStream],
  );

  const continueStory = useCallback(() => {
    const fullSoFar = (shownPrompt + completion).trim();
    if (!fullSoFar || state === "generating") return;
    void runStream({
      fullInput: fullSoFar,
      displayPrompt: shownPrompt,
      initialCompletion: completion,
      priorTokens: tokenCount,
    });
  }, [shownPrompt, completion, tokenCount, state, runStream]);

  const shuffleStarters = () => {
    const nextPage = (starterPage + 1) % Math.ceil(STORY_STARTERS.length / 4);
    setStarterPage(nextPage);
    const nextFirst = STORY_STARTERS[(nextPage * 4) % STORY_STARTERS.length];
    if (state !== "generating") {
      setPrompt(nextFirst);
    }
  };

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
            <span className="mono-label">Story Completion Studio · 24M Mamba-2 · Step 20,000</span>
            <h1 className="play-title">Begin a story.</h1>
            <p className="play-sub">
              Pebble is a story-completion model, not a chatbot. Write the first few words of a
              sentence — or pick an opening line below — and Pebble writes what happens next.
            </p>
          </motion.div>

          {/* ── Starter Prompts + Shuffle ───────────────────────────── */}
          <motion.div
            className="starter-row"
            initial="hidden"
            animate="visible"
            custom={1}
            variants={reveal}
          >
            {visibleStarters.map((s) => (
              <button
                key={s}
                className={`starter-chip ${prompt === s ? "selected" : ""}`}
                onClick={() => generate(s)}
                disabled={state === "generating"}
              >
                {s}…
              </button>
            ))}
            <button
              className="shuffle-chip"
              onClick={shuffleStarters}
              disabled={state === "generating"}
              title="Load more story starters"
            >
              ↻ Shuffle
            </button>
          </motion.div>

          {/* ── Studio Frame (Opening Line + Story Stage) ──────────── */}
          <motion.div
            className="studio"
            initial="hidden"
            animate="visible"
            custom={2}
            variants={reveal}
          >
            {/* Opening Line Composer */}
            <div className="studio-composer">
              <div className="studio-composer-top">
                <div className="composer-heading">
                  <span className="mono-label" style={{ color: "var(--stone-900)" }}>
                    Opening line
                  </span>
                  <span className="composer-hint">
                    Pebble continues directly from your words
                  </span>
                </div>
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
                placeholder="e.g. Once upon a time, a little dog walked into..."
                maxLength={500}
                rows={2}
                aria-label="Story opening line"
                spellCheck={false}
                autoComplete="off"
                autoCorrect="off"
                data-gramm="false"
                data-gramm_editor="false"
                data-enable-grammarly="false"
              />

              {/* Smart Helper for Single Words / Chat Prompts */}
              {helper && state !== "generating" && (
                <div className="smart-tip">
                  <span className="smart-tip-label">{helper.reason}</span>
                  <button
                    className="smart-tip-btn"
                    onClick={() => generate(helper.suggestion)}
                  >
                    &ldquo;{helper.suggestion}…&rdquo; →
                  </button>
                </div>
              )}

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
                    <span className="control-label">Style</span>
                    {STYLES.map((s, i) => (
                      <button
                        key={s.label}
                        className="pill-opt"
                        aria-pressed={styleIdx === i}
                        onClick={() => setStyleIdx(i)}
                        title={`Temperature ${s.temp}`}
                      >
                        {s.label}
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
                    Continue story ↵
                  </button>
                )}
              </div>
            </div>

            {/* Dark Ink Reading Stage */}
            <div className="studio-stage" aria-live="polite">
              <div className="studio-stage-head">
                <span>Story · Pebble 24M</span>
                {tokenCount > 0 ? (
                  <span>
                    {tokenCount} tokens{tokPerSec > 0 ? ` · ${tokPerSec} tok/s` : ""}
                  </span>
                ) : (
                  <span>Ready to continue</span>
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
                        {STYLES[styleIdx].label.toLowerCase()} · {tokenCount} tokens generated
                      </span>
                      <div className="stage-actions">
                        <button className="stage-btn" onClick={copy}>
                          {copied ? "Copied" : "Copy"}
                        </button>
                        <button className="stage-btn" onClick={() => generate(shownPrompt)}>
                          Regenerate
                        </button>
                        <button className="stage-btn highlight" onClick={continueStory}>
                          Continue →
                        </button>
                      </div>
                    </div>
                  )}
                </>
              ) : (
                <div className="studio-empty">
                  <p>
                    Click <strong>Continue story ↵</strong> (or press <kbd>Enter</kbd>) to watch
                    Pebble continue from{" "}
                    <em>&ldquo;{prompt.trim() || STORY_STARTERS[0]}…&rdquo;</em>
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
