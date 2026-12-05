"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import Nav from "../components/Nav";
import Footer from "../components/Footer";
import { STORY_STARTERS } from "../lib/pebble";

type ServerState = "checking" | "online" | "offline";
type GenState = "idle" | "generating" | "done" | "error";

const LENGTHS = [
  { label: "Short", tokens: 60 },
  { label: "Medium", tokens: 120 },
  { label: "Long", tokens: 240 },
];

const STYLES = [
  { label: "Focused", temperature: 0.5 },
  { label: "Balanced", temperature: 0.8 },
  { label: "Playful", temperature: 1.0 },
];

export default function PlaygroundPage() {
  const [server, setServer] = useState<ServerState>("checking");
  const [modelLabel, setModelLabel] = useState("");
  const [prompt, setPrompt] = useState("");
  const [shownPrompt, setShownPrompt] = useState("");
  const [completion, setCompletion] = useState("");
  const [state, setState] = useState<GenState>("idle");
  const [error, setError] = useState("");
  const [length, setLength] = useState(1);
  const [style, setStyle] = useState(1);
  const abortRef = useRef(false);

  const fetchHealth = useCallback(async () => {
    try {
      const res = await fetch("/api/health", { cache: "no-store" });
      const data = await res.json();
      if (data.online) {
        return { online: true as const, model: String(data.model ?? "") };
      }
      return { online: false as const, model: "" };
    } catch {
      return { online: false as const, model: "" };
    }
  }, []);

  const checkServer = useCallback(async () => {
    setServer("checking");
    const result = await fetchHealth();
    setServer(result.online ? "online" : "offline");
    if (result.online) setModelLabel(result.model);
  }, [fetchHealth]);

  useEffect(() => {
    let active = true;
    fetchHealth().then((result) => {
      if (!active) return;
      setServer(result.online ? "online" : "offline");
      if (result.online) setModelLabel(result.model);
    });
    return () => {
      active = false;
    };
  }, [fetchHealth]);

  const generate = useCallback(
    async (text?: string) => {
      const input = (text ?? prompt).trim();
      if (!input || state === "generating") return;

      if (text) setPrompt(text);
      abortRef.current = false;
      setShownPrompt(input);
      setCompletion("");
      setError("");
      setState("generating");

      try {
        const res = await fetch("/api/generate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            prompt: input,
            max_tokens: LENGTHS[length].tokens,
            temperature: STYLES[style].temperature,
          }),
        });
        const data = await res.json();
        if (!res.ok) {
          if (res.status === 503) setServer("offline");
          throw new Error(data.error || "Generation failed.");
        }

        const full: string = data.output ?? "";
        const rest = full.startsWith(input) ? full.slice(input.length) : ` ${full}`;

        // Reveal the finished text word by word.
        const pieces = rest.split(/(\s+)/);
        let acc = "";
        for (const piece of pieces) {
          if (abortRef.current) break;
          acc += piece;
          setCompletion(acc);
          if (piece.trim()) await new Promise((r) => setTimeout(r, 28));
        }
        setState("done");
      } catch (e) {
        setError(e instanceof Error ? e.message : "Something went wrong.");
        setState("error");
      }
    },
    [prompt, state, length, style],
  );

  const stop = () => {
    abortRef.current = true;
    setState("done");
  };

  const copy = () => navigator.clipboard?.writeText(shownPrompt + completion);

  const statusText =
    server === "checking" ? "Checking model…" : server === "online" ? modelLabel || "Model online" : "Model offline";

  return (
    <>
      <Nav />

      <main className="container">
        <div className="play">
          <div className="play-head rise">
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <span className="label">Playground</span>
              <h1>
                Start a story.
              </h1>
            </div>
            <span className="status-pill">
              <span className={`dot ${server === "online" ? "live" : server === "offline" ? "off" : ""}`} />
              {statusText}
            </span>
          </div>

          {server === "offline" && (
            <div className="notice rise d1">
              <p>
                <strong>The model server isn&apos;t running.</strong> Download <code>best.pt</code> and{" "}
                <code>tokenizer.json</code> from your Colab run into <code>ml/checkpoints/</code>, then start it
                from the repo root:
              </p>
              <pre>python ml/server.py --checkpoint ml/checkpoints/best.pt</pre>
              <div>
                <button className="btn btn-ghost btn-sm" onClick={checkServer}>
                  Check again
                </button>
              </div>
            </div>
          )}

          <div className="composer rise d1">
            <textarea
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  generate();
                }
              }}
              placeholder="Once upon a time…"
              maxLength={500}
              rows={2}
              aria-label="Story beginning"
            />
            <div className="composer-bar">
              <div className="controls">
                <div className="segmented" role="group" aria-label="Length">
                  {LENGTHS.map((l, i) => (
                    <button key={l.label} aria-pressed={length === i} onClick={() => setLength(i)}>
                      {l.label}
                    </button>
                  ))}
                </div>
                <div className="segmented" role="group" aria-label="Style">
                  {STYLES.map((s, i) => (
                    <button key={s.label} aria-pressed={style === i} onClick={() => setStyle(i)}>
                      {s.label}
                    </button>
                  ))}
                </div>
              </div>
              {state === "generating" ? (
                <button className="btn btn-ghost btn-sm" onClick={stop}>
                  Stop
                </button>
              ) : (
                <button
                  className="btn btn-primary btn-sm"
                  onClick={() => generate()}
                  disabled={!prompt.trim() || server !== "online"}
                >
                  Write
                </button>
              )}
            </div>
          </div>

          <div className="chips rise d2">
            {STORY_STARTERS.map((s) => (
              <button key={s} className="chip" onClick={() => generate(s)} disabled={server !== "online"}>
                {s}
              </button>
            ))}
          </div>

          <div className={`output rise d3 ${shownPrompt ? "filled" : ""}`} aria-live="polite">
            {shownPrompt ? (
              <>
                <p className="story-text">
                  <strong>{shownPrompt}</strong>
                  {completion}
                  {state === "generating" && <span className="cursor" />}
                </p>
                {state === "error" && (
                  <p style={{ marginTop: 16, color: "var(--ink)", fontSize: "0.875rem", fontWeight: 500 }}>{error}</p>
                )}
                {state === "done" && (
                  <div className="output-foot">
                    <span className="label">Pebble · {STYLES[style].label.toLowerCase()}</span>
                    <div style={{ display: "flex", gap: 8 }}>
                      <button className="btn btn-ghost btn-sm" onClick={copy}>
                        Copy
                      </button>
                      <button className="btn btn-ghost btn-sm" onClick={() => generate(shownPrompt)}>
                        Try again
                      </button>
                    </div>
                  </div>
                )}
              </>
            ) : (
              <p className="output-empty">
                Type the first few words of a story, or pick a starter above. Pebble works best with simple,
                child-friendly openings.
              </p>
            )}
          </div>
        </div>
      </main>

      <Footer />
    </>
  );
}
