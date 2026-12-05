import Link from "next/link";
import Nav from "./components/Nav";
import Footer from "./components/Footer";
import { GITHUB_URL, MODEL, SAMPLE, TRAINING } from "./lib/pebble";

const fmt = (n: number) => n.toLocaleString("en-US");

export default function Home() {
  const progress = Math.min(100, (TRAINING.step / TRAINING.totalSteps) * 100);

  return (
    <>
      <Nav />

      <main className="container">
        {/* ── Hero ─────────────────────────────────────────────────── */}
        <section className="hero">
          <div className="hero-copy">
            <span className="label rise">Mamba-2 · {MODEL.params} parameters · Open source</span>
            <h1 className="rise d1">
              A tiny model
              <br />
              that tells stories.
            </h1>
            <p className="rise d2">
              Pebble is a small language model built from scratch in plain PyTorch. Trained on
              TinyStories, it writes short stories in clear English and is small enough to run
              locally on a laptop.
            </p>
            <div className="hero-actions rise d3">
              <Link href="/playground" className="btn btn-primary">
                Try the playground
              </Link>
              <a href={GITHUB_URL} target="_blank" rel="noopener noreferrer" className="btn btn-ghost">
                GitHub
              </a>
            </div>
          </div>

          <figure className="specimen rise d4">
            <div className="specimen-head">
              <span className="label">Real output</span>
              <span className="label">Step {fmt(SAMPLE.step)}</span>
            </div>
            <p className="story-text">
              <strong>{SAMPLE.prompt}</strong>
              {SAMPLE.completion}
            </p>
          </figure>
        </section>

        {/* ── Stats ────────────────────────────────────────────────── */}
        <div className="stats">
          <div className="stat">
            <span className="stat-value">{MODEL.params}</span>
            <span className="label">Parameters</span>
          </div>
          <div className="stat">
            <span className="stat-value">{MODEL.layers}</span>
            <span className="label">Mamba-2 layers</span>
          </div>
          <div className="stat">
            <span className="stat-value">{fmt(MODEL.vocab)}</span>
            <span className="label">Vocabulary</span>
          </div>
          <div className="stat">
            <span className="stat-value">O(1)</span>
            <span className="label">Memory per token</span>
          </div>
        </div>

        {/* ── How it works ─────────────────────────────────────────── */}
        <section className="section" id="how">
          <div className="section-head">
            <span className="label">How it works</span>
            <h2>Memory that doesn&apos;t grow.</h2>
            <p>
              Transformers re-read every earlier word before writing the next one, so they slow
              down as text gets longer. Pebble keeps a fixed-size memory instead and updates it one
              word at a time.
            </p>
          </div>

          <div className="steps">
            <div className="step">
              <span className="label">01</span>
              <h3>Read</h3>
              <p>Each incoming token is mapped into a compact internal representation.</p>
            </div>
            <div className="step">
              <span className="label">02</span>
              <h3>Remember</h3>
              <p>A fixed-size state decides what to keep and what to forget at every step.</p>
            </div>
            <div className="step">
              <span className="label">03</span>
              <h3>Write</h3>
              <p>The next word is predicted from that state — same speed at word 10 or word 10,000.</p>
            </div>
          </div>
        </section>

        {/* ── Training ─────────────────────────────────────────────── */}
        <section className="section" id="training">
          <div className="section-head">
            <span className="label">Training</span>
            <h2>Trained on a single GPU.</h2>
          </div>

          <div className="progress">
            <div className="progress-row">
              <span>
                <span className={`dot ${TRAINING.status === "Complete" ? "live" : "off"}`} />
                {TRAINING.status}
              </span>
              <span className="mono">
                Step {fmt(TRAINING.step)} / {fmt(TRAINING.totalSteps)}
              </span>
            </div>
            <div className="progress-track">
              <div className="progress-fill" style={{ width: `${progress}%` }} />
            </div>
          </div>

          <div className="spec-grid">
            <ul className="spec-list">
              <li className="spec-title">
                <span className="label">Training run</span>
              </li>
              <li>
                <span>Dataset</span>
                <span>
                  {TRAINING.dataset} · {TRAINING.datasetDetail}
                </span>
              </li>
              <li>
                <span>Hardware</span>
                <span>{TRAINING.hardware}</span>
              </li>
              <li>
                <span>Precision</span>
                <span>{TRAINING.precision}</span>
              </li>
              <li>
                <span>Optimizer</span>
                <span>{TRAINING.optimizer}</span>
              </li>
              <li>
                <span>Best validation loss</span>
                <span>{TRAINING.bestValLoss.toFixed(2)}</span>
              </li>
            </ul>

            <ul className="spec-list">
              <li className="spec-title">
                <span className="label">Model</span>
              </li>
              <li>
                <span>Architecture</span>
                <span>Mamba-2 (state space)</span>
              </li>
              <li>
                <span>Layers × width</span>
                <span>
                  {MODEL.layers} × {MODEL.dModel}
                </span>
              </li>
              <li>
                <span>Heads · state size</span>
                <span>
                  {MODEL.heads} · {MODEL.stateSize}
                </span>
              </li>
              <li>
                <span>Vocabulary</span>
                <span>{fmt(MODEL.vocab)} tokens (BPE)</span>
              </li>
              <li>
                <span>Training context</span>
                <span>{MODEL.context} tokens</span>
              </li>
            </ul>
          </div>
        </section>

        {/* ── CTA ──────────────────────────────────────────────────── */}
        <section className="section cta">
          <h2>Try Pebble in the playground.</h2>
          <Link href="/playground" className="btn btn-primary">
            Open playground
          </Link>
        </section>
      </main>

      <Footer />
    </>
  );
}
