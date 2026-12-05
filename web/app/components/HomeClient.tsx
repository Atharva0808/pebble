"use client";

import { motion } from "framer-motion";
import { MODEL, SAMPLE, TRAINING } from "../lib/pebble";

const fmt = (n: number) => n.toLocaleString("en-US");

const reveal = {
  hidden: { opacity: 0, y: 20 },
  visible: (i: number) => ({
    opacity: 1,
    y: 0,
    transition: {
      delay: i * 0.08,
      duration: 0.65,
      ease: [0.16, 1, 0.3, 1] as const,
    },
  }),
};

export default function HomeClient() {
  return (
    <main className="container">
      {/* ── Masthead ───────────────────────────────────────────────── */}
      <section className="masthead">
        <motion.h1 initial="hidden" animate="visible" custom={0} variants={reveal}>
          Small model,
          <br />
          clear stories.
        </motion.h1>

        <motion.div
          className="masthead-sub"
          initial="hidden"
          animate="visible"
          custom={1}
          variants={reveal}
        >
          <p>
            Pebble is a {MODEL.params}-parameter language model built from scratch on the Mamba-2
            architecture and trained on {TRAINING.dataset}. It reads and generates text in linear
            time with a constant memory state.
          </p>
        </motion.div>

        {/* ── 4-Column Ledger ──────────────────────────────────────── */}
        <motion.div
          className="ledger"
          initial="hidden"
          animate="visible"
          custom={2}
          variants={reveal}
        >
          <div className="ledger-cell">
            <span className="ledger-num">{MODEL.params}</span>
            <span className="mono-label">Parameters</span>
          </div>
          <div className="ledger-cell">
            <span className="ledger-num">{MODEL.layers}</span>
            <span className="mono-label">Mamba-2 Layers</span>
          </div>
          <div className="ledger-cell">
            <span className="ledger-num">{fmt(MODEL.vocab)}</span>
            <span className="mono-label">BPE Vocabulary</span>
          </div>
          <div className="ledger-cell">
            <span className="ledger-num">O(1)</span>
            <span className="mono-label">Memory / Token</span>
          </div>
        </motion.div>
      </section>

      {/* ── 01 · Specimen ──────────────────────────────────────────── */}
      <section className="spread" id="specimen">
        <motion.div
          className="spread-grid"
          initial="hidden"
          whileInView="visible"
          viewport={{ once: true, margin: "-80px" }}
          custom={0}
          variants={reveal}
        >
          <div className="spread-left">
            <span className="mono-label">01 — Output</span>
            <h2>Trained on stories, not noise.</h2>
            <p>
              Right-sizing Pebble to {MODEL.params} parameters and training on 2.1 million short
              stories lets a single GPU produce clean, grammatical English instead of fragmented
              tokens.
            </p>
          </div>

          <div className="ink-sheet">
            <div className="ink-sheet-head">
              <span>Sample · Step {fmt(SAMPLE.step)}</span>
              <span>val_loss {TRAINING.bestValLoss.toFixed(2)}</span>
            </div>
            <p className="ink-sheet-story">
              <span>{SAMPLE.prompt}</span>
              {SAMPLE.completion}
            </p>
          </div>
        </motion.div>
      </section>

      {/* ── 02 · Architecture (Index Rows, Zero Cards) ─────────────── */}
      <section className="spread" id="how">
        <motion.div
          initial="hidden"
          whileInView="visible"
          viewport={{ once: true, margin: "-80px" }}
          custom={0}
          variants={reveal}
        >
          <div className="index-header">
            <div>
              <span className="mono-label">02 — Architecture</span>
              <h2 style={{ marginTop: 12 }}>Why Mamba-2 over a Transformer.</h2>
            </div>
          </div>

          <div className="index-table">
            <div className="index-row">
              <span className="mono-label">01</span>
              <h3>Linear time</h3>
              <p>
                Transformers compare every new token against every earlier token. Pebble updates
                its state sequentially, so generation speed stays flat as text grows.
              </p>
            </div>
            <div className="index-row">
              <span className="mono-label">02</span>
              <h3>Constant memory</h3>
              <p>
                Context is compressed into a fixed-size state at each of the 12 layers — no
                growing KV-cache and no context-window cliff.
              </p>
            </div>
            <div className="index-row">
              <span className="mono-label">03</span>
              <h3>Written from scratch</h3>
              <p>
                Implemented end-to-end in plain PyTorch with a parallel chunked scan for training
                and an exact single-step recurrence for inference.
              </p>
            </div>
          </div>
        </motion.div>
      </section>

      {/* ── 03 · Specifications ────────────────────────────────────── */}
      <section className="spread" id="specs">
        <motion.div
          initial="hidden"
          whileInView="visible"
          viewport={{ once: true, margin: "-80px" }}
          custom={0}
          variants={reveal}
        >
          <span className="mono-label">03 — Specifications</span>
          <h2 style={{ marginTop: 12 }}>Model &amp; training ledger.</h2>

          <div className="spec-columns">
            <div>
              <div className="spec-col-head">
                <span className="mono-label" style={{ color: "var(--stone-950)" }}>
                  Model
                </span>
              </div>
              <ul className="spec-rows">
                <li>
                  <span>Architecture</span>
                  <span>Mamba-2 (SSD)</span>
                </li>
                <li>
                  <span>Parameters</span>
                  <span>24.04M (tied embeddings)</span>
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
                    {MODEL.heads} · N={MODEL.stateSize}
                  </span>
                </li>
                <li>
                  <span>Vocabulary</span>
                  <span>{fmt(MODEL.vocab)} BPE</span>
                </li>
              </ul>
            </div>

            <div>
              <div className="spec-col-head">
                <span className="mono-label" style={{ color: "var(--stone-950)" }}>
                  Training
                </span>
              </div>
              <ul className="spec-rows">
                <li>
                  <span>Corpus</span>
                  <span>{TRAINING.dataset} · 2.1M stories</span>
                </li>
                <li>
                  <span>Tokens packed</span>
                  <span>469M (uint16)</span>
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
              </ul>
            </div>
          </div>
        </motion.div>
      </section>
    </main>
  );
}
