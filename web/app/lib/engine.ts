/**
 * Pure-TypeScript Mamba-2 (SSD) Recurrent Inference Engine for Pebble 24M.
 *
 * Loads the real trained checkpoint exported to `web/model/pebble-24m.q8`
 * (`PEBW` per-row Int8 + fp32 format) and executes exact O(1)-memory
 * Mamba-2 recurrent steps in Node.js / Bun / Vercel Serverless Functions —
 * zero native addons, zero external Python servers, 24/7 availability.
 */

import fs from "node:fs";
import path from "node:path";
import { EOS_ID, PebbleWebTokenizer, getWebTokenizer } from "./bpe";

interface TensorEntryF32 {
  name: string;
  dtype: "f32";
  shape: number[];
  offset: number;
  bytes: number;
}

interface TensorEntryQ8 {
  name: string;
  dtype: "q8";
  shape: number[];
  s_offset: number;
  s_bytes: number;
  q_offset: number;
  q_bytes: number;
}

type TensorEntry = TensorEntryF32 | TensorEntryQ8;

interface PebwHeader {
  format: string;
  step: number;
  best_val_loss: number;
  config: {
    d_model: number;
    n_layers: number;
    vocab_size: number;
    d_state: number;
    d_conv: number;
    expand: number;
    headdim: number;
    ngroups: number;
    rms_norm_eps: number;
    tie_embeddings: boolean;
  };
  tensors: TensorEntry[];
}

interface Q8Matrix {
  rows: number;
  cols: number;
  scales: Float32Array;
  q: Int8Array;
}

interface LayerWeights {
  norm: Float32Array;
  inProj: Q8Matrix;
  convW: Float32Array;
  convB: Float32Array;
  dtBias: Float32Array;
  negA: Float32Array; // precomputed -exp(A_log)
  D: Float32Array;
  gatedNorm: Float32Array;
  outProj: Q8Matrix;
}

export interface GenerateOptions {
  prompt: string;
  maxNewTokens?: number;
  temperature?: number;
  topK?: number;
  topP?: number;
  repetitionPenalty?: number;
  seed?: number;
  onToken?: (piece: string, tokenId: number) => void;
}

function matvecQ8(mat: Q8Matrix, vec: Float32Array, out: Float32Array): void {
  const { rows, cols, scales, q } = mat;
  const cols4 = cols & ~3;

  for (let r = 0; r < rows; r++) {
    const base = r * cols;
    let sum0 = 0;
    let sum1 = 0;
    let sum2 = 0;
    let sum3 = 0;
    let c = 0;
    for (; c < cols4; c += 4) {
      sum0 += q[base + c] * vec[c];
      sum1 += q[base + c + 1] * vec[c + 1];
      sum2 += q[base + c + 2] * vec[c + 2];
      sum3 += q[base + c + 3] * vec[c + 3];
    }
    let sum = sum0 + sum1 + sum2 + sum3;
    for (; c < cols; c++) {
      sum += q[base + c] * vec[c];
    }
    out[r] = sum * scales[r];
  }
}

function rmsNorm(x: Float32Array, weight: Float32Array, eps: number, out: Float32Array): void {
  const n = x.length;
  let ss = 0;
  for (let i = 0; i < n; i++) {
    const v = x[i];
    ss += v * v;
  }
  const invRms = 1.0 / Math.sqrt(ss / n + eps);
  for (let i = 0; i < n; i++) {
    out[i] = x[i] * invRms * weight[i];
  }
}

function rmsNormGated(
  y: Float32Array,
  z: Float32Array,
  weight: Float32Array,
  eps: number,
  out: Float32Array,
): void {
  const n = y.length;
  let ss = 0;
  for (let i = 0; i < n; i++) {
    const zi = z[i];
    const siluZ = zi / (1.0 + Math.exp(-zi));
    const g = y[i] * siluZ;
    out[i] = g;
    ss += g * g;
  }
  const invRms = 1.0 / Math.sqrt(ss / n + eps);
  for (let i = 0; i < n; i++) {
    out[i] = out[i] * invRms * weight[i];
  }
}

function makeRng(seed?: number): () => number {
  if (seed === undefined) return Math.random;
  let s = seed >>> 0 || 1;
  return () => {
    // Mulberry32 deterministic PRNG
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export class PebbleMamba2Engine {
  readonly stepCount: number;
  readonly bestValLoss: number;
  readonly dModel: number;
  readonly nLayers: number;
  readonly vocabSize: number;
  readonly dState: number;
  readonly dConv: number;
  readonly dInner: number;
  readonly headdim: number;
  readonly nheads: number;
  readonly ngroups: number;
  readonly convDim: number;
  readonly inProjDim: number;
  readonly eps: number;

  private readonly embedding: Q8Matrix;
  private readonly lmHead: Q8Matrix;
  private readonly layers: LayerWeights[];
  private readonly normF: Float32Array;

  constructor(fileBuf: Buffer) {
    if (fileBuf.subarray(0, 4).toString("ascii") !== "PEBW") {
      throw new Error("Invalid Pebble web weights file (missing PEBW magic).");
    }
    const headerLen = fileBuf.readUInt32LE(4);
    const headerJson = fileBuf.subarray(8, 8 + headerLen).toString("utf-8");
    const header = JSON.parse(headerJson) as PebwHeader;
    const payloadOffset = 8 + headerLen;

    // Copy payload into an aligned ArrayBuffer so Float32Array views are guaranteed 4-byte aligned
    const payloadLen = fileBuf.byteLength - payloadOffset;
    const ab = new ArrayBuffer(payloadLen);
    new Uint8Array(ab).set(
      new Uint8Array(fileBuf.buffer, fileBuf.byteOffset + payloadOffset, payloadLen),
    );

    const byName = new Map<string, TensorEntry>();
    for (const t of header.tensors) byName.set(t.name, t);

    const getF32 = (name: string): Float32Array => {
      const e = byName.get(name);
      if (!e || e.dtype !== "f32") throw new Error(`Missing f32 tensor: ${name}`);
      return new Float32Array(ab, e.offset, e.bytes / 4);
    };

    const getQ8 = (name: string): Q8Matrix => {
      const e = byName.get(name);
      if (!e || e.dtype !== "q8") throw new Error(`Missing q8 tensor: ${name}`);
      return {
        rows: e.shape[0],
        cols: e.shape[1],
        scales: new Float32Array(ab, e.s_offset, e.s_bytes / 4),
        q: new Int8Array(ab, e.q_offset, e.q_bytes),
      };
    };

    const cfg = header.config;
    this.stepCount = header.step;
    this.bestValLoss = header.best_val_loss;
    this.dModel = cfg.d_model;
    this.nLayers = cfg.n_layers;
    this.vocabSize = cfg.vocab_size;
    this.dState = cfg.d_state;
    this.dConv = cfg.d_conv;
    this.dInner = cfg.expand * cfg.d_model;
    this.headdim = cfg.headdim;
    this.nheads = this.dInner / cfg.headdim;
    this.ngroups = cfg.ngroups;
    this.convDim = this.dInner + 2 * this.ngroups * this.dState;
    this.inProjDim = 2 * this.dInner + 2 * this.ngroups * this.dState + this.nheads;
    this.eps = cfg.rms_norm_eps;

    this.embedding = getQ8("embedding");
    this.lmHead = cfg.tie_embeddings ? this.embedding : getQ8("lm_head");
    this.normF = getF32("norm_f");

    this.layers = [];
    for (let i = 0; i < this.nLayers; i++) {
      const aLog = getF32(`layers.${i}.A_log`);
      const negA = new Float32Array(aLog.length);
      for (let h = 0; h < aLog.length; h++) negA[h] = -Math.exp(aLog[h]);

      this.layers.push({
        norm: getF32(`layers.${i}.norm`),
        inProj: getQ8(`layers.${i}.in_proj`),
        convW: getF32(`layers.${i}.conv_w`),
        convB: getF32(`layers.${i}.conv_b`),
        dtBias: getF32(`layers.${i}.dt_bias`),
        negA,
        D: getF32(`layers.${i}.D`),
        gatedNorm: getF32(`layers.${i}.gated_norm`),
        outProj: getQ8(`layers.${i}.out_proj`),
      });
    }
  }

  /** Stream tokens one-by-one as a generator (supports instant HTTP streaming & early abort). */
  *generateTokens(
    tokenizer: PebbleWebTokenizer,
    opts: GenerateOptions,
  ): Generator<{ piece: string; tokenId: number; count: number }, { text: string; tokens: number }> {
    const maxNewTokens = opts.maxNewTokens ?? 120;
    const temperature = opts.temperature ?? 0.8;
    const topK = opts.topK ?? 40;
    const topP = opts.topP ?? 0.95;
    const repPenalty = opts.repetitionPenalty ?? 1.1;
    const rand = makeRng(opts.seed);

    const promptIds = tokenizer.encodePrompt(opts.prompt);
    const allIds = [...promptIds];

    const convStates: Float32Array[] = [];
    const ssmStates: Float32Array[] = [];
    for (let l = 0; l < this.nLayers; l++) {
      convStates.push(new Float32Array(this.convDim * this.dConv));
      ssmStates.push(new Float32Array(this.nheads * this.headdim * this.dState));
    }

    const x = new Float32Array(this.dModel);
    const xNorm = new Float32Array(this.dModel);
    const zxbcdt = new Float32Array(this.inProjDim);
    const zView = zxbcdt.subarray(0, this.dInner);
    const xBCAct = new Float32Array(this.convDim);
    const y = new Float32Array(this.dInner);
    const yNorm = new Float32Array(this.dInner);
    const layerOut = new Float32Array(this.dModel);
    const logits = new Float32Array(this.vocabSize);

    for (let t = 0; t < promptIds.length; t++) {
      const computeHead = t === promptIds.length - 1;
      this.stepToken(
        promptIds[t],
        convStates,
        ssmStates,
        x,
        xNorm,
        zxbcdt,
        zView,
        xBCAct,
        y,
        yNorm,
        layerOut,
        computeHead ? logits : null,
      );
    }

    let prevText = tokenizer.decode(allIds, true);
    let generated = 0;
    const endsWithLetter = /[a-zA-Z]$/.test(opts.prompt);

    for (let step = 0; step < maxNewTokens; step++) {
      // Prevent gluing a bare subword suffix onto a complete word at step 0 (e.g. "park" -> "parket")
      if (step === 0 && endsWithLetter) {
        for (let id = 0; id < this.vocabSize; id++) {
          if (tokenizer.isAlphaContinuationToken(id)) {
            logits[id] = -Infinity;
          }
        }
      }

      if (repPenalty !== 1.0 && allIds.length > promptIds.length) {
        const seen = new Set<number>();
        for (let i = promptIds.length; i < allIds.length; i++) seen.add(allIds[i]);
        for (const id of seen) {
          logits[id] = logits[id] > 0 ? logits[id] / repPenalty : logits[id] * repPenalty;
        }
      }

      const nextId = this.sampleNextToken(logits, temperature, topK, topP, rand);
      if (nextId === EOS_ID) break;

      allIds.push(nextId);
      generated += 1;

      const curText = tokenizer.decode(allIds, true);
      const delta = curText.slice(prevText.length);
      prevText = curText;

      if (opts.onToken && delta) opts.onToken(delta, nextId);
      yield { piece: delta, tokenId: nextId, count: generated };

      if (step < maxNewTokens - 1) {
        this.stepToken(
          nextId,
          convStates,
          ssmStates,
          x,
          xNorm,
          zxbcdt,
          zView,
          xBCAct,
          y,
          yNorm,
          layerOut,
          logits,
        );
      }
    }

    return {
      text: tokenizer.decode(allIds, true),
      tokens: generated,
    };
  }

  /** Run a full prompt + autoregressive generation pass synchronously. */
  generate(tokenizer: PebbleWebTokenizer, opts: GenerateOptions): { text: string; tokens: number } {
    const gen = this.generateTokens(tokenizer, opts);
    let next = gen.next();
    while (!next.done) {
      next = gen.next();
    }
    return next.value;
  }

  private stepToken(
    tokenId: number,
    convStates: Float32Array[],
    ssmStates: Float32Array[],
    x: Float32Array,
    xNorm: Float32Array,
    zxbcdt: Float32Array,
    zView: Float32Array,
    xBCAct: Float32Array,
    y: Float32Array,
    yNorm: Float32Array,
    layerOut: Float32Array,
    logitsOut: Float32Array | null,
  ): void {
    const dModel = this.dModel;
    const dInner = this.dInner;
    const dConv = this.dConv;
    const convDim = this.convDim;
    const dState = this.dState;
    const headdim = this.headdim;
    const nheads = this.nheads;
    const headsPerGroup = nheads / this.ngroups;

    // 1. Dequantize token embedding row
    const embScale = this.embedding.scales[tokenId];
    const embBase = tokenId * dModel;
    const embQ = this.embedding.q;
    for (let i = 0; i < dModel; i++) {
      x[i] = embQ[embBase + i] * embScale;
    }

    // 2. Mamba-2 residual layers
    for (let l = 0; l < this.nLayers; l++) {
      const lw = this.layers[l];
      const convState = convStates[l];
      const ssmState = ssmStates[l];

      rmsNorm(x, lw.norm, this.eps, xNorm);
      matvecQ8(lw.inProj, xNorm, zxbcdt);

      // Causal depthwise conv1d + SiLU over xBC = zxbcdt[dInner : dInner + convDim]
      const convW = lw.convW;
      const convB = lw.convB;
      for (let c = 0; c < convDim; c++) {
        const cBase = c * dConv;
        for (let k = 0; k < dConv - 1; k++) {
          convState[cBase + k] = convState[cBase + k + 1];
        }
        convState[cBase + dConv - 1] = zxbcdt[dInner + c];

        let acc = convB[c];
        for (let k = 0; k < dConv; k++) {
          acc += convState[cBase + k] * convW[cBase + k];
        }
        xBCAct[c] = acc / (1.0 + Math.exp(-acc));
      }

      // SSM state update per head
      const bOffset = dInner;
      const cOffset = dInner + this.ngroups * dState;
      const dtOffset = dInner + convDim;
      const dtBias = lw.dtBias;
      const negA = lw.negA;
      const D = lw.D;

      for (let h = 0; h < nheads; h++) {
        const rawDt = zxbcdt[dtOffset + h] + dtBias[h];
        const dt = rawDt > 20.0 ? rawDt : Math.log1p(Math.exp(rawDt));
        const dA = Math.exp(dt * negA[h]);
        const dVal = D[h];
        const g = Math.floor(h / headsPerGroup);
        const bBase = bOffset + g * dState;
        const cBase = cOffset + g * dState;
        const headChanBase = h * headdim;

        for (let p = 0; p < headdim; p++) {
          const chan = headChanBase + p;
          const xp = xBCAct[chan];
          const dtx = dt * xp;
          const sBase = chan * dState;
          let outAcc = 0.0;

          for (let n = 0; n < dState; n++) {
            const st = ssmState[sBase + n] * dA + dtx * xBCAct[bBase + n];
            ssmState[sBase + n] = st;
            outAcc += st * xBCAct[cBase + n];
          }
          y[chan] = outAcc + xp * dVal;
        }
      }

      rmsNormGated(y, zView, lw.gatedNorm, this.eps, yNorm);
      matvecQ8(lw.outProj, yNorm, layerOut);

      for (let i = 0; i < dModel; i++) {
        x[i] += layerOut[i];
      }
    }

    // 3. Final norm + LM head (skipped during prompt prefill until the final prompt token)
    if (logitsOut !== null) {
      rmsNorm(x, this.normF, this.eps, xNorm);
      matvecQ8(this.lmHead, xNorm, logitsOut);
    }
  }

  private sampleNextToken(
    logits: Float32Array,
    temperature: number,
    topK: number,
    topP: number,
    rand: () => number,
  ): number {
    const V = logits.length;
    if (temperature <= 0) {
      let bestId = 0;
      let bestVal = logits[0];
      for (let i = 1; i < V; i++) {
        if (logits[i] > bestVal) {
          bestVal = logits[i];
          bestId = i;
        }
      }
      return bestId;
    }

    const k = topK > 0 ? Math.min(topK, V) : V;
    // Partial sort / top-k candidate extraction
    const cands = new Array<{ id: number; logit: number }>(V);
    for (let i = 0; i < V; i++) {
      cands[i] = { id: i, logit: logits[i] / temperature };
    }
    cands.sort((a, b) => b.logit - a.logit);
    const pool = cands.slice(0, k);

    const maxLogit = pool[0].logit;
    let sumExp = 0;
    const probs = new Float64Array(pool.length);
    for (let i = 0; i < pool.length; i++) {
      const e = Math.exp(pool[i].logit - maxLogit);
      probs[i] = e;
      sumExp += e;
    }
    for (let i = 0; i < pool.length; i++) {
      probs[i] /= sumExp;
    }

    // Nucleus (top-p) cutoff
    let keep = pool.length;
    if (topP > 0 && topP < 1.0) {
      let cum = 0;
      for (let i = 0; i < pool.length; i++) {
        cum += probs[i];
        if (cum > topP) {
          keep = i + 1;
          break;
        }
      }
    }

    let keptSum = 0;
    for (let i = 0; i < keep; i++) keptSum += probs[i];

    const r = rand() * keptSum;
    let acc = 0;
    for (let i = 0; i < keep; i++) {
      acc += probs[i];
      if (r <= acc) return pool[i].id;
    }
    return pool[keep - 1].id;
  }
}

let _cachedEngine: PebbleMamba2Engine | null = null;

export function getWebEngine(): {
  engine: PebbleMamba2Engine;
  tokenizer: PebbleWebTokenizer;
} {
  if (!_cachedEngine) {
    const weightsPath = path.join(process.cwd(), "model", "pebble-24m.q8");
    const buf = fs.readFileSync(weightsPath);
    _cachedEngine = new PebbleMamba2Engine(buf);
  }
  return { engine: _cachedEngine, tokenizer: getWebTokenizer() };
}
