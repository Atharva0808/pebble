# Pebble

A **~24M-parameter** Small Language Model built from scratch in pure PyTorch on the **Mamba-2 (State Space Duality, SSD)** architecture.

Pebble bypasses the quadratic constraints of Transformers — delivering **parallel chunked matmul training**, **O(n) linear-time inference**, and an **O(1) constant-size recurrent state** during generation, with zero external Mamba/Triton dependencies.

## Technical Highlights

| Feature | Details |
|---|---|
| **Architecture** | True Mamba-2 (SSD): 12 layers, `d_model=512`, `expand=2`, 16 heads (`headdim=64`), `d_state=64`, `chunk_size=64` |
| **Parameters** | **24.04M** (weight-tied embedding + LM head) |
| **Vocabulary** | 8,192-token byte-level BPE trained on TinyStories (`<bos>` / `<eos>` doc boundaries) |
| **Inference** | Parallel prefill + O(1) recurrent `step()` — no KV-cache |
| **Training Precision** | `bfloat16` autocast (no GradScaler) with `fp32` SSD scan & RMSNorm |
| **Optimization** | Fused `AdamW(lr=5e-4, betas=(0.9, 0.95), wd=0.1)` + 5% linear warmup + cosine decay + `clip_grad_norm_(1.0)` |
| **Dataset** | `roneneldan/TinyStories` packed into flat `uint16` memory-mapped token streams (468.9M tokens) |
| **Trained Checkpoint** | **20,000 steps** (~655M tokens) · **`val_loss = 1.3537`** (`perplexity = 3.87`) |
| **Live Web Inference** | Pure-TypeScript Mamba-2 recurrent engine (`23.35 MB` per-row Int8 weights embedded in Next.js) |

## Architecture

Each of the 12 pre-norm residual layers implements the Mamba-2 (SSD) block:

```
Input → RMSNorm → In-Proj → split(z, xBC, dt)
                                  ↓
                   Causal Conv1D(xBC) → SiLU → split(x, B, C)
                                                  ↓
                              Chunked SSD Scan(x, dt, A, B, C) + D·x
                                                  ↓
                                  RMSNormGated(y, z) → Out-Proj → + Residual
```

### Key Engineering Details

- **Parallel Chunked SSD Scan (`ssd_chunked`):** Uses the block-decomposed State Space Duality algorithm (intra-chunk matmuls + inter-chunk state passing) evaluated in `fp32` inside `bfloat16` autocast.
- **Exact Recurrent Step (`step`):** Verified numerically identical to the parallel forward pass (`max diff < 1e-6`), enabling fast O(1)-memory autoregressive generation.
- **Clean Weight Decay Separation:** Weight decay is applied only to 2-D `Linear`/`Embedding` weights — explicitly excluding norms, biases, `Conv1d`, and SSM parameters (`A_log`, `D`, `dt_bias`).
- **Stability Guards:** Logs pre-clip gradient norms every `log_interval`, per-layer gradient diagnostics every `grad_log_interval`, skips updates on non-finite loss/grads, and rolls back to `last.pt` with halved LR after repeated failures.
- **Drive-Safe Checkpointing:** Atomic writes (`*.tmp` → `os.replace`) for `last.pt`, `best.pt`, and rotated `step_XXXXXX.pt` snapshots with full optimizer/scheduler/batcher/RNG state and `--resume auto`.

## Repository Structure

### `/ml` — Machine Learning Engine

| File | Purpose |
|---|---|
| `pebble/config.py` | `PebbleConfig` dataclass (~24M defaults + serialization) |
| `pebble/model.py` | Pure-PyTorch Mamba-2 (SSD) block, chunked scan, and O(1) recurrent `step()` |
| `pebble/tokenizer.py` | Byte-level BPE training & explicit `encode_document` / `encode_prompt` helpers |
| `pebble/data.py` | `roneneldan/TinyStories` downloader, parallel tokenizer, `uint16` packing & `PackedBatcher` |
| `pebble/utils.py` | Atomic checkpointing, self-describing model loader, system diagnostics |
| `prepare_data.py` | CLI to download, train 8k BPE, and pack TinyStories into `.bin` memmaps |
| `train.py` | Single Colab/local training script (`--preset a100`/`l4`, bf16, NaN guard, live sampling, `--smoke_test`) |
| `generate.py` | Cached autoregressive text generation CLI & `sample()` helper |
| `benchmark.py` | Evaluation suite (WikiText-103 perplexity, LAMBADA, HellaSwag) |
| `export_onnx.py` | PyTorch → ONNX conversion |
| `export_web.py` | Exports `best.pt` into a `23.35 MB` per-row Int8 package (`web/model/pebble-24m.q8`) for 24/7 Next.js inference |
| `server.py` | Optional local PyTorch HTTP inference server |
| `test_model.py` | CPU verification suite (fwd/bwd, parallel-vs-step equivalence, alignment, tiny overfit) |
| `notebooks/pebble_colab.ipynb` | Ready-to-run Google Colab L4 / A100 training notebook |

### `/web` — Frontend

- **Next.js** App Router with TypeScript & Framer Motion

## Getting Started

### Local Verification (CPU)

```bash
cd ml
pip install -r requirements.txt

# 1. Architecture, parallel-vs-recurrent equivalence, and overfit verification
python test_model.py

# 2. End-to-end training loop smoke test (synthetic data, NaN guard, resume, live sample)
python train.py --smoke_test
```

### Training on TinyStories (Colab L4 / A100 or Local GPU)

Open [`ml/notebooks/pebble_colab.ipynb`](ml/notebooks/pebble_colab.ipynb) in Google Colab, or run directly:

```bash
cd ml

# Step 1: Download TinyStories, train 8k BPE, and pack into uint16 memmaps
python prepare_data.py --data_dir data/tinystories

# Step 2: Train (~24M Mamba-2, bf16, ~655M tokens over 20k optimizer steps)
python train.py \
    --preset a100 \
    --data_dir data/tinystories \
    --out_dir checkpoints/run1 \
    --resume auto

# Step 3: Generate text from best validation checkpoint
python generate.py \
    --checkpoint checkpoints/run1/best.pt \
    --prompt "Once upon a time, a little dog"
```

Use `--preset l4` on an L4 GPU (batch 32 × grad_accum 2 = 32,768 tokens/step, identical effective batch to `--preset a100`).

### Web Interface

```bash
cd web
bun install
bun run dev
```

The interface will be available at `http://localhost:3000`.

## License

MIT
