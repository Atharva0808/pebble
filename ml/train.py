"""
PEBBLE Training Script (Colab L4 / A100 & Local).

Features:
  - Mixed precision in bfloat16 (`torch.amp.autocast('cuda', dtype=torch.bfloat16)`)
    with automatic fp32 fallback on non-bf16 GPUs/CPU (never fp16, no GradScaler).
  - Fused AdamW (betas=(0.9, 0.95), weight_decay=0.1) with proper decay groups
    (excludes biases, norms, conv1d, and SSM parameters A_log/D/dt_bias).
  - Linear Warmup (default 5% of steps) + Cosine Decay LR schedule (LambdaLR).
  - True optimizer-step counting (gradient accumulation is internal).
  - Gradient clipping (max_norm=1.0) + pre-clip grad norm logging + periodic
    per-layer grad norm diagnostics.
  - NaN / Inf loss & gradient detection: skips bad updates, logs offending
    layers, and rolls back to `last.pt` with halved LR after repeated failures.
  - Atomic Drive-safe checkpointing (`last.pt`, `best.pt`, optional `step_XXXX.pt`
    with rotation), `--resume auto`, and SIGTERM/SIGINT graceful save.
  - Live text generation sanity check every N steps from a fixed prompt.

Usage:
    # A100 preset on Google Colab (with Drive checkpointing & auto-resume)
    python train.py --preset a100 --data_dir /content/data \\
        --out_dir /content/drive/MyDrive/pebble/run1 --resume auto

    # L4 preset
    python train.py --preset l4 --data_dir /content/data \\
        --out_dir /content/drive/MyDrive/pebble/run1 --resume auto

    # Quick local CPU smoke test (synthetic data, no HF download)
    python train.py --smoke_test
"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import random
import shutil
import signal
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn

# Ensure sibling imports work whether invoked from repo root or ml/
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pebble.config import PebbleConfig
from pebble.data import PackedBatcher, TOKEN_DTYPE, fixed_val_batches, prepare_tinystories
from pebble.model import PebbleLMHeadModel
from pebble.tokenizer import PebbleTokenizer, train_tokenizer_from_iterator
from pebble.utils import (
    count_parameters,
    format_time,
    get_device,
    load_checkpoint,
    print_system_info,
    save_checkpoint,
    unwrap,
)
from generate import sample


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Presets & CLI
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

PRESETS = {
    "a100": dict(batch_size=64, grad_accum=1, seq_len=512, max_steps=20_000, lr=5e-4),
    "l4": dict(batch_size=32, grad_accum=2, seq_len=512, max_steps=20_000, lr=5e-4),
    "t4": dict(batch_size=16, grad_accum=4, seq_len=512, max_steps=20_000, lr=5e-4),
    "cpu": dict(batch_size=4, grad_accum=1, seq_len=128, max_steps=100, lr=5e-4),
}


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Pebble Mamba-2 SLM on TinyStories.")

    p.add_argument("--preset", choices=list(PRESETS.keys()), default=None,
                   help="Hardware preset (any explicit flag overrides it).")

    # Data & Output
    p.add_argument("--data_dir", type=str, default="data/tinystories",
                   help="Directory for tokenizer.json, train.bin, val.bin.")
    p.add_argument("--out_dir", type=str, default="checkpoints/run1",
                   help="Checkpoint & artifact directory (Google Drive friendly).")
    p.add_argument("--dataset", type=str, default="roneneldan/TinyStories")
    p.add_argument("--max_train_stories", type=int, default=None,
                   help="Optional cap on TinyStories train split size.")

    # Model architecture (~24M defaults)
    p.add_argument("--d_model", type=int, default=512)
    p.add_argument("--n_layers", type=int, default=12)
    p.add_argument("--vocab_size", type=int, default=8192)
    p.add_argument("--d_state", type=int, default=64)
    p.add_argument("--headdim", type=int, default=64)
    p.add_argument("--chunk_size", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--seq_len", type=int, default=None)

    # Optimization
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--grad_accum", type=int, default=None,
                   help="Micro-batches per optimizer step.")
    p.add_argument("--max_steps", type=int, default=None,
                   help="Total optimizer steps.")
    p.add_argument("--lr", type=float, default=None, help="Peak learning rate.")
    p.add_argument("--min_lr_ratio", type=float, default=0.1,
                   help="Final LR as a fraction of peak LR (default 0.1).")
    p.add_argument("--warmup_ratio", type=float, default=0.05,
                   help="Linear warmup fraction of max_steps (default 0.05 = 5%%).")
    p.add_argument("--warmup_steps", type=int, default=None,
                   help="Explicit warmup steps (overrides warmup_ratio).")
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--max_bad_steps", type=int, default=5,
                   help="Consecutive NaN/Inf steps before rolling back to last.pt.")

    # Precision / Performance
    p.add_argument("--precision", choices=["bf16", "fp32"], default="bf16",
                   help="bf16 on Ampere/Ada/Hopper CUDA; falls back to fp32 otherwise.")
    p.add_argument("--compile", action="store_true", help="Use torch.compile(model).")
    p.add_argument("--grad_checkpointing", action="store_true",
                   help="Enable activation checkpointing to save VRAM.")
    p.add_argument("--seed", type=int, default=42)

    # Logging, Eval, Checkpointing, Live Sampling
    p.add_argument("--log_interval", type=int, default=20)
    p.add_argument("--grad_log_interval", type=int, default=500,
                   help="Interval for detailed per-layer grad & weight norm report.")
    p.add_argument("--eval_interval", type=int, default=500)
    p.add_argument("--eval_batches", type=int, default=40)
    p.add_argument("--save_interval", type=int, default=500)
    p.add_argument("--keep_last_n", type=int, default=3,
                   help="How many step_XXXXXX.pt snapshots to retain (0 = only last.pt/best.pt).")
    p.add_argument("--sample_interval", type=int, default=500,
                   help="Steps between live text generation sanity checks (0 to disable).")
    p.add_argument("--sample_prompt", type=str, default="Once upon a time, a little dog")
    p.add_argument("--sample_tokens", type=int, default=100)
    p.add_argument("--sample_temperature", type=float, default=0.8)
    p.add_argument("--sample_top_k", type=int, default=40)

    # Resume & Tracking
    p.add_argument("--resume", type=str, default=None,
                   help="'auto' (resumes out_dir/last.pt if present) or explicit checkpoint path.")
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb_project", type=str, default="pebble-mamba2")
    p.add_argument("--wandb_run_name", type=str, default=None)

    # Local verification helper
    p.add_argument("--smoke_test", action="store_true",
                   help="Run a fast 30-step synthetic smoke test (tests training, NaN guard, resume, sampling).")

    args = p.parse_args(argv)

    # Fill unset fields from preset or sensible defaults
    defaults = PRESETS.get(args.preset or "l4", PRESETS["l4"])
    for k, v in defaults.items():
        if getattr(args, k) is None:
            setattr(args, k, v)

    if args.warmup_steps is None:
        args.warmup_steps = max(1, int(round(args.max_steps * args.warmup_ratio)))

    return args


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Optimizer, Schedule & Stability Helpers
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def build_optimizer(model: nn.Module, args: argparse.Namespace, device: torch.device) -> torch.optim.AdamW:
    """Build AdamW with clean weight-decay separation.

    Applies weight decay ONLY to 2-D weight matrices (Linear / Embedding)
    that are not flagged with `_no_weight_decay`. Excludes:
      - 1-D params (RMSNorm weights, biases)
      - Conv1d weights (3-D)
      - SSM parameters (A_log, D, dt_bias)
    """
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if getattr(param, "_no_weight_decay", False) or param.ndim != 2:
            no_decay.append(param)
        else:
            decay.append(param)

    groups = [
        {"params": decay, "weight_decay": args.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    n_decay = sum(p.numel() for p in decay)
    n_nodecay = sum(p.numel() for p in no_decay)
    print(f"[Pebble] AdamW params: decay={n_decay:,} | no_decay={n_nodecay:,}")

    use_fused = device.type == "cuda"
    return torch.optim.AdamW(
        groups,
        lr=args.lr,
        betas=(args.beta1, args.beta2),
        eps=1e-8,
        fused=use_fused,
    )


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    max_steps: int,
    min_lr_ratio: float = 0.1,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by cosine decay down to min_lr_ratio * peak_lr."""
    warmup_steps = max(1, min(warmup_steps, max_steps))

    def lr_lambda(step: int) -> float:
        # step is 0-indexed before first scheduler.step(); ramp smoothly from >0 to 1.0
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if step >= max_steps:
            return min_lr_ratio
        progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def make_autocast(device: torch.device, precision: str):
    """Return (autocast_context_factory, resolved_precision_label)."""
    if precision == "bf16" and device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return (lambda: torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)), "bfloat16"  # type: ignore[attr-defined]
        print("[Pebble] Warning: GPU does not support bfloat16 (e.g. T4). "
              "Falling back to float32 (never fp16) to avoid overflow.")
    elif precision == "bf16" and device.type != "cuda":
        print(f"[Pebble] Non-CUDA device ({device.type}); running in float32.")
    return contextlib.nullcontext, "float32"


def find_nonfinite_grads(model: nn.Module) -> list[str]:
    bad = []
    for name, p in model.named_parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():
            bad.append(name)
    return bad


def log_layer_diagnostics(model: nn.Module, step: int):
    """Print top-5 largest per-parameter gradient norms and weight norm range."""
    grad_norms = []
    weight_norms = []
    for name, p in unwrap(model).named_parameters():
        if not p.requires_grad:
            continue
        weight_norms.append((name, p.detach().float().norm().item()))
        if p.grad is not None:
            grad_norms.append((name, p.grad.detach().float().norm().item()))

    if not grad_norms:
        return
    grad_norms.sort(key=lambda kv: kv[1], reverse=True)
    top5 = ", ".join(f"{n}={v:.3f}" for n, v in grad_norms[:5])
    g_min_n, g_min_v = grad_norms[-1]
    w_max_n, w_max_v = max(weight_norms, key=lambda kv: kv[1])
    print(f"  [diag step {step}] top5 grad_norm: {top5} | min: {g_min_n}={g_min_v:.4f} | max_w: {w_max_n}={w_max_v:.2f}")


def capture_rng_state() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Optional[dict]):
    if not state:
        return
    try:
        if "python" in state:
            random.setstate(state["python"])
        if "numpy" in state:
            np.random.set_state(state["numpy"])
        if "torch" in state and isinstance(state["torch"], torch.Tensor):
            torch.set_rng_state(state["torch"].detach().to(device="cpu", dtype=torch.uint8))
        if "cuda" in state and torch.cuda.is_available():
            cuda_states = [
                s.detach().to(device="cpu", dtype=torch.uint8) for s in state["cuda"]
            ]
            if len(cuda_states) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(cuda_states)
    except Exception as e:
        print(f"[Pebble] Warning: could not restore RNG state ({e}); continuing.")


def rotate_step_checkpoints(out_dir: Path, keep_last_n: int):
    if keep_last_n <= 0:
        return
    snaps = sorted(out_dir.glob("step_*.pt"))
    for old in snaps[:-keep_last_n]:
        try:
            old.unlink()
        except OSError:
            pass


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Evaluation & Live Sanity Generation
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


@torch.no_grad()
def evaluate(model: nn.Module, val_batches: list, device: torch.device, autocast_ctx) -> float:
    model.eval()
    total = 0.0
    for x, y in val_batches:
        x = x.to(device, non_blocking=(device.type == "cuda"))
        y = y.to(device, non_blocking=(device.type == "cuda"))
        with autocast_ctx():
            loss = model(x, targets=y)["loss"]
        total += loss.float().item()
    model.train()
    return total / max(1, len(val_batches))


def run_live_sample(
    model: nn.Module,
    tokenizer: PebbleTokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    step: int,
    device: torch.device,
) -> str:
    res = sample(
        unwrap(model),  # type: ignore[arg-type]
        tokenizer,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=0.95,
        repetition_penalty=1.1,
        seed=1234,  # fixed seed so progress is directly comparable across steps
        device=device,
    )
    print(f"\n  {'─' * 58}")
    print(f"  [sample @ step {step}] prompt={prompt!r}")
    print(f"  {res['text']}")
    print(f"  {'─' * 58}\n")
    return res["text"]


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Main Training Loop
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def train(args: argparse.Namespace, inject_nan_at_step: Optional[int] = None) -> dict:
    print_system_info()
    device = get_device()

    # Auto-fit batch size if Colab falls back from L4/A100 to a <20GB GPU (e.g. 15GB T4)
    if device.type == "cuda":
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        if vram_gb < 20.0 and args.batch_size * args.seq_len > 8192:
            total_micro = args.batch_size * args.grad_accum
            new_bs = max(1, 8192 // args.seq_len)
            if total_micro % new_bs == 0:
                new_accum = total_micro // new_bs
                print(
                    f"[Pebble] GPU VRAM is {vram_gb:.1f} GB (<20 GB): auto-adjusting "
                    f"batch_size {args.batch_size}->{new_bs}, grad_accum {args.grad_accum}->{new_accum} "
                    f"(keeps exact {new_bs * new_accum * args.seq_len:,} tok/step)."
                )
                args.batch_size = new_bs
                args.grad_accum = new_accum

    # Deterministic seed + TF32 for fast fp32 matmuls (e.g. SSD scan) on Ampere+
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Data Preparation ───────────────────────────────────────────────
    data_dir = Path(args.data_dir)
    train_bin = data_dir / "train.bin"
    val_bin = data_dir / "val.bin"
    tok_path = data_dir / "tokenizer.json"

    if not (train_bin.exists() and val_bin.exists() and tok_path.exists()):
        info = prepare_tinystories(
            data_dir=str(data_dir),
            vocab_size=args.vocab_size,
            max_train_stories=args.max_train_stories,
            dataset_name=args.dataset,
        )
        train_bin = Path(info["train_bin"])
        val_bin = Path(info["val_bin"])
        tok_path = Path(info["tokenizer_path"])

    tokenizer = PebbleTokenizer(str(tok_path))
    # Always copy tokenizer into out_dir so checkpoints are self-contained
    out_tok = out_dir / "tokenizer.json"
    if not out_tok.exists():
        shutil.copy2(tok_path, out_tok)

    # ── Model ──────────────────────────────────────────────────────────
    config = PebbleConfig(
        d_model=args.d_model,
        n_layers=args.n_layers,
        vocab_size=tokenizer.vocab_size,
        d_state=args.d_state,
        headdim=args.headdim,
        chunk_size=args.chunk_size,
        dropout=args.dropout,
        max_seq_len=args.seq_len,
    )
    raw_model = PebbleLMHeadModel(config).to(device)
    if args.grad_checkpointing:
        raw_model.backbone.enable_gradient_checkpointing()
    model: nn.Module = raw_model

    param_info = count_parameters(model)
    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len

    # ── Precision, Optimizer, Schedule ─────────────────────────────────
    autocast_ctx, resolved_precision = make_autocast(device, args.precision)
    optimizer = build_optimizer(model, args, device)
    scheduler = build_scheduler(optimizer, args.warmup_steps, args.max_steps, args.min_lr_ratio)

    # ── Batchers ───────────────────────────────────────────────────────
    train_batcher = PackedBatcher(
        str(train_bin), batch_size=args.batch_size, seq_len=args.seq_len,
        device=device, seed=args.seed,
    )
    val_batches = fixed_val_batches(
        str(val_bin), n_batches=args.eval_batches, batch_size=args.batch_size, seq_len=args.seq_len,
    )

    # ── Resume ─────────────────────────────────────────────────────────
    step = 0
    best_val_loss = float("inf")
    resume_path: Optional[Path] = None
    if args.resume == "auto":
        cands = [p for p in (out_dir / "last.pt", out_dir / "best.pt") if p.exists()]
        if cands:
            # Pick whichever checkpoint has the highest step so progress is never lost
            best_cand = cands[0]
            best_step = -1
            for c in cands:
                try:
                    ck = load_checkpoint(c, map_location="cpu")
                    s = int(ck.get("step", -1))
                    if s > best_step:
                        best_step = s
                        best_cand = c
                except Exception:
                    pass
            resume_path = best_cand
    elif args.resume:
        resume_path = Path(args.resume)

    if resume_path is not None:
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        print(f"[Pebble] Resuming from {resume_path} ...")
        ckpt = load_checkpoint(resume_path, map_location="cpu")
        unwrap(model).load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "batcher_state" in ckpt:
            train_batcher.load_state_dict(ckpt["batcher_state"])
        restore_rng_state(ckpt.get("rng_state"))
        step = int(ckpt.get("step", 0))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        print(f"[Pebble] Resumed at step {step} (best_val_loss={best_val_loss:.4f})")
        del ckpt

    if args.compile:
        print("[Pebble] Compiling model with torch.compile ...")
        model = torch.compile(model)  # type: ignore[assignment]

    # ── Print Run Summary ──────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"  PEBBLE Mamba-2 Training ({param_info['total_millions']:.2f}M params)")
    print("=" * 60)
    print(f"  Arch:       d_model={config.d_model}, n_layers={config.n_layers}, "
          f"nheads={config.nheads}, d_state={config.d_state}, vocab={config.vocab_size}")
    print(f"  Precision:  {resolved_precision} (no GradScaler)")
    print(f"  Batch:      {args.batch_size} x {args.grad_accum} accum x {args.seq_len} seq "
          f"= {tokens_per_step:,} tok/step")
    print(f"  Schedule:   AdamW(lr={args.lr:.1e}, wd={args.weight_decay}, betas=({args.beta1},{args.beta2})) "
          f"warmup={args.warmup_steps}/{args.max_steps} steps")
    print(f"  Data:       train={train_batcher.num_tokens:,} tok | val={len(val_batches)} batches")
    print(f"  Out dir:    {out_dir}")
    print(f"  Start step: {step} / {args.max_steps}")
    print("=" * 60 + "\n")

    # ── Optional W&B ───────────────────────────────────────────────────
    wandb_mod: Any = None
    if args.wandb:
        import wandb  # type: ignore[import-not-found]
        wandb_mod = wandb
        wandb_mod.init(
            project=args.wandb_project,
            name=args.wandb_run_name or f"pebble-{param_info['total_millions']}M",
            config={**vars(args), "config": config.to_dict(), "params_M": param_info["total_millions"]},
            resume="allow",
        )

    # ── Graceful Shutdown (Colab / SIGTERM / Ctrl-C) ───────────────────
    stop_requested = False

    def _request_stop(signum, frame):
        nonlocal stop_requested
        print(f"\n[Pebble] Signal {signum} received — will save last.pt after current step.")
        stop_requested = True

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    prev_sigint = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGTERM, _request_stop)
    signal.signal(signal.SIGINT, _request_stop)

    def _save(filename: str, cur_step: int, cur_best: float):
        save_checkpoint(
            out_dir / filename,
            model=model,
            config=config,
            optimizer=optimizer,
            scheduler=scheduler,
            step=cur_step,
            best_val_loss=cur_best,
            extra={
                "args": vars(args),
                "batcher_state": train_batcher.state_dict(),
                "rng_state": capture_rng_state(),
            },
        )

    # ── Training Loop (1 iteration = 1 optimizer step) ─────────────────
    model.train()
    t0 = time.time()
    t_log = t0
    log_loss_acc = torch.zeros((), device=device, dtype=torch.float32)
    log_steps = 0
    bad_streak = 0
    rollbacks = 0
    nan_injected = False
    last_train_loss = float("nan")
    last_grad_norm = 0.0

    try:
        while step < args.max_steps and not stop_requested:
            optimizer.zero_grad(set_to_none=True)
            step_loss = torch.zeros((), device=device, dtype=torch.float32)

            for _ in range(args.grad_accum):
                x, y = train_batcher.next_batch()
                with autocast_ctx():
                    loss = model(x, targets=y)["loss"]
                scaled = loss / args.grad_accum
                scaled.backward()
                step_loss += loss.detach().float() / args.grad_accum

            # Test hook for verifying NaN/Inf recovery in smoke tests (fires once)
            if inject_nan_at_step is not None and not nan_injected and step + 1 == inject_nan_at_step:
                nan_injected = True
                step_loss = torch.tensor(float("nan"), device=device)

            # Single cheap host sync per optimizer step for stability check
            loss_val = step_loss.item()
            loss_ok = math.isfinite(loss_val)

            grad_norm_t = nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.max_grad_norm)
            grad_norm = float(grad_norm_t.item())
            grad_ok = math.isfinite(grad_norm)

            if not (loss_ok and grad_ok):
                bad_streak += 1
                bad_layers = find_nonfinite_grads(model)
                cur_lr = optimizer.param_groups[0]["lr"]
                print(
                    f"  [WARN step {step + 1}] Non-finite detected! "
                    f"loss={loss_val} grad_norm={grad_norm} lr={cur_lr:.2e} "
                    f"streak={bad_streak}/{args.max_bad_steps} "
                    f"bad_layers={bad_layers[:5]}"
                )
                optimizer.zero_grad(set_to_none=True)

                if bad_streak >= args.max_bad_steps:
                    last_ckpt = out_dir / "last.pt"
                    if last_ckpt.exists() and rollbacks < 2:
                        rollbacks += 1
                        bad_streak = 0
                        print(f"  [RECOVERY #{rollbacks}] Reloading {last_ckpt} and halving LR ...")
                        ckpt = load_checkpoint(last_ckpt, map_location="cpu")
                        unwrap(model).load_state_dict(ckpt["model_state_dict"])
                        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
                        step = int(ckpt.get("step", step))
                        for pg in optimizer.param_groups:
                            pg["lr"] *= 0.5
                        scheduler.base_lrs = [b * 0.5 for b in scheduler.base_lrs]
                        del ckpt
                        continue
                    raise RuntimeError(
                        f"Training aborted: {bad_streak} consecutive non-finite steps "
                        f"(step={step + 1}, loss={loss_val}, grad_norm={grad_norm}, "
                        f"bad_layers={bad_layers[:10]})."
                    )
                continue

            # Valid update
            bad_streak = 0
            cur_lr = optimizer.param_groups[0]["lr"]
            if args.grad_log_interval > 0 and (step + 1) % args.grad_log_interval == 0:
                log_layer_diagnostics(model, step + 1)

            optimizer.step()
            scheduler.step()
            step += 1

            log_loss_acc += step_loss
            log_steps += 1
            last_train_loss = loss_val
            last_grad_norm = grad_norm

            # ── Logging ────────────────────────────────────────────────
            if step % args.log_interval == 0 or step == 1:
                now = time.time()
                dt = max(now - t_log, 1e-6)
                avg_loss = (log_loss_acc / max(log_steps, 1)).item()
                tok_s = (log_steps * tokens_per_step) / dt
                print(
                    f"  step {step:>6d}/{args.max_steps} | "
                    f"loss {avg_loss:.4f} | "
                    f"lr {cur_lr:.2e} | "
                    f"gnorm {grad_norm:.3f} | "
                    f"tok/s {tok_s:>8.0f} | "
                    f"elapsed {format_time(now - t0)}"
                )
                if wandb_mod is not None:
                    wandb_mod.log({
                        "train/loss": avg_loss,
                        "train/lr": cur_lr,
                        "train/grad_norm": grad_norm,
                        "train/tokens_per_sec": tok_s,
                        "train/tokens": step * tokens_per_step,
                    }, step=step)
                log_loss_acc.zero_()
                log_steps = 0
                t_log = now

            # ── Validation + Best Checkpoint ───────────────────────────
            if val_batches and args.eval_interval > 0 and step % args.eval_interval == 0:
                val_loss = evaluate(model, val_batches, device, autocast_ctx)
                ppl = math.exp(min(val_loss, 20.0))
                marker = ""
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    _save("best.pt", step, best_val_loss)
                    marker = "  ★ new best (saved best.pt)"
                print(f"  [eval step {step:>6d}] val_loss {val_loss:.4f} | ppl {ppl:.2f}{marker}")
                if wandb_mod is not None:
                    wandb_mod.log({"val/loss": val_loss, "val/ppl": ppl}, step=step)

            # ── Live Sanity Sample ─────────────────────────────────────
            if args.sample_interval > 0 and step % args.sample_interval == 0:
                text = run_live_sample(
                    model, tokenizer, args.sample_prompt, args.sample_tokens,
                    args.sample_temperature, args.sample_top_k, step, device,
                )
                if wandb_mod is not None:
                    wandb_mod.log({"samples/text": wandb_mod.Html(f"<pre>{text}</pre>")}, step=step)

            # ── Periodic Checkpointing ─────────────────────────────────
            if args.save_interval > 0 and step % args.save_interval == 0:
                _save("last.pt", step, best_val_loss)
                if args.keep_last_n > 0:
                    _save(f"step_{step:06d}.pt", step, best_val_loss)
                    rotate_step_checkpoints(out_dir, args.keep_last_n)
                print(f"  [ckpt step {step:>6d}] saved last.pt to {out_dir}")

        # ── Final Save ─────────────────────────────────────────────────
        _save("last.pt", step, best_val_loss)
        print(f"\n[Pebble] Saved final checkpoint: {out_dir / 'last.pt'} "
              f"(step={step}, best_val={best_val_loss:.4f}, time={format_time(time.time() - t0)})")
    finally:
        train_batcher.close()
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)
        if wandb_mod is not None:
            wandb_mod.finish()

    return {
        "step": step,
        "last_train_loss": last_train_loss,
        "last_grad_norm": last_grad_norm,
        "best_val_loss": best_val_loss,
        "out_dir": str(out_dir),
    }


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Self-Contained CPU Smoke Test
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def run_smoke_test():
    """End-to-end check on synthetic data (no HF download required).

    Verifies:
      1. bf16 -> fp32 fallback on CPU (no GradScaler).
      2. Optimizer step counting + Warmup/Cosine LR + gradient clipping.
      3. NaN injection guard (skips bad step cleanly without corrupting weights).
      4. Atomic checkpoint saving (`last.pt`, `best.pt`) and `--resume auto`.
      5. Live text generation sanity sample.
    """
    print("\n" + "=" * 60)
    print("  PEBBLE — End-to-End Smoke Test (CPU / Synthetic Data)")
    print("=" * 60)
    stories = [
        "Once upon a time, a little dog named Spot liked to run in the green park.",
        "One sunny day, Lily found a shiny red ball under the big oak tree.",
        "The small cat jumped onto the warm bed and took a long happy nap.",
        "Ben and Mia built a tall sand castle near the blue ocean waves.",
    ] * 80

    with tempfile.TemporaryDirectory(prefix="pebble_smoke_") as tmp:
        data_dir = Path(tmp) / "data"
        out_dir = Path(tmp) / "ckpt"
        data_dir.mkdir()
        tok_path = str(data_dir / "tokenizer.json")
        train_tokenizer_from_iterator(stories, vocab_size=512, save_path=tok_path, min_frequency=1)
        tok = PebbleTokenizer(tok_path)

        all_ids = []
        for s in stories:
            all_ids.extend(tok.encode_document(s))
        arr = np.array(all_ids, dtype=TOKEN_DTYPE)
        arr.tofile(data_dir / "train.bin")
        arr[: max(2048, len(arr) // 5)].tofile(data_dir / "val.bin")

        common = [
            "--data_dir", str(data_dir),
            "--out_dir", str(out_dir),
            "--d_model", "64", "--n_layers", "2", "--vocab_size", str(tok.vocab_size),
            "--d_state", "16", "--headdim", "32", "--chunk_size", "32",
            "--seq_len", "64", "--batch_size", "4", "--grad_accum", "2",
            "--lr", "3e-3", "--warmup_steps", "4",
            "--log_interval", "5", "--grad_log_interval", "10",
            "--eval_interval", "10", "--eval_batches", "2",
            "--save_interval", "10", "--sample_interval", "15",
            "--sample_tokens", "24",
        ]

        # Run 1: steps 1..15 with an injected NaN at step 7
        args1 = parse_args(common + ["--max_steps", "15"])
        res1 = train(args1, inject_nan_at_step=7)
        assert res1["step"] == 15, f"Expected step 15, got {res1['step']}"
        assert (out_dir / "last.pt").exists() and (out_dir / "best.pt").exists()
        assert math.isfinite(res1["last_train_loss"]), "Loss became non-finite!"

        # Run 2: resume auto from step 15 -> 25
        args2 = parse_args(common + ["--max_steps", "25", "--resume", "auto"])
        res2 = train(args2)
        assert res2["step"] == 25, f"Expected resumed step 25, got {res2['step']}"
        assert res2["last_train_loss"] < res1["last_train_loss"] + 0.5, "Loss did not stay healthy after resume"

    print("\n[Pebble] Smoke test PASSED (train, NaN guard, eval, best/last ckpt, resume, live sample).")


def main():
    args = parse_args()
    if args.smoke_test:
        run_smoke_test()
    else:
        train(args)


if __name__ == "__main__":
    main()
