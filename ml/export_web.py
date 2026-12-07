"""
PEBBLE Web Weights Exporter (`PEBW` q8 format).

Exports a trained Pebble Mamba-2 checkpoint (`best.pt`) and its
`tokenizer.json` into a compact, self-describing ~24 MB binary package
(`web/model/pebble-24m.q8` + `web/model/tokenizer.json`) that runs directly
inside the Next.js TypeScript inference engine (locally & on Vercel) with
zero external Python server required.

2-D weight matrices (`embedding` / tied `lm_head`, `in_proj`, `out_proj`) use
symmetric per-row Int8 quantization (`int8` + `float32` row scale); all 1-D
norms, biases, Conv1D kernels, and SSM parameters (`dt_bias`, `A_log`, `D`)
are stored in exact `float32`. All float32 buffers are 4-byte aligned for
zero-copy TypedArray views in JavaScript.

Usage:
    python ml/export_web.py --checkpoint ml/checkpoints/best.pt --out_dir web/model
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pebble.utils import load_model_for_inference


def quantize_per_row_int8(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize a 2-D float32 array (rows, cols) to symmetric per-row int8."""
    assert w.ndim == 2 and w.dtype == np.float32
    max_abs = np.max(np.abs(w), axis=1)
    scales = np.maximum(max_abs / 127.0, 1e-12).astype(np.float32)
    q = np.clip(np.rint(w / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


def export_web_package(checkpoint_path: str, tokenizer_path: str | None, out_dir: str):
    ckpt_file = Path(checkpoint_path)
    tok_file = Path(tokenizer_path) if tokenizer_path else (ckpt_file.parent / "tokenizer.json")
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")
    if not tok_file.exists():
        raise FileNotFoundError(f"Tokenizer not found: {tok_file}")

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    model, config, ckpt = load_model_for_inference(ckpt_file, device=torch.device("cpu"))
    sd = model.state_dict()

    chunks: list[bytes] = []
    offset = 0
    manifest: list[dict] = []

    def align4():
        nonlocal offset
        rem = offset % 4
        if rem:
            pad = 4 - rem
            chunks.append(b"\x00" * pad)
            offset += pad

    def add_f32(name: str, t: torch.Tensor):
        nonlocal offset
        align4()
        arr = np.ascontiguousarray(t.detach().cpu().float().numpy(), dtype="<f4")
        raw = arr.tobytes()
        manifest.append({
            "name": name,
            "dtype": "f32",
            "shape": list(arr.shape),
            "offset": offset,
            "bytes": len(raw),
        })
        chunks.append(raw)
        offset += len(raw)

    def add_q8(name: str, t: torch.Tensor):
        nonlocal offset
        arr = np.ascontiguousarray(t.detach().cpu().float().numpy(), dtype=np.float32)
        q, scales = quantize_per_row_int8(arr)
        align4()
        s_raw = np.ascontiguousarray(scales, dtype="<f4").tobytes()
        s_off = offset
        chunks.append(s_raw)
        offset += len(s_raw)

        q_raw = np.ascontiguousarray(q, dtype=np.int8).tobytes()
        q_off = offset
        chunks.append(q_raw)
        offset += len(q_raw)

        manifest.append({
            "name": name,
            "dtype": "q8",
            "shape": list(arr.shape),
            "s_offset": s_off,
            "s_bytes": len(s_raw),
            "q_offset": q_off,
            "q_bytes": len(q_raw),
        })

    # Shared embedding / tied LM head
    add_q8("embedding", sd["backbone.embedding.weight"])
    if not config.tie_embeddings:
        add_q8("lm_head", sd["lm_head.weight"])

    for i in range(config.n_layers):
        p = f"backbone.layers.{i}"
        add_f32(f"layers.{i}.norm", sd[f"{p}.norm.weight"])
        add_q8(f"layers.{i}.in_proj", sd[f"{p}.mamba.in_proj.weight"])
        add_f32(f"layers.{i}.conv_w", sd[f"{p}.mamba.conv1d.weight"].squeeze(1))
        add_f32(f"layers.{i}.conv_b", sd[f"{p}.mamba.conv1d.bias"])
        add_f32(f"layers.{i}.dt_bias", sd[f"{p}.mamba.dt_bias"])
        add_f32(f"layers.{i}.A_log", sd[f"{p}.mamba.A_log"])
        add_f32(f"layers.{i}.D", sd[f"{p}.mamba.D"])
        add_f32(f"layers.{i}.gated_norm", sd[f"{p}.mamba.norm.weight"])
        add_q8(f"layers.{i}.out_proj", sd[f"{p}.mamba.out_proj.weight"])

    add_f32("norm_f", sd["backbone.norm_f.weight"])

    header_obj = {
        "format": "pebble-web-q8-v1",
        "step": int(ckpt.get("step", 0)),
        "best_val_loss": float(ckpt.get("best_val_loss", 0.0)),
        "config": config.to_dict(),
        "tensors": manifest,
    }
    header_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    # Pad header so binary payload starts on a 4-byte boundary (8 + padded_header_len) % 4 == 0
    pad_len = (-len(header_bytes)) % 4
    if pad_len:
        header_bytes += b" " * pad_len

    out_weights = out_root / "pebble-24m.q8"
    with open(out_weights, "wb") as f:
        f.write(b"PEBW")
        f.write(struct.pack("<I", len(header_bytes)))
        f.write(header_bytes)
        for c in chunks:
            f.write(c)

    out_tok = out_root / "tokenizer.json"
    shutil.copy2(tok_file, out_tok)

    size_mb = out_weights.stat().st_size / (1024 * 1024)
    print(f"[Pebble] Exported web weights: {out_weights} ({size_mb:.2f} MB)")
    print(f"[Pebble] Copied tokenizer:     {out_tok} ({out_tok.stat().st_size / 1024:.1f} KB)")
    print(f"[Pebble] Step={header_obj['step']} | best_val_loss={header_obj['best_val_loss']:.4f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Export Pebble checkpoint for Next.js web inference.")
    p.add_argument("--checkpoint", type=str, default="ml/checkpoints/best.pt")
    p.add_argument("--tokenizer", type=str, default=None)
    p.add_argument("--out_dir", type=str, default="web/model")
    args = p.parse_args()

    export_web_package(args.checkpoint, args.tokenizer, args.out_dir)
