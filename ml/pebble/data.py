"""
PEBBLE Data Pipeline (TinyStories).

1. `prepare_tinystories()` downloads `roneneldan/TinyStories`, trains an
   8k byte-level BPE (if needed), tokenizes every story in parallel as
   `<bos> story <eos>`, and packs all tokens into flat uint16 memmaps
   (`train.bin`, `val.bin`). Results are cached: re-running is free, so the
   data dir can live on Google Drive.

2. `PackedBatcher` samples random fixed-length windows from the packed
   stream (no padding, every token is a training token) and returns
   aligned `(x, y)` with `y[:, t] == x[:, t+1]` — the model does NOT shift.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import torch

from .tokenizer import BOS_ID, EOS_ID, PebbleTokenizer, train_tokenizer_from_iterator

TOKEN_DTYPE = np.uint16  # vocab must be < 65536

# Light normalization: TinyStories mixes curly and straight quotes/dashes.
_NORMALIZE = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2026": "...", "\u00a0": " ",
})


def clean_text(text: str) -> str:
    return text.translate(_NORMALIZE).strip()


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


# ── Worker-side tokenizer cache (used by datasets.map with num_proc) ──────────
_WORKER_TOK = {}


def _tokenize_batch(batch: dict, tokenizer_path: str) -> dict:
    tok = _WORKER_TOK.get(tokenizer_path)
    if tok is None:
        tok = _WORKER_TOK[tokenizer_path] = PebbleTokenizer(tokenizer_path)
    texts = [clean_text(t) for t in batch["text"]]
    texts = [t for t in texts if t]
    ids = tok.encode_batch_documents(texts)
    return {"ids": ids, "len": [len(x) for x in ids]}


def write_tokens_bin(chunks: Iterable[np.ndarray], total: int, path: str) -> int:
    """Stream token arrays into a flat uint16 memmap of known total length."""
    tmp = path + ".tmp"
    arr = np.memmap(tmp, dtype=TOKEN_DTYPE, mode="w+", shape=(total,))
    idx = 0
    for chunk in chunks:
        arr[idx: idx + len(chunk)] = chunk
        idx += len(chunk)
    assert idx == total, f"wrote {idx} tokens, expected {total}"
    arr.flush()
    mm = getattr(arr, "_mmap", None)
    if mm is not None:
        mm.close()
    del arr
    os.replace(tmp, path)
    return total


def prepare_tinystories(
    data_dir: str | Path,
    tokenizer_path: Optional[str] = None,
    vocab_size: int = 8192,
    num_proc: Optional[int] = None,
    tokenizer_train_samples: int = 300_000,
    max_train_stories: Optional[int] = None,
    dataset_name: str = "roneneldan/TinyStories",
) -> dict:
    """Download, tokenize and pack TinyStories. Returns a dict of paths + stats."""
    from datasets import load_dataset  # type: ignore[import-not-found]

    assert vocab_size < 2 ** 16, "uint16 packing requires vocab_size < 65536"
    data_root = Path(data_dir)
    data_root.mkdir(parents=True, exist_ok=True)
    tok_path = str(tokenizer_path or data_root / "tokenizer.json")
    train_bin, val_bin = str(data_root / "train.bin"), str(data_root / "val.bin")
    meta_path = data_root / "meta.json"

    if meta_path.exists() and all(os.path.exists(p) for p in (train_bin, val_bin, tok_path)):
        meta = json.loads(meta_path.read_text())
        if meta.get("tokenizer_sha") == _sha256(tok_path):
            print(f"[Pebble] Using cached dataset in {data_root} "
                  f"(train={meta['train_tokens']:,} tok, val={meta['val_tokens']:,} tok)")
            return {**meta, "train_bin": train_bin, "val_bin": val_bin, "tokenizer_path": tok_path}
        print("[Pebble] Tokenizer changed since data was packed - re-tokenizing.")

    num_proc = num_proc or max(1, (os.cpu_count() or 2))
    t0 = time.time()
    print(f"[Pebble] Loading {dataset_name} ...")
    ds = load_dataset(dataset_name)
    train_ds, val_ds = ds["train"], ds["validation"]
    if max_train_stories:
        train_ds = train_ds.select(range(min(max_train_stories, len(train_ds))))
    print(f"[Pebble] Stories: train={len(train_ds):,}  val={len(val_ds):,}")

    # ── Tokenizer ──────────────────────────────────────────────────────
    if not os.path.exists(tok_path):
        n = min(tokenizer_train_samples, len(train_ds))
        sample = train_ds.shuffle(seed=42).select(range(n))
        print(f"[Pebble] Training {vocab_size}-token BPE on {n:,} stories ...")

        def it():
            for i in range(0, n, 1000):
                yield [clean_text(t) for t in sample[i: i + 1000]["text"]]

        train_tokenizer_from_iterator(it(), vocab_size=vocab_size, save_path=tok_path, length=n)
    tok = PebbleTokenizer(tok_path)
    assert tok.tokenizer.token_to_id("<bos>") == BOS_ID and tok.tokenizer.token_to_id("<eos>") == EOS_ID
    if tok.vocab_size > vocab_size:
        raise ValueError(f"Tokenizer vocab {tok.vocab_size} > model vocab {vocab_size}")

    # ── Tokenize + pack ────────────────────────────────────────────────
    stats = {}
    for split, sds, out in (("train", train_ds, train_bin), ("val", val_ds, val_bin)):
        print(f"[Pebble] Tokenizing {split} with {num_proc} processes ...")
        tokd = sds.map(
            _tokenize_batch,
            fn_kwargs={"tokenizer_path": tok_path},
            batched=True,
            batch_size=1000,
            num_proc=num_proc if len(sds) > 50_000 else 1,
            remove_columns=sds.column_names,
            desc=f"tokenizing {split}",
        )
        total = int(np.sum(tokd["len"], dtype=np.int64))
        n_shards = max(1, min(1024, len(tokd) // 2000))

        def chunks():
            for i in range(n_shards):
                shard = tokd.shard(num_shards=n_shards, index=i, contiguous=True).with_format("numpy")
                yield np.concatenate(shard["ids"]).astype(TOKEN_DTYPE)

        write_tokens_bin(chunks(), total, out)
        stats[f"{split}_tokens"] = total
        stats[f"{split}_docs"] = len(tokd)
        print(f"[Pebble]   {split}: {total:,} tokens -> {out}")

    meta = {
        "dataset": dataset_name,
        "vocab_size": tok.vocab_size,
        "dtype": "uint16",
        "tokenizer_sha": _sha256(tok_path),
        **stats,
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"[Pebble] Data ready in {time.time() - t0:.0f}s")
    return {**meta, "train_bin": train_bin, "val_bin": val_bin, "tokenizer_path": tok_path}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Batching
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def load_tokens(bin_path: str) -> np.memmap:
    return np.memmap(bin_path, dtype=TOKEN_DTYPE, mode="r")


def _to_device(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    if device.type == "cuda":
        return t.pin_memory().to(device, non_blocking=True)
    return t.to(device)


class PackedBatcher:
    """Random-window sampler over a packed token stream.

    Each call returns (x, y) of shape (batch_size, seq_len) with
    y[:, t] == x[:, t + 1] in the underlying stream.
    """

    def __init__(self, bin_path: str, batch_size: int, seq_len: int,
                 device: torch.device | str = "cpu", seed: int = 0):
        self.data = load_tokens(bin_path)
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.device = torch.device(device)
        if len(self.data) < seq_len + 2:
            raise ValueError(f"{bin_path} has only {len(self.data)} tokens (< seq_len+2)")
        self.rng = np.random.default_rng(seed)

    @property
    def num_tokens(self) -> int:
        return len(self.data)

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        L = self.seq_len
        ix = self.rng.integers(0, len(self.data) - L - 1, size=self.batch_size)
        buf = np.stack([self.data[i: i + L + 1] for i in ix]).astype(np.int64)
        t = _to_device(torch.from_numpy(buf), self.device)
        return t[:, :-1], t[:, 1:]

    __next__ = next_batch

    def __iter__(self):
        return self

    def state_dict(self) -> dict:
        return {"rng": self.rng.bit_generator.state}

    def load_state_dict(self, state: dict):
        self.rng.bit_generator.state = state["rng"]

    def close(self):
        mm = getattr(self.data, "_mmap", None)
        if mm is not None:
            mm.close()


def fixed_val_batches(bin_path: str, n_batches: int, batch_size: int, seq_len: int) -> list:
    """Deterministic, evenly-spaced validation windows (CPU tensors)."""
    data = load_tokens(bin_path)
    try:
        n_windows = (len(data) - 1) // seq_len
        want = n_batches * batch_size
        stride = max(1, n_windows // max(want, 1))
        starts = [(i * stride % n_windows) * seq_len for i in range(min(want, n_windows))]
        batches = []
        for b in range(0, len(starts), batch_size):
            rows = [data[s: s + seq_len + 1] for s in starts[b: b + batch_size]]
            if len(rows) < batch_size:
                break
            t = torch.from_numpy(np.stack(rows).astype(np.int64))
            batches.append((t[:, :-1], t[:, 1:]))
        return batches
    finally:
        mm = getattr(data, "_mmap", None)
        if mm is not None:
            mm.close()
