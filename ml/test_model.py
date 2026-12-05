"""
PEBBLE CPU Sanity & Correctness Test Suite.

Checks:
  1. Default ~24M Mamba-2 architecture parameter count (20M-30M) and exact
     analytical estimate match.
  2. Full 24M forward + backward pass: output shapes, initial CE loss ~ ln(V),
     all gradients finite and non-zero, no NaN/Inf.
  3. Parallel chunked SSD vs O(1) recurrent step() equivalence (max diff < 1e-4),
     including mixed prefill + incremental stepping.
  4. Tokenizer & PackedBatcher alignment:
       - encode_prompt() starts with <bos> and NEVER ends with <eos>
       - encode_document() wraps with <bos> ... <eos>
       - PackedBatcher returns exact next-token targets (y[:, t] == x[:, t+1])
  5. Tiny overfit test (60 optimizer steps on 2 batches):
       - Loss drops cleanly from ~ln(V) toward 0 (< 0.1)
       - Greedy generation from "Once upon a time, a little dog" reproduces
         the exact memorized continuation, confirming zero double-shift or
         EOS-prompt bugs.

Usage:
    python test_model.py
"""

from __future__ import annotations

import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pebble.config import PebbleConfig
from pebble.data import PackedBatcher, TOKEN_DTYPE
from pebble.model import PebbleLMHeadModel
from pebble.tokenizer import BOS_ID, EOS_ID, PebbleTokenizer, train_tokenizer_from_iterator
from generate import sample


def test_config_and_full_fwd_bwd():
    print("\n[1/5] Default ~24M Mamba-2 config & full forward/backward pass...")
    torch.manual_seed(0)
    cfg = PebbleConfig()
    model = PebbleLMHeadModel(cfg)

    n_params = model.count_parameters()
    est = cfg.num_params_estimate
    print(f"  d_model={cfg.d_model}, n_layers={cfg.n_layers}, vocab={cfg.vocab_size}, "
          f"nheads={cfg.nheads}, d_state={cfg.d_state}, chunk_size={cfg.chunk_size}")
    print(f"  Parameters: {n_params:,} ({n_params / 1e6:.2f}M) | analytical est: {est:,}")

    assert 20_000_000 <= n_params <= 30_000_000, f"Param count {n_params} outside 20M-30M!"
    assert n_params == est, f"Param estimate mismatch: {est} != {n_params}"

    # Verify _no_weight_decay tags on SSM parameters
    no_wd_names = [n for n, p in model.named_parameters() if getattr(p, "_no_weight_decay", False)]
    assert len(no_wd_names) == cfg.n_layers * 3, f"Expected {cfg.n_layers * 3} SSM no-wd params, got {len(no_wd_names)}"

    # Forward + backward on a small batch of the FULL 24M model
    t0 = time.time()
    x = torch.randint(3, cfg.vocab_size, (2, 128))
    y = torch.randint(3, cfg.vocab_size, (2, 128))
    out = model(x, targets=y)
    logits, loss = out["logits"], out["loss"]
    expected_init_loss = math.log(cfg.vocab_size)
    print(f"  Logits shape: {tuple(logits.shape)} | init loss: {loss.item():.4f} (ln(V)={expected_init_loss:.4f})")

    assert logits.shape == (2, 128, cfg.vocab_size)
    assert torch.isfinite(logits).all(), "Non-finite logits!"
    assert abs(loss.item() - expected_init_loss) < 0.5, f"Unexpected init loss {loss.item():.4f}"

    loss.backward()
    bad_grads = [n for n, p in model.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    assert not bad_grads, f"Missing/non-finite grads: {bad_grads[:5]}"
    gnorm = nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
    assert math.isfinite(gnorm) and gnorm > 0.0
    print(f"  Backward OK | pre-clip grad_norm={gnorm:.4f} ({time.time() - t0:.2f}s)")


def test_parallel_vs_recurrent():
    print("\n[2/5] Parallel SSD vs O(1) recurrent step() equivalence...")
    torch.manual_seed(1)
    cfg = PebbleConfig(d_model=128, n_layers=3, vocab_size=512, d_state=32, headdim=32, chunk_size=32)
    model = PebbleLMHeadModel(cfg).eval()

    # Use non-multiple of chunk_size (e.g. 75) to exercise padding logic too
    x = torch.randint(0, cfg.vocab_size, (2, 75))
    with torch.no_grad():
        full = model(x)["logits"]

        # Pure step-by-step
        cache = model.init_cache(batch_size=2)
        stepped = torch.cat([model(x[:, t: t + 1], cache=cache)["logits"] for t in range(75)], dim=1)
        diff_step = (full - stepped).abs().max().item()

        # Parallel prefill (40 tokens) -> 20 single steps -> 15-token parallel continuation
        cache2 = model.init_cache(batch_size=2)
        p1 = model(x[:, :40], cache=cache2)["logits"]
        p2 = torch.cat([model(x[:, t: t + 1], cache=cache2)["logits"] for t in range(40, 60)], dim=1)
        p3 = model(x[:, 60:], cache=cache2)["logits"]
        diff_mix = (full - torch.cat([p1, p2, p3], dim=1)).abs().max().item()

    print(f"  max|parallel - step|:    {diff_step:.2e}")
    print(f"  max|parallel - prefill|: {diff_mix:.2e}")
    assert diff_step < 1e-4, f"step() diverged from parallel forward: {diff_step}"
    assert diff_mix < 1e-4, f"prefill+step diverged from parallel forward: {diff_mix}"


def test_tokenizer_and_batcher():
    print("\n[3/5] Tokenizer special-token placement & PackedBatcher alignment...")
    stories = [
        "Once upon a time, a little dog found a red ball in the garden.",
        "The dog ran home and showed the shiny red ball to his best friend.",
    ] * 20

    with tempfile.TemporaryDirectory() as tmp:
        tok_path = str(Path(tmp) / "tokenizer.json")
        train_tokenizer_from_iterator(stories, vocab_size=256, save_path=tok_path, min_frequency=1)
        tok = PebbleTokenizer(tok_path)

        doc_ids = tok.encode_document(stories[0])
        prompt_ids = tok.encode_prompt("Once upon a time, a little dog")
        raw_ids = tok.encode("Once upon a time, a little dog")

        assert doc_ids[0] == BOS_ID and doc_ids[-1] == EOS_ID, "Document must be <bos>...<eos>"
        assert prompt_ids[0] == BOS_ID and prompt_ids[-1] != EOS_ID, "Prompt must NOT end with <eos>!"
        assert raw_ids[0] != BOS_ID and raw_ids[-1] != EOS_ID, "Raw encode must not add special tokens"
        assert prompt_ids == [BOS_ID] + raw_ids

        # Pack into uint16 bin and verify exact shift-by-1 alignment (no double shift)
        stream = []
        for s in stories:
            stream.extend(tok.encode_document(s))
        bin_path = str(Path(tmp) / "train.bin")
        np.array(stream, dtype=TOKEN_DTYPE).tofile(bin_path)

        batcher = PackedBatcher(bin_path, batch_size=4, seq_len=32, device="cpu", seed=7)
        x, y = batcher.next_batch()
        batcher.close()
        assert x.shape == (4, 32) and y.shape == (4, 32)
        assert torch.equal(x[:, 1:], y[:, :-1]), "x and y are not shifted by exactly 1!"
        print("  encode_document=<bos>...<eos>, encode_prompt=<bos>..., PackedBatcher shift=1: OK")


def test_tiny_overfit_and_generation():
    print("\n[4/5] Tiny overfit test (60 steps on 2 batches) + exact-recall generation check...")
    torch.manual_seed(42)

    story_a = "Once upon a time, a little dog named Max loved to play fetch in the sunny park every morning."
    story_b = "One bright afternoon, a small gray kitten climbed up the tall oak tree to watch the blue birds."

    with tempfile.TemporaryDirectory() as tmp:
        tok_path = str(Path(tmp) / "tokenizer.json")
        train_tokenizer_from_iterator([story_a, story_b] * 10, vocab_size=256, save_path=tok_path, min_frequency=1)
        tok = PebbleTokenizer(tok_path)

        ids_a = tok.encode_document(story_a)
        ids_b = tok.encode_document(story_b)

        # Build two single-story batches (exact next-token alignment: x = ids[:-1], y = ids[1:])
        batches = [
            (torch.tensor([ids_a[:-1]], dtype=torch.long), torch.tensor([ids_a[1:]], dtype=torch.long)),
            (torch.tensor([ids_b[:-1]], dtype=torch.long), torch.tensor([ids_b[1:]], dtype=torch.long)),
        ]

        cfg = PebbleConfig(d_model=128, n_layers=2, vocab_size=tok.vocab_size,
                           d_state=16, headdim=32, chunk_size=32)
        model = PebbleLMHeadModel(cfg)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-3, betas=(0.9, 0.95), weight_decay=0.0)

        losses = []
        model.train()
        for step in range(1, 61):
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for x, y in batches:
                loss = model(x, targets=y)["loss"]
                (loss / len(batches)).backward()
                step_loss += loss.item() / len(batches)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(step_loss)
            if step in (1, 10, 20, 40, 60):
                print(f"    step {step:>2d}/60 | loss {step_loss:.4f}")

        assert losses[-1] < 0.05, f"Overfit failed: final loss {losses[-1]:.4f} (start {losses[0]:.4f})"

        # Greedy generation from prefix must reproduce story_a verbatim and stop at <eos>!
        # If there were a double-shift bug or trailing <eos> on prompt, this would fail completely.
        prompt = "Once upon a time, a little dog"
        res = sample(model, tok, prompt=prompt, max_new_tokens=64, temperature=0.0, repetition_penalty=1.0)
        print(f"  Prompt:   {prompt!r}")
        print(f"  Output:   {res['text']!r}")
        print(f"  Expected: {story_a!r}")
        assert res["text"] == story_a, (
            f"Generation did not reproduce memorized story!\n  got:      {res['text']!r}\n  expected: {story_a!r}"
        )
        print("  Exact verbatim recall & clean <eos> termination: OK")


def test_eos_shift_regression():
    print("\n[5/5] Explicit no-double-shift unit assertion...")
    # Construct logits where position t strongly predicts token t+1; targets[t] = t+1 must give ~0 loss.
    cfg = PebbleConfig(d_model=64, n_layers=1, vocab_size=32, d_state=16, headdim=32, chunk_size=16)
    model = PebbleLMHeadModel(cfg)
    x = torch.arange(0, 10).unsqueeze(0)
    y_aligned = torch.arange(1, 11).unsqueeze(0)
    out = model(x, targets=y_aligned)
    # Manually compute CE on ALL 10 positions (no slicing off position -1 / 0)
    manual = torch.nn.functional.cross_entropy(out["logits"].float().view(-1, 32), y_aligned.view(-1))
    diff = abs(out["loss"].item() - manual.item())
    assert diff < 1e-6, f"Model appears to be shifting internally! diff={diff}"
    print(f"  Model loss matches unshifted CE across all L positions (diff={diff:.2e}): OK")


if __name__ == "__main__":
    print("=" * 60)
    print("  PEBBLE Mamba-2 — Full CPU Sanity Test Suite")
    print("=" * 60)
    test_config_and_full_fwd_bwd()
    test_parallel_vs_recurrent()
    test_tokenizer_and_batcher()
    test_tiny_overfit_and_generation()
    test_eos_shift_regression()
    print("\n" + "=" * 60)
    print("  ALL 5 CHECKS PASSED")
    print("=" * 60)
