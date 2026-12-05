"""
PEBBLE Text Generation.

Autoregressive sampling with temperature, top-k, top-p and repetition
penalty. Uses a parallel (chunked SSD) prefill of the prompt followed by
O(1)-per-token recurrent steps.

Prompts are encoded as `<bos> prompt` (never with a trailing `<eos>`), which
matches how training documents start.

Usage:
    python generate.py --checkpoint checkpoints/best.pt \
                       --prompt "Once upon a time, a little dog"
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

from pebble.model import PebbleLMHeadModel
from pebble.tokenizer import PebbleTokenizer
from pebble.utils import get_device, load_model_for_inference


def top_k_top_p_filter(logits: torch.Tensor, top_k: int = 50, top_p: float = 0.9) -> torch.Tensor:
    """Top-k and nucleus filtering on a 1-D logits vector (in place)."""
    if top_k > 0:
        top_k = min(top_k, logits.size(-1))
        kth = torch.topk(logits, top_k)[0][..., -1, None]
        logits[logits < kth] = float("-inf")
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        cum = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        remove = cum > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        logits[remove.scatter(-1, sorted_idx, remove)] = float("-inf")
    return logits


def apply_repetition_penalty(logits: torch.Tensor, generated_ids: list[int], penalty: float) -> torch.Tensor:
    if penalty == 1.0 or not generated_ids:
        return logits
    idx = torch.tensor(sorted(set(generated_ids)), device=logits.device)
    sel = logits[idx]
    logits[idx] = torch.where(sel > 0, sel / penalty, sel * penalty)
    return logits


@torch.no_grad()
def sample(
    model: PebbleLMHeadModel,
    tokenizer: PebbleTokenizer,
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.95,
    repetition_penalty: float = 1.1,
    seed: Optional[int] = None,
    device: Optional[torch.device] = None,
    stop_at_eos: bool = True,
) -> dict:
    """Generate a continuation. Returns {"text", "completion", "ids", "n_new"}."""
    device = device or next(model.parameters()).device
    was_training = model.training
    model.eval()
    gen = torch.Generator(device=device).manual_seed(seed) if seed is not None else None

    prompt_ids = tokenizer.encode_prompt(prompt)
    assert prompt_ids[-1] != tokenizer.eos_token_id, "prompt must not end with <eos>"
    ids = list(prompt_ids)

    cache = model.init_cache(batch_size=1, device=device)
    # Parallel prefill of the whole prompt (populates the recurrent state)
    out = model(torch.tensor([prompt_ids], dtype=torch.long, device=device), cache=cache)
    logits = out["logits"][0, -1].float()

    for _ in range(max_new_tokens):
        logits = apply_repetition_penalty(logits, ids[len(prompt_ids):], repetition_penalty)
        if temperature <= 0:
            next_id = int(torch.argmax(logits).item())
        else:
            logits = top_k_top_p_filter(logits / temperature, top_k=top_k, top_p=top_p)
            probs = F.softmax(logits, dim=-1)
            next_id = int(torch.multinomial(probs, 1, generator=gen).item())
        if stop_at_eos and next_id == tokenizer.eos_token_id:
            break
        ids.append(next_id)
        out = model(torch.tensor([[next_id]], dtype=torch.long, device=device), cache=cache)
        logits = out["logits"][0, -1].float()

    if was_training:
        model.train()
    completion_ids = ids[len(prompt_ids):]
    return {
        "text": tokenizer.decode(ids, skip_special_tokens=True),
        "completion": tokenizer.decode(completion_ids, skip_special_tokens=True),
        "ids": ids,
        "n_new": len(completion_ids),
    }


def generate(
    model: PebbleLMHeadModel,
    tokenizer: PebbleTokenizer,
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.95,
    repetition_penalty: float = 1.1,
    use_cache: bool = True,  # kept for API compatibility; generation is always cached
    device: Optional[torch.device] = None,
    seed: Optional[int] = None,
) -> str:
    """Backward-compatible wrapper returning prompt + completion text."""
    return sample(
        model, tokenizer, prompt, max_new_tokens=max_new_tokens, temperature=temperature,
        top_k=top_k, top_p=top_p, repetition_penalty=repetition_penalty, seed=seed, device=device,
    )["text"]


def main():
    parser = argparse.ArgumentParser(description="Generate text with Pebble.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--tokenizer", type=str, default=None,
                        help="Defaults to tokenizer.json next to the checkpoint.")
    parser.add_argument("--prompt", type=str, default="Once upon a time, a little dog")
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=40)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--repetition_penalty", type=float, default=1.1)
    parser.add_argument("--num_samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    device = get_device()
    model, config, ckpt = load_model_for_inference(args.checkpoint, device)
    tok_path = args.tokenizer or str(Path(args.checkpoint).parent / "tokenizer.json")
    tokenizer = PebbleTokenizer(tok_path)
    print(f"[Pebble] {model.count_parameters() / 1e6:.1f}M params, step {ckpt.get('step', '?')}, "
          f"vocab {tokenizer.vocab_size}")

    for i in range(args.num_samples):
        t0 = time.time()
        res = sample(model, tokenizer, args.prompt, args.max_new_tokens, args.temperature,
                     args.top_k, args.top_p, args.repetition_penalty,
                     seed=None if args.seed is None else args.seed + i, device=device)
        dt = time.time() - t0
        print(f"\n{'-' * 60}\n{res['text']}\n{'-' * 60}")
        print(f"{res['n_new']} tokens in {dt:.2f}s ({res['n_new'] / max(dt, 1e-9):.1f} tok/s)")


if __name__ == "__main__":
    main()
