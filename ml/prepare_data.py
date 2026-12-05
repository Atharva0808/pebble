"""
PEBBLE Data Preparation CLI (TinyStories).

Downloads `roneneldan/TinyStories`, trains an 8,192-token byte-level BPE
tokenizer (unless one is supplied), tokenizes every story as
`<bos> story <eos>`, and packs all tokens into uint16 memmaps:
  - <data_dir>/tokenizer.json
  - <data_dir>/train.bin
  - <data_dir>/val.bin
  - <data_dir>/meta.json

Usage:
    python prepare_data.py --data_dir data/tinystories
    python prepare_data.py --data_dir /content/drive/MyDrive/pebble/data
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pebble.data import prepare_tinystories


def main():
    p = argparse.ArgumentParser(description="Download, tokenize, and pack TinyStories for Pebble.")
    p.add_argument("--data_dir", type=str, default="data/tinystories",
                   help="Output directory for tokenizer.json, train.bin, val.bin.")
    p.add_argument("--tokenizer", type=str, default=None,
                   help="Optional existing tokenizer.json to reuse.")
    p.add_argument("--vocab_size", type=int, default=8192)
    p.add_argument("--num_proc", type=int, default=None,
                   help="Parallel worker processes (default: CPU count).")
    p.add_argument("--tokenizer_train_samples", type=int, default=300_000)
    p.add_argument("--max_train_stories", type=int, default=None,
                   help="Optional cap on training stories (None = full ~2.1M TinyStories).")
    p.add_argument("--dataset", type=str, default="roneneldan/TinyStories")
    args = p.parse_args()

    info = prepare_tinystories(
        data_dir=args.data_dir,
        tokenizer_path=args.tokenizer,
        vocab_size=args.vocab_size,
        num_proc=args.num_proc,
        tokenizer_train_samples=args.tokenizer_train_samples,
        max_train_stories=args.max_train_stories,
        dataset_name=args.dataset,
    )

    print("\n" + "=" * 60)
    print("  DATA PREPARATION COMPLETE")
    print("=" * 60)
    print(f"  Tokenizer: {info['tokenizer_path']} (vocab={info['vocab_size']})")
    print(f"  Train bin: {info['train_bin']} ({info['train_tokens']:,} tokens)")
    print(f"  Val bin:   {info['val_bin']} ({info['val_tokens']:,} tokens)")
    print("\n  Next:")
    print(f"    python train.py --preset a100 --data_dir {args.data_dir} --out_dir checkpoints/run1")
    print("=" * 60)


if __name__ == "__main__":
    main()
