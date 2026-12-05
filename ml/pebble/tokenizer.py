"""
PEBBLE Tokenizer.

Trains and loads a byte-level BPE tokenizer (HuggingFace `tokenizers`).

Special tokens (fixed ids):
    0 <pad>   1 <bos>   2 <eos>   3 <unk>

Convention used everywhere in Pebble:
    * Training documents are encoded as   <bos> text <eos>
    * Prompts are encoded as              <bos> text          (NO trailing <eos>)
"""

from __future__ import annotations

from typing import Iterable, Optional

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]
PAD_ID, BOS_ID, EOS_ID, UNK_ID = 0, 1, 2, 3


def _new_bpe_tokenizer() -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)  # type: ignore[assignment]
    tok.decoder = decoders.ByteLevel()  # type: ignore[assignment]
    # No post-processor: BOS/EOS are added explicitly by callers so a prompt
    # can never accidentally end with <eos>.
    return tok


def _trainer(vocab_size: int, min_frequency: int) -> trainers.BpeTrainer:
    return trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )


def train_tokenizer_from_iterator(
    texts: Iterable[str | list[str]],
    vocab_size: int = 8192,
    save_path: str = "tokenizer.json",
    min_frequency: int = 2,
    length: Optional[int] = None,
) -> Tokenizer:
    """Train a byte-level BPE tokenizer from an in-memory iterator of strings."""
    tok = _new_bpe_tokenizer()
    tok.train_from_iterator(texts, trainer=_trainer(vocab_size, min_frequency), length=length)
    tok.save(save_path)
    print(f"[Pebble] Tokenizer saved to {save_path} (vocab_size={tok.get_vocab_size()})")
    return tok


def train_tokenizer(
    data_files: list[str],
    vocab_size: int = 8192,
    save_path: str = "tokenizer.json",
    min_frequency: int = 2,
) -> Tokenizer:
    """Train a byte-level BPE tokenizer from text files."""
    tok = _new_bpe_tokenizer()
    tok.train(files=data_files, trainer=_trainer(vocab_size, min_frequency))
    tok.save(save_path)
    print(f"[Pebble] Tokenizer saved to {save_path} (vocab_size={tok.get_vocab_size()})")
    return tok


class PebbleTokenizer:
    """Thin wrapper around a HuggingFace fast tokenizer."""

    def __init__(self, tokenizer_path: str):
        self.path = tokenizer_path
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        # Legacy tokenizers (32k) shipped a <bos> $A <eos> post-processor; disable it
        # so encode() is always "raw" and BOS/EOS placement is explicit.
        self.tokenizer.post_processor = processors.Sequence([])
        self.pad_token_id = PAD_ID
        self.bos_token_id = BOS_ID
        self.eos_token_id = EOS_ID

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()

    def encode(self, text: str, add_special_tokens: bool = False,
               max_length: Optional[int] = None) -> list[int]:
        """Encode text. With add_special_tokens=True you get <bos> ids <eos> (documents)."""
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        if add_special_tokens:
            ids = [self.bos_token_id] + ids + [self.eos_token_id]
        if max_length is not None:
            ids = ids[:max_length]
        return ids

    def encode_document(self, text: str) -> list[int]:
        """<bos> text <eos> — the format used for training data."""
        return self.encode(text, add_special_tokens=True)

    def encode_prompt(self, text: str) -> list[int]:
        """<bos> text — the format used for generation (never ends with <eos>)."""
        return [self.bos_token_id] + self.tokenizer.encode(text, add_special_tokens=False).ids

    def encode_batch_documents(self, texts: list[str]) -> list[list[int]]:
        encs = self.tokenizer.encode_batch(texts, add_special_tokens=False)
        return [[self.bos_token_id] + e.ids + [self.eos_token_id] for e in encs]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)
