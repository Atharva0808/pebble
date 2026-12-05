"""
PEBBLE Dataset (legacy shim).

The training pipeline now lives in `pebble.data` (TinyStories packing +
`PackedBatcher`). This module keeps a map-style `TextDataset` for flat
`.bin` files, with the label alignment FIXED:

    input_ids = chunk[:-1], targets = chunk[1:]   (model does not shift)
"""

import numpy as np
import torch
from torch.utils.data import Dataset

from .data import PackedBatcher, fixed_val_batches, prepare_tinystories  # noqa: F401


class TextDataset(Dataset):
    """Non-overlapping fixed-length chunks from a flat token file."""

    def __init__(self, data_path: str, seq_len: int = 512, dtype: str = "uint16"):
        self.seq_len = seq_len
        self.data = np.memmap(data_path, dtype=dtype, mode="r")
        self.n_chunks = (len(self.data) - 1) // seq_len

    def __len__(self) -> int:
        return self.n_chunks

    def __getitem__(self, idx: int) -> dict:
        start = idx * self.seq_len
        chunk = torch.from_numpy(self.data[start: start + self.seq_len + 1].astype(np.int64))
        return {"input_ids": chunk[:-1], "targets": chunk[1:]}
