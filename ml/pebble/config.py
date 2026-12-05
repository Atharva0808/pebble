"""
PEBBLE Configuration Module.

Defines the architecture hyperparameters for the Pebble Mamba-2 SLM.
The default configuration yields a ~24M parameter model sized to train
quickly on a single Colab L4 / A100 GPU and converge to coherent English
on TinyStories.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any


@dataclass
class PebbleConfig:
    """Configuration for the Pebble Mamba-2 language model."""

    # ── Core Architecture ──────────────────────────────────────────────
    d_model: int = 512
    n_layers: int = 12
    vocab_size: int = 8192

    # ── Mamba-2 (SSD) Parameters ───────────────────────────────────────
    d_state: int = 64           # SSM state dimension N (per head)
    d_conv: int = 4             # Depthwise causal conv kernel width
    expand: int = 2             # d_inner = expand * d_model
    headdim: int = 64           # P: channels per SSM head
    ngroups: int = 1            # Groups sharing B/C (like GQA for SSMs)
    chunk_size: int = 64        # Block length for the chunked SSD scan
    A_init_min: float = 1.0     # A ~ U[A_init_min, A_init_max] (A = -exp(A_log))
    A_init_max: float = 16.0
    dt_min: float = 1e-3        # Initial step-size range
    dt_max: float = 1e-1
    dt_init_floor: float = 1e-4

    # ── Regularization ─────────────────────────────────────────────────
    dropout: float = 0.0
    bias: bool = False

    # ── Normalization ──────────────────────────────────────────────────
    rms_norm_eps: float = 1e-5

    # ── Tokenizer & Special Tokens ─────────────────────────────────────
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2

    # ── Sequence ───────────────────────────────────────────────────────
    max_seq_len: int = 512      # Training context (inference is unbounded)
    tie_embeddings: bool = True

    # ── Initialization ─────────────────────────────────────────────────
    initializer_range: float = 0.02

    def __post_init__(self):
        if (self.expand * self.d_model) % self.headdim != 0:
            raise ValueError(
                f"expand*d_model ({self.expand * self.d_model}) must be divisible "
                f"by headdim ({self.headdim})"
            )
        if self.nheads % self.ngroups != 0:
            raise ValueError("nheads must be divisible by ngroups")

    # ── Derived dimensions (properties so they never go stale) ─────────
    @property
    def d_inner(self) -> int:
        return self.expand * self.d_model

    @property
    def nheads(self) -> int:
        return self.d_inner // self.headdim

    @property
    def conv_dim(self) -> int:
        """Channels passing through the causal conv: x, B and C."""
        return self.d_inner + 2 * self.ngroups * self.d_state

    @property
    def in_proj_dim(self) -> int:
        """in_proj output: z, x, B, C, dt."""
        return 2 * self.d_inner + 2 * self.ngroups * self.d_state + self.nheads

    # ── Serialization ──────────────────────────────────────────────────
    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PebbleConfig":
        """Build a config, silently ignoring unknown (legacy) keys."""
        fields = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in fields})

    @property
    def num_params_estimate(self) -> int:
        """Analytical parameter count (matches the model exactly)."""
        embed = self.vocab_size * self.d_model
        per_layer = (
            self.d_model                                    # pre-norm
            + self.d_model * self.in_proj_dim               # in_proj
            + (self.in_proj_dim if self.bias else 0)
            + self.conv_dim * self.d_conv + self.conv_dim   # conv1d (+bias)
            + 3 * self.nheads                               # A_log, D, dt_bias
            + self.d_inner                                  # gated RMSNorm
            + self.d_inner * self.d_model                   # out_proj
            + (self.d_model if self.bias else 0)
        )
        total = embed + per_layer * self.n_layers + self.d_model  # + final norm
        if not self.tie_embeddings:
            total += self.vocab_size * self.d_model
        return total
