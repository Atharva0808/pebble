"""
PEBBLE Model Architecture.

A from-scratch, pure-PyTorch implementation of the **Mamba-2** block
(State Space Duality, "SSD"; Dao & Gu, 2024):

  - Single fused input projection  →  [z | x | B | C | dt]
  - Depthwise causal Conv1D over [x | B | C]
  - Multi-head selective SSM with a *scalar* decay A per head
  - Chunked SSD scan: intra-chunk attention-like matmuls + inter-chunk
    state passing. Fully parallel over the sequence (no Python time loop),
    and evaluated in fp32 for numerical stability under bf16 autocast.
  - O(1)-memory recurrent `step()` for autoregressive generation.
  - Gated RMSNorm before the output projection.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from .config import PebbleConfig


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Normalization
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class RMSNorm(nn.Module):
    """Root Mean Square LayerNorm, computed in fp32 for stability."""

    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)


class RMSNormGated(nn.Module):
    """Mamba-2 gated norm: RMSNorm(y * SiLU(z)) * weight (fp32 internally)."""

    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        y = y.float() * F.silu(z.float())
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        return y * self.weight.float()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SSD: Chunked State-Space Duality scan
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def segsum(x: torch.Tensor) -> torch.Tensor:
    """Stable segment sum.

    For x of shape (..., T) returns (..., T, T) with
        out[..., i, j] = sum_{k=j+1}^{i} x[..., k]   for i >= j
                       = -inf                         for i <  j
    so that exp(segsum(log_a)) is the lower-triangular cumulative decay matrix.
    """
    T = x.size(-1)
    x = x.unsqueeze(-1).expand(*x.shape, T)  # [..., i, j] = x[..., i]
    strict = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=-1)
    x = x.masked_fill(~strict, 0.0)
    x_segsum = torch.cumsum(x, dim=-2)
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=0)
    return x_segsum.masked_fill(~causal, float("-inf"))


def ssd_chunked(
    X: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    initial_states: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked SSD scan (the "ssd_minimal" algorithm from the Mamba-2 paper).

    Computes the selective SSM recurrence
        h_t = exp(A_t) * h_{t-1} + B_t ⊗ X_t
        y_t = C_t · h_t
    for every head in parallel using matmuls.

    Args:
        X: (b, l, h, p)  input, already multiplied by dt.
        A: (b, l, h)     log-decay, already multiplied by dt (A*dt, negative).
        B: (b, l, h, n)
        C: (b, l, h, n)
        chunk_size: block length; l is zero-padded to a multiple of it.
        initial_states: optional (b, h, p, n) starting state.

    Returns:
        Y: (b, l, h, p) and final_state: (b, h, p, n).
    """
    b, l, h, p = X.shape
    n = B.shape[-1]

    pad = (-l) % chunk_size
    if pad:
        # Zero padding is exact: A=0 → decay 1 (state passes through), B=X=0 → no input.
        X = F.pad(X, (0, 0, 0, 0, 0, pad))
        A = F.pad(A, (0, 0, 0, pad))
        B = F.pad(B, (0, 0, 0, 0, 0, pad))
        C = F.pad(C, (0, 0, 0, 0, 0, pad))
    T = X.shape[1]
    c = T // chunk_size

    X = X.reshape(b, c, chunk_size, h, p)
    B = B.reshape(b, c, chunk_size, h, n)
    C = C.reshape(b, c, chunk_size, h, n)
    A = A.reshape(b, c, chunk_size, h).permute(0, 3, 1, 2)  # (b, h, c, l)
    A_cumsum = torch.cumsum(A, dim=-1)                      # (b, h, c, l)

    # 1) Intra-chunk outputs (quadratic "attention" form inside each block)
    Lmat = torch.exp(segsum(A))                              # (b, h, c, l, s)
    CB = torch.einsum("bclhn,bcshn->bchls", C, B)            # (b, c, h, l, s)
    Y_diag = torch.einsum("bchls,bcshp->bclhp", CB * Lmat.permute(0, 2, 1, 3, 4), X)

    # 2) State at the end of each chunk (from that chunk's inputs only)
    decay_states = torch.exp(A_cumsum[..., -1:] - A_cumsum)  # (b, h, c, l)
    Xd = X * decay_states.permute(0, 2, 3, 1).unsqueeze(-1)  # (b, c, l, h, p)
    states = torch.einsum("bclhn,bclhp->bchpn", B, Xd)       # (b, c, h, p, n)

    # 3) Inter-chunk recurrence on the chunk states
    if initial_states is None:
        initial_states = torch.zeros_like(states[:, :1])
    else:
        initial_states = initial_states.unsqueeze(1).to(states.dtype)
    states = torch.cat([initial_states, states], dim=1)      # (b, c+1, h, p, n)
    decay_chunk = torch.exp(segsum(F.pad(A_cumsum[..., -1], (1, 0))))  # (b, h, c+1, c+1)
    new_states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)
    states, final_state = new_states[:, :-1], new_states[:, -1]

    # 4) Contribution of carried-in states to each position's output
    state_decay_out = torch.exp(A_cumsum).permute(0, 2, 3, 1).unsqueeze(-1)  # (b, c, l, h, 1)
    Y_off = torch.einsum("bclhn,bchpn->bclhp", C, states) * state_decay_out

    Y = (Y_diag + Y_off).reshape(b, T, h, p)[:, :l]
    return Y, final_state


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Mamba-2 Block
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class Mamba2Block(nn.Module):
    """A single Mamba-2 mixer.

        u ─→ in_proj ─→ [z | xBC | dt]
                xBC ─→ causal conv1d ─→ SiLU ─→ [x | B | C]
                (x, dt, B, C) ─→ SSD scan (+ D skip) ─→ y
                RMSNormGated(y, z) ─→ out_proj ─→ output
    """

    def __init__(self, config: PebbleConfig, layer_idx: int = 0):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        cfg = config

        self.in_proj = nn.Linear(cfg.d_model, cfg.in_proj_dim, bias=cfg.bias)
        self.conv1d = nn.Conv1d(
            cfg.conv_dim, cfg.conv_dim,
            kernel_size=cfg.d_conv, groups=cfg.conv_dim, bias=True,
            padding=0,  # causal padding is applied manually
        )

        # dt bias: softplus^{-1} of dt ~ LogUniform[dt_min, dt_max]
        dt = torch.exp(
            torch.rand(cfg.nheads) * (math.log(cfg.dt_max) - math.log(cfg.dt_min))
            + math.log(cfg.dt_min)
        ).clamp(min=cfg.dt_init_floor)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))

        # Scalar decay per head, stored in log-space: A = -exp(A_log)
        A = torch.empty(cfg.nheads).uniform_(cfg.A_init_min, cfg.A_init_max)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(cfg.nheads))
        for p in (self.dt_bias, self.A_log, self.D):
            setattr(p, "_no_weight_decay", True)

        self.norm = RMSNormGated(cfg.d_inner, eps=cfg.rms_norm_eps)
        self.out_proj = nn.Linear(cfg.d_inner, cfg.d_model, bias=cfg.bias)
        setattr(self.out_proj, "_is_residual", True)  # scaled init (GPT-2)

    # ── helpers ────────────────────────────────────────────────────────
    def _split_xbc(self, xBC: torch.Tensor):
        cfg = self.config
        gn = cfg.ngroups * cfg.d_state
        return torch.split(xBC, [cfg.d_inner, gn, gn], dim=-1)

    def _expand_groups(self, t: torch.Tensor, head_dim: int) -> torch.Tensor:
        """(…, G, N) → (…, H, N) by repeating each group over its heads."""
        rep = self.config.nheads // self.config.ngroups
        return t if rep == 1 else t.repeat_interleave(rep, dim=head_dim)

    # ── parallel (training / prefill) path ─────────────────────────────
    def forward(self, u: torch.Tensor, cache: Optional[dict] = None) -> torch.Tensor:
        """
        Args:
            u: (batch, seq_len, d_model)
            cache: optional {"conv_state", "ssm_state"}; if given it is used as
                the initial state and updated in place (prefill / step).
        """
        if cache is not None and u.shape[1] == 1:
            return self.step(u, cache)

        cfg = self.config
        bsz, L, _ = u.shape

        zxbcdt = self.in_proj(u)
        z, xBC, dt = torch.split(zxbcdt, [cfg.d_inner, cfg.conv_dim, cfg.nheads], dim=-1)

        # Causal depthwise conv; left context = zeros or the cached last inputs
        xBC_t = xBC.transpose(1, 2)  # (b, conv_dim, L)
        if cache is not None:
            prev = cache["conv_state"][:, :, 1:].to(xBC_t.dtype)
        else:
            prev = xBC_t.new_zeros(bsz, cfg.conv_dim, cfg.d_conv - 1)
        xin = torch.cat([prev, xBC_t], dim=-1)
        if cache is not None:
            cache["conv_state"] = xin[:, :, -cfg.d_conv:].to(cache["conv_state"].dtype).contiguous()
        xBC = F.conv1d(xin, self.conv1d.weight, self.conv1d.bias, groups=cfg.conv_dim)
        xBC = F.silu(xBC.transpose(1, 2))  # (b, L, conv_dim)
        x, Bm, Cm = self._split_xbc(xBC)

        # SSD scan in fp32 regardless of autocast
        with torch.autocast(device_type=u.device.type, enabled=False):
            x = x.float().reshape(bsz, L, cfg.nheads, cfg.headdim)
            dt = F.softplus(dt.float() + self.dt_bias.float())          # (b, L, h)
            A = -torch.exp(self.A_log.float())                           # (h,)
            Bm = self._expand_groups(Bm.float().reshape(bsz, L, cfg.ngroups, cfg.d_state), 2)
            Cm = self._expand_groups(Cm.float().reshape(bsz, L, cfg.ngroups, cfg.d_state), 2)
            init = cache["ssm_state"] if cache is not None else None
            y, final_state = ssd_chunked(
                x * dt.unsqueeze(-1), A * dt, Bm, Cm, cfg.chunk_size, init
            )
            y = y + x * self.D.float().view(1, 1, -1, 1)
            y = y.reshape(bsz, L, cfg.d_inner)
        if cache is not None:
            cache["ssm_state"] = final_state

        y = self.norm(y, z)
        return self.out_proj(y)

    # ── recurrent (generation) path ────────────────────────────────────
    def step(self, u: torch.Tensor, cache: dict) -> torch.Tensor:
        """Single-token recurrent update. u: (batch, 1, d_model)."""
        cfg = self.config
        bsz = u.shape[0]

        zxbcdt = self.in_proj(u.squeeze(1))
        z, xBC, dt = torch.split(zxbcdt, [cfg.d_inner, cfg.conv_dim, cfg.nheads], dim=-1)

        conv_state = torch.roll(cache["conv_state"], shifts=-1, dims=-1)
        conv_state[:, :, -1] = xBC.to(conv_state.dtype)
        cache["conv_state"] = conv_state
        xBC = (conv_state.to(xBC.dtype) * self.conv1d.weight.squeeze(1)).sum(-1)
        if self.conv1d.bias is not None:
            xBC = xBC + self.conv1d.bias
        xBC = F.silu(xBC)
        x, Bm, Cm = self._split_xbc(xBC)

        with torch.autocast(device_type=u.device.type, enabled=False):
            x = x.float().reshape(bsz, cfg.nheads, cfg.headdim)
            dt = F.softplus(dt.float() + self.dt_bias.float())           # (b, h)
            A = -torch.exp(self.A_log.float())
            dA = torch.exp(dt * A)                                       # (b, h)
            Bm = self._expand_groups(Bm.float().reshape(bsz, cfg.ngroups, cfg.d_state), 1)
            Cm = self._expand_groups(Cm.float().reshape(bsz, cfg.ngroups, cfg.d_state), 1)
            h = cache["ssm_state"]                                       # (b, h, p, n)
            h = h * dA[:, :, None, None] + (dt.unsqueeze(-1) * x).unsqueeze(-1) * Bm.unsqueeze(2)
            cache["ssm_state"] = h
            y = torch.einsum("bhpn,bhn->bhp", h, Cm) + x * self.D.float().view(1, -1, 1)
            y = y.reshape(bsz, 1, cfg.d_inner)

        y = self.norm(y, z.unsqueeze(1))
        return self.out_proj(y)


# Backwards-compatible alias
MambaBlock = Mamba2Block


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Residual Block & Backbone
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class ResidualBlock(nn.Module):
    """Pre-norm residual block: x + Mamba2(RMSNorm(x))."""

    def __init__(self, config: PebbleConfig, layer_idx: int = 0):
        super().__init__()
        self.norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.mamba = Mamba2Block(config, layer_idx=layer_idx)
        self.drop = nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, cache: Optional[dict] = None) -> torch.Tensor:
        return x + self.drop(self.mamba(self.norm(x), cache=cache))


class PebbleModel(nn.Module):
    """Embedding → N × ResidualBlock → final RMSNorm."""

    def __init__(self, config: PebbleConfig):
        super().__init__()
        self.config = config
        self.gradient_checkpointing = False
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList(
            [ResidualBlock(config, layer_idx=i) for i in range(config.n_layers)]
        )
        self.norm_f = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.drop = nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity()

    def enable_gradient_checkpointing(self):
        self.gradient_checkpointing = True

    def disable_gradient_checkpointing(self):
        self.gradient_checkpointing = False

    def forward(self, input_ids: torch.Tensor, cache: Optional[list] = None) -> torch.Tensor:
        x = self.drop(self.embedding(input_ids))
        for i, layer in enumerate(self.layers):
            if cache is not None:
                x = layer(x, cache=cache[i])
            elif self.gradient_checkpointing and self.training:
                out = torch.utils.checkpoint.checkpoint(layer, x, use_reentrant=False)
                assert isinstance(out, torch.Tensor)
                x = out
            else:
                x = layer(x)
        return self.norm_f(x)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Language Model
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class PebbleLMHeadModel(nn.Module):
    """Pebble language model: backbone + (tied) LM head."""

    def __init__(self, config: PebbleConfig):
        super().__init__()
        self.config = config
        self.backbone = PebbleModel(config)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.backbone.embedding.weight
        # Only touches nn.Linear / nn.Embedding; dt_bias, A_log, D keep their SSM init.
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            std = self.config.initializer_range
            if getattr(module, "_is_residual", False):
                std *= (2 * self.config.n_layers) ** -0.5
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        cache: Optional[list] = None,
    ) -> dict:
        """
        Args:
            input_ids: (batch, seq_len) token ids.
            targets:   (batch, seq_len) **already aligned** next-token ids, i.e.
                       targets[:, t] is the token that follows input_ids[:, t].
                       No shifting happens inside the model. Use -100 to ignore.
            cache:     per-layer state list from `init_cache()` (generation).

        Returns:
            {"logits": (batch, seq_len, vocab)} plus "loss" if targets given.
        """
        hidden = self.backbone(input_ids, cache=cache)
        logits = self.lm_head(hidden)
        out = {"logits": logits}
        if targets is not None:
            out["loss"] = F.cross_entropy(
                logits.float().view(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return out

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def init_cache(
        self,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> list:
        """Fresh per-layer recurrent state for generation (O(1) in seq length)."""
        cfg = self.config
        ref = next(self.parameters())
        device = device or ref.device
        dtype = dtype or ref.dtype
        return [
            {
                "conv_state": torch.zeros(batch_size, cfg.conv_dim, cfg.d_conv, device=device, dtype=dtype),
                "ssm_state": torch.zeros(
                    batch_size, cfg.nheads, cfg.headdim, cfg.d_state, device=device, dtype=torch.float32
                ),
            }
            for _ in range(cfg.n_layers)
        ]
