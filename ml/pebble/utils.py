"""
PEBBLE Utilities: device helpers, checkpointing and diagnostics.

Checkpoints are self-describing: they embed the model config, so inference
scripts never have to guess the architecture.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

from .config import PebbleConfig


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def unwrap(model: nn.Module) -> nn.Module:
    """Strip torch.compile / DDP wrappers."""
    model = getattr(model, "_orig_mod", model)
    return getattr(model, "module", model)


def count_parameters(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": total,
        "trainable": trainable,
        "non_trainable": total - trainable,
        "total_millions": round(total / 1e6, 2),
    }


def atomic_torch_save(obj, path: str | Path):
    """Write to a temp file then rename: never leaves a half-written checkpoint
    (important on Google Drive, where a Colab disconnect can interrupt writes)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    config: PebbleConfig,
    optimizer=None,
    scheduler=None,
    step: int = 0,
    best_val_loss: float = float("inf"),
    extra: Optional[dict] = None,
):
    """Save a full, resumable training checkpoint (atomically)."""
    ckpt = {
        "format": "pebble-v2",
        "step": step,
        "best_val_loss": best_val_loss,
        "config": config.to_dict(),
        "model_state_dict": unwrap(model).state_dict(),
    }
    if optimizer is not None:
        ckpt["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        ckpt["scheduler_state_dict"] = scheduler.state_dict()
    if extra:
        ckpt.update(extra)
    atomic_torch_save(ckpt, path)
    # Human-readable config next to the weights
    with open(Path(path).parent / "config.json", "w") as f:
        json.dump(config.to_dict(), f, indent=2)


def _clean_state_dict(sd: dict) -> dict:
    """Remove torch.compile (`_orig_mod.`) and DDP (`module.`) key prefixes."""
    out = {}
    for k, v in sd.items():
        k = k.replace("_orig_mod.", "")
        if k.startswith("module."):
            k = k[len("module."):]
        out[k] = v
    return out


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict:
    return torch.load(path, map_location=map_location, weights_only=False)


def config_from_checkpoint(ckpt: dict, ckpt_path: str | Path) -> PebbleConfig:
    if "config" in ckpt:
        return PebbleConfig.from_dict(ckpt["config"])
    cfg_file = Path(ckpt_path).parent / "config.json"
    if cfg_file.exists():
        return PebbleConfig.from_dict(json.loads(cfg_file.read_text()))
    print("[Pebble] Warning: no config in checkpoint; using defaults.")
    return PebbleConfig()


def load_model_for_inference(
    checkpoint_path: str | Path,
    device: Optional[torch.device] = None,
):
    """Build a model from a self-describing checkpoint. Returns (model, config, ckpt)."""
    from .model import PebbleLMHeadModel

    device = device or get_device()
    ckpt = load_checkpoint(checkpoint_path, map_location="cpu")
    config = config_from_checkpoint(ckpt, checkpoint_path)
    sd = ckpt.get("model_state_dict") or ckpt.get("model") or ckpt
    model = PebbleLMHeadModel(config)
    try:
        model.load_state_dict(_clean_state_dict(sd))
    except RuntimeError as e:
        raise RuntimeError(
            f"Could not load {checkpoint_path}. Checkpoints from the old 120M "
            f"Mamba-1 architecture are not compatible with the Mamba-2 model; "
            f"retrain with train.py.\n{e}"
        ) from None
    model.to(device).eval()
    return model, config, ckpt


def format_time(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f}m"
    return f"{seconds / 3600:.2f}h"


def print_system_info():
    print("=" * 60)
    print("  PEBBLE - System Diagnostics")
    print("=" * 60)
    print(f"  PyTorch:  {torch.__version__}")
    print(f"  CUDA:     {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU:      {torch.cuda.get_device_name(0)}")
        mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  VRAM:     {mem:.1f} GB")
        print(f"  bf16:     {torch.cuda.is_bf16_supported()}")
    print(f"  Device:   {get_device()}")
    print("=" * 60)
