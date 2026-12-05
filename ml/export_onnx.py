"""
PEBBLE ONNX Export.

Exports the trained Pebble Mamba-2 model to ONNX format for deployment
via WebGPU / ONNX Runtime Web.

Usage:
    python export_onnx.py --checkpoint checkpoints/best.pt --output pebble.onnx
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pebble.utils import load_model_for_inference


class _LogitsOnly(torch.nn.Module):
    """Wrap PebbleLMHeadModel to return raw logits tensor for ONNX export."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids)["logits"]


def export_to_onnx(
    checkpoint_path: str,
    output_path: str,
    seq_len: int = 256,
    opset_version: int = 17,
):
    device = torch.device("cpu")
    model, config, ckpt = load_model_for_inference(checkpoint_path, device=device)
    print(f"[Pebble] Model loaded: {model.count_parameters() / 1e6:.2f}M params "
          f"(step={ckpt.get('step', '?')})")

    wrapper = _LogitsOnly(model).eval()
    dummy_input = torch.randint(0, config.vocab_size, (1, seq_len), dtype=torch.long)

    print(f"[Pebble] Exporting to ONNX (opset={opset_version})...")
    torch.onnx.export(
        wrapper,
        (dummy_input,),
        output_path,
        input_names=["input_ids"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "logits": {0: "batch_size", 1: "seq_len"},
        },
        opset_version=opset_version,
        do_constant_folding=True,
        dynamo=False,
    )

    import onnx  # type: ignore[import-not-found]
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)

    file_size_mb = Path(output_path).stat().st_size / 1e6
    print(f"[Pebble] ONNX model saved: {output_path} ({file_size_mb:.1f} MB)")
    print("[Pebble] Model verified successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export Pebble to ONNX.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt")
    parser.add_argument("--output", type=str, default="pebble.onnx")
    parser.add_argument("--seq_len", type=int, default=256)
    args = parser.parse_args()

    export_to_onnx(args.checkpoint, args.output, args.seq_len)
