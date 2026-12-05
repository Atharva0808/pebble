"""
PEBBLE Real PyTorch Inference Server.

Loads a trained Pebble Mamba-2 checkpoint (`best.pt` / `last.pt`) and serves
live autoregressive text generation over HTTP for the Next.js Playground.

Usage:
    python ml/server.py
    python ml/server.py --checkpoint ml/checkpoints/best.pt --port 8000
"""

from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pebble.model import PebbleLMHeadModel
from pebble.tokenizer import PebbleTokenizer
from pebble.utils import get_device, load_model_for_inference
from generate import generate

ML_DIR = Path(__file__).resolve().parent

MODEL: Optional[PebbleLMHeadModel] = None
TOKENIZER: Optional[PebbleTokenizer] = None
DEVICE = get_device()
MODEL_LABEL = "Pebble Mamba-2"
CHECKPOINT_NAME = ""
LOAD_ERROR: Optional[str] = None


def _resolve_checkpoint(explicit: Optional[str]) -> Optional[Path]:
    if explicit:
        p = Path(explicit)
        return p if p.exists() else None
    candidates = [
        ML_DIR / "checkpoints" / "best.pt",
        ML_DIR / "checkpoints" / "last.pt",
        ML_DIR / "checkpoints" / "run1" / "best.pt",
        ML_DIR / "checkpoints" / "run1" / "last.pt",
        ML_DIR / "best.pt",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def _resolve_tokenizer(explicit: Optional[str], ckpt_file: Path) -> Optional[Path]:
    if explicit:
        p = Path(explicit)
        return p if p.exists() else None
    candidates = [
        ckpt_file.parent / "tokenizer.json",
        ML_DIR / "checkpoints" / "tokenizer.json",
        ML_DIR / "data" / "tinystories" / "tokenizer.json",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def load_model(checkpoint_arg: Optional[str], tokenizer_arg: Optional[str] = None):
    global MODEL, TOKENIZER, MODEL_LABEL, CHECKPOINT_NAME, LOAD_ERROR

    ckpt_file = _resolve_checkpoint(checkpoint_arg)
    if ckpt_file is None:
        LOAD_ERROR = (
            "No trained checkpoint found. Download best.pt and tokenizer.json from Google Drive "
            f"into {ML_DIR / 'checkpoints'} and restart server.py."
        )
        print(f"[Pebble Server] ERROR: {LOAD_ERROR}")
        return

    tok_file = _resolve_tokenizer(tokenizer_arg, ckpt_file)
    if tok_file is None:
        LOAD_ERROR = (
            f"Found checkpoint {ckpt_file}, but tokenizer.json is missing! "
            f"Copy tokenizer.json from your Colab run next to {ckpt_file.name}."
        )
        print(f"[Pebble Server] ERROR: {LOAD_ERROR}")
        return

    try:
        print(f"[Pebble Server] Loading {ckpt_file} on {DEVICE}...")
        loaded_model, _, ckpt = load_model_for_inference(ckpt_file, device=DEVICE)
        loaded_tok = PebbleTokenizer(str(tok_file))
        if loaded_tok.vocab_size != loaded_model.config.vocab_size:
            raise RuntimeError(
                f"Tokenizer vocab ({loaded_tok.vocab_size}) != model vocab ({loaded_model.config.vocab_size}). "
                f"Make sure you copied the 8k tokenizer.json from your Colab run."
            )
        MODEL = loaded_model
        TOKENIZER = loaded_tok
        CHECKPOINT_NAME = ckpt_file.name
        LOAD_ERROR = None
        params_m = loaded_model.count_parameters() / 1e6
        step = ckpt.get("step", "?")
        MODEL_LABEL = f"Pebble {params_m:.1f}M Mamba-2 (step {step})"
        print(f"[Pebble Server] Ready: {MODEL_LABEL} | vocab={loaded_tok.vocab_size}")
    except Exception as e:
        LOAD_ERROR = str(e)
        print(f"[Pebble Server] ERROR loading model: {LOAD_ERROR}")


class PebbleHandler(BaseHTTPRequestHandler):
    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        if self.path in ("/health", "/"):
            ok = MODEL is not None and TOKENIZER is not None
            self.send_response(200 if ok else 503)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            response = {
                "status": "healthy" if ok else "unloaded",
                "model": MODEL_LABEL,
                "checkpoint": CHECKPOINT_NAME,
                "device": str(DEVICE),
                "error": LOAD_ERROR,
            }
            self.wfile.write(json.dumps(response).encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path == "/api/generate":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length)

            if MODEL is None or TOKENIZER is None:
                self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(
                    json.dumps({"error": LOAD_ERROR or "Model not loaded."}).encode("utf-8")
                )
                return

            try:
                data = json.loads(body.decode("utf-8"))
                prompt = str(data.get("prompt", "")).strip()
                max_tokens = int(data.get("max_tokens", 120))
                temperature = float(data.get("temperature", 0.8))

                if not prompt:
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                    self.wfile.write(b'{"error": "Prompt required"}')
                    return

                print(f"[Pebble Server] Generating ({max_tokens} tok, temp={temperature}): {prompt!r}")
                output_text = generate(
                    model=MODEL,
                    tokenizer=TOKENIZER,
                    prompt=prompt,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    device=DEVICE,
                )

                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                response = {
                    "prompt": prompt,
                    "output": output_text,
                    "model": MODEL_LABEL,
                }
                self.wfile.write(json.dumps(response).encode("utf-8"))

            except Exception as e:
                print(f"[Pebble Server] Error: {e}")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()


def run_server(port: int = 8000):
    httpd = HTTPServer(("", port), PebbleHandler)
    print(f"[Pebble Server] Listening on http://localhost:{port}...")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[Pebble Server] Stopping server...")
        httpd.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pebble PyTorch Inference Server.")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to best.pt (auto-detected in ml/checkpoints/ if omitted).")
    parser.add_argument("--tokenizer", type=str, default=None,
                        help="Path to tokenizer.json (auto-detected next to checkpoint if omitted).")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    load_model(args.checkpoint, args.tokenizer)
    run_server(args.port)
