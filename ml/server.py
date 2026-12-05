"""
PEBBLE Real PyTorch Inference Server.

Loads a trained Pebble Mamba-2 checkpoint and serves a live HTTP API
for text generation.

Usage:
    python ml/server.py --checkpoint ml/checkpoints/best.pt --port 8000
"""

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Optional

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pebble.config import PebbleConfig
from pebble.model import PebbleLMHeadModel
from pebble.tokenizer import PebbleTokenizer
from pebble.utils import get_device, load_model_for_inference
from generate import generate

MODEL: Optional[PebbleLMHeadModel] = None
TOKENIZER: Optional[PebbleTokenizer] = None
DEVICE = get_device()
MODEL_LABEL = "Pebble Mamba-2"
CHECKPOINT_NAME = ""


def load_model(checkpoint_path: str, tokenizer_path: str | None = None):
    global MODEL, TOKENIZER, MODEL_LABEL, CHECKPOINT_NAME
    ckpt_file = Path(checkpoint_path)
    CHECKPOINT_NAME = ckpt_file.name

    if ckpt_file.exists():
        print(f"[Pebble Server] Loading checkpoint from {checkpoint_path} on {DEVICE}...")
        loaded_model, config, ckpt = load_model_for_inference(checkpoint_path, device=DEVICE)
        MODEL = loaded_model
        params_m = loaded_model.count_parameters() / 1e6
        step = ckpt.get("step", "?")
        MODEL_LABEL = f"Pebble {params_m:.1f}M Mamba-2 (step {step})"
        print(f"[Pebble Server] Loaded {MODEL_LABEL}")
    else:
        print(f"[Pebble Server] Warning: {checkpoint_path} not found. Using randomly initialized weights.")
        config = PebbleConfig()
        fresh_model = PebbleLMHeadModel(config).to(DEVICE)
        fresh_model.eval()
        MODEL = fresh_model
        MODEL_LABEL = f"Pebble {fresh_model.count_parameters() / 1e6:.1f}M Mamba-2 (untrained)"

    tok_file = Path(tokenizer_path) if tokenizer_path else (ckpt_file.parent / "tokenizer.json")
    if tok_file.exists():
        TOKENIZER = PebbleTokenizer(str(tok_file))
        print(f"[Pebble Server] Tokenizer loaded from {tok_file} (vocab_size={TOKENIZER.vocab_size})")
    else:
        print(f"[Pebble Server] Warning: Tokenizer not found at {tok_file}.")


class PebbleHandler(BaseHTTPRequestHandler):
    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        if self.path in ("/health", "/"):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            response = {
                "status": "healthy",
                "model": MODEL_LABEL,
                "checkpoint": CHECKPOINT_NAME,
                "device": str(DEVICE),
            }
            self.wfile.write(json.dumps(response).encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path == "/api/generate":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length)

            try:
                data = json.loads(body.decode("utf-8"))
                prompt = data.get("prompt", "")
                max_tokens = int(data.get("max_tokens", 100))
                temperature = float(data.get("temperature", 0.8))

                if not prompt:
                    self.send_response(400)
                    self.end_headers()
                    self.wfile.write(b'{"error": "Prompt required"}')
                    return

                if MODEL is None or TOKENIZER is None:
                    self.send_response(503)
                    self.end_headers()
                    self.wfile.write(b'{"error": "Model or tokenizer not loaded"}')
                    return

                print(f"[Pebble Server] Generating for prompt: {prompt!r}")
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
    parser.add_argument("--checkpoint", type=str, default="ml/checkpoints/best.pt")
    parser.add_argument("--tokenizer", type=str, default=None,
                        help="Defaults to tokenizer.json next to the checkpoint.")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    load_model(args.checkpoint, args.tokenizer)
    run_server(args.port)
