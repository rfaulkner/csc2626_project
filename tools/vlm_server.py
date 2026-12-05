"""Shared local HTTP server wrapping one LocalHFVLMBackend instance.

Allows multiple parallel `run_iil.py --lang_supervisor vlm --vlm_url ...`
workers on the same Slurm node/GPU to share a single loaded VLM without
duplicating GPU memory. Uses only Python stdlib HTTP + Pillow.

Usage:
  python tools/vlm_server.py --model Qwen/Qwen2.5-VL-7B-Instruct --port 8765
"""

from __future__ import annotations

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
import sys
import threading

from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from vlm_expert import DEFAULT_VLM_MODEL, LocalHFVLMBackend  # noqa: E402


def make_handler(backend, lock: threading.Lock):
    class VLMRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args):
            # Suppress per-request stderr spam during Slurm sweeps.
            del format, args

        def _send_json(self, status: int, obj: dict):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "model": getattr(backend, "model_id", "mock")})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/predict":
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                req = json.loads(raw.decode("utf-8"))
                images = [
                    Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
                    for b64 in req["images_b64"]
                ]
                prompt = str(req["prompt"])
                candidates = list(req["candidates"])
                with lock:
                    res = backend.predict(images, prompt, candidates)
                self._send_json(200, res)
            except Exception as err:
                self._send_json(500, {"error": repr(err)})

    return VLMRequestHandler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=DEFAULT_VLM_MODEL)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16")
    p.add_argument("--max_new_tokens", type=int, default=112)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    backend = LocalHFVLMBackend(
        model_id=args.model,
        device=args.device,
        dtype=args.dtype,
        max_new_tokens=args.max_new_tokens,
    )
    server = ThreadingHTTPServer(
        (args.host, args.port), make_handler(backend, threading.Lock())
    )
    print(f"VLM server listening on http://{args.host}:{args.port} (model={args.model})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
