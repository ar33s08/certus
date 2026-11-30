"""Certus CLI: python -m certus serve --model-dir ... [--fp8] [--max-seqs 8]"""

from __future__ import annotations

import argparse


def main(argv=None) -> int:
    from transformers import AutoTokenizer

    from .config import EngineConfig
    from .engine import CertusEngine
    from .server import create_app

    ap = argparse.ArgumentParser(prog="certus")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--model-dir", required=True)
    s.add_argument("--max-seqs", type=int, default=8)
    s.add_argument("--max-len", type=int, default=3072)
    s.add_argument("--dtype", choices=["bf16", "fp8"], default="bf16")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=18400)
    s.add_argument("--block-size", type=int, default=32)
    args = ap.parse_args(argv)

    cfg = EngineConfig(model_dir=args.model_dir, max_seqs=args.max_seqs,
                       max_len=args.max_len, dtype=args.dtype,
                       serve_host=args.host, serve_port=args.port,
                       block_size=args.block_size)
    import torch
    torch.set_grad_enabled(False)
    tok = AutoTokenizer.from_pretrained(args.model_dir, use_fast=True)
    engine = CertusEngine(cfg, tok)
    engine.start()
    print(f"[certus] booted in {engine.metrics['boot_s']:.1f}s "
          f"(fp8={engine.model.use_fp8})", flush=True)

    import uvicorn
    uvicorn.run(create_app(engine), host=args.host, port=args.port,
                log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
