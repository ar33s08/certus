#!/usr/bin/env python3
"""Numerical ground truth: Certus greedy vs HuggingFace transformers greedy.

Run against a model small enough to coexist with the server (0.6B recommended).
Reports per-prompt exact-text match and first-divergence token index.
"""

from __future__ import annotations

import argparse
import json
import urllib.request


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:18400")
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--suite", required=True)
    ap.add_argument("--limit", type=int, default=8)
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model_dir, use_fast=True)
    hf = AutoModelForCausalLM.from_pretrained(
        a.model_dir, torch_dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="sdpa")
    hf.eval()

    rows = [json.loads(l) for l in open(a.suite) if l.strip()][: a.limit]
    exact = 0
    for r in rows:
        msgs = [{"role": "user", "content": r["prompt"]}]
        text = tok.apply_chat_template(msgs, tokenize=False,
                                       add_generation_prompt=True)
        ids = tok(text, add_special_tokens=False, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            out = hf.generate(**ids, max_new_tokens=r.get("max_tokens", 64),
                              do_sample=False, temperature=None, top_p=None,
                              pad_token_id=tok.eos_token_id)
        ref = tok.decode(out[0][ids.input_ids.shape[1]:],
                         skip_special_tokens=True)

        body = json.dumps({
            "model": a.model_name, "messages": msgs,
            "max_tokens": r.get("max_tokens", 64), "temperature": 0,
        }).encode()
        req = urllib.request.Request(a.base_url.rstrip("/") +
                                     "/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        got = json.load(urllib.request.urlopen(req, timeout=300))
        mine = got["choices"][0]["message"]["content"]

        ok = mine.strip() == ref.strip()
        exact += ok
        rt = tok(mine, add_special_tokens=False).input_ids
        ft = tok(ref, add_special_tokens=False).input_ids
        div = next((i for i, (x, y) in enumerate(zip(rt, ft)) if x != y),
                   min(len(rt), len(ft)))
        print(f"{r['id']}: {'MATCH' if ok else 'DIFF'} first_tok_div={div}")
        if not ok:
            print("  ref :", repr(ref[:160]))
            print("  mine:", repr(mine[:160]))
    print(f"exact-match {exact}/{len(rows)}")
    raise SystemExit(0 if exact == len(rows) else 1)


if __name__ == "__main__":
    main()
