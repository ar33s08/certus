#!/usr/bin/env python3
"""At the Certus-vs-HF divergence token, how thin was the HF top-1 margin?

If every divergence is a near-tie, drift is reduction-order noise, not a bug.
"""
from __future__ import annotations

import argparse
import json
import urllib.request


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:18410")
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--suite", required=True)
    ap.add_argument("--limit", type=int, default=6)
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model_dir, use_fast=True)
    hf = AutoModelForCausalLM.from_pretrained(
        a.model_dir, torch_dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="sdpa")
    hf.eval()

    rows = [json.loads(l) for l in open(a.suite) if l.strip()][: a.limit]
    margins = []
    agree_toks = 0
    total_toks = 0
    for r in rows:
        msgs = [{"role": "user", "content": r["prompt"]}]
        text = tok.apply_chat_template(msgs, tokenize=False,
                                       add_generation_prompt=True)
        ids = tok(text, add_special_tokens=False, return_tensors="pt").to("cuda")
        n = r.get("max_tokens", 64)
        with torch.inference_mode():
            out = hf.generate(**ids, max_new_tokens=n, do_sample=False,
                              temperature=None, top_p=None,
                              pad_token_id=tok.eos_token_id)
            ref_ids = out[0][ids.input_ids.shape[1]:]
            # logits at each generated position for margin analysis
            seq = torch.cat([ids.input_ids, ref_ids[None, :]], dim=1)
            lg = hf(seq).logits[0].float()  # [T+1, V]
        body = json.dumps({
            "model": a.model_name, "messages": msgs,
            "max_tokens": n, "temperature": 0,
        }).encode()
        req = urllib.request.Request(a.base_url.rstrip("/") +
                                     "/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        got = json.load(urllib.request.urlopen(req, timeout=300))
        mine_ids = tok(got["choices"][0]["message"]["content"],
                       add_special_tokens=False).input_ids

        div = next((i for i, (x, y) in enumerate(zip(mine_ids, ref_ids.tolist()))
                    if x != y), min(len(mine_ids), len(ref_ids)))
        agree_toks += div
        total_toks += len(ref_ids)
        # HF margin at the divergence position: logit[start+div] predicts
        # token div; position offset: logits at index start+div-1+? align so
        # that lg[t] predicts seq[t+1]; seq = prompt+ref; ref token div is
        # predicted by lg at index start+div-1 relative... use ref argmax check.
        pos = ids.input_ids.shape[1] + div - 1
        top2 = lg[pos].topk(2)
        margin = float(top2.values[0] - top2.values[1])
        margins.append(margin)
        print(f"{r['id']}: agree {div}/{len(ref_ids)} "
              f"HF top2-margin at flip = {margin:.4f}")

    print(f"\ntoken agreement {agree_toks}/{total_toks} "
          f"= {100*agree_toks/total_toks:.1f}%")
    if margins:
        print(f"top2 margins at flip: max={max(margins):.4f} "
              f"mean={sum(margins)/len(margins):.4f}")


if __name__ == "__main__":
    main()
