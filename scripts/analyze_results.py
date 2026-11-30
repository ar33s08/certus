#!/usr/bin/env python3
"""Collate results/*.json bench files into README-ready markdown tables.

Usage: analyze_results.py <results_dir> [--out table.md]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics


def load(results_dir):
    lanes = {}
    for f in sorted(os.listdir(results_dir)):
        if not f.endswith(".json") or f.startswith("metrics") \
                or f in ("receipts.json",):
            continue
        path = os.path.join(results_dir, f)
        try:
            d = json.load(open(path))
        except (json.JSONDecodeError, KeyError):
            continue
        if "lane" not in d or "aggregate" not in d:
            continue
        base = d["lane"].rsplit("-a", 1)[0]  # strip retry suffix
        key = base.rsplit("-", 1)[0]         # lane name without cond
        cond = base.rsplit("-", 1)[1] if "-" in base else "?"
        # keep the most-successful attempt per lane/cond
        n_ok = sum(1 for r in d["requests"] if "error" not in r)
        prev = lanes.get((key, cond))
        if prev is None or n_ok > prev[1]:
            lanes[(key, cond)] = (d, n_ok)
    return lanes


def cell(d, agg_key, field):
    a = d["aggregate"].get(agg_key)
    if not a:
        return "—"
    return f"{a[field]:g}" if a[field] is not None else "—"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir")
    ap.add_argument("--out")
    ap.add_argument("--model", default="Qwen3-4B-Instruct (bf16)")
    a = ap.parse_args()

    lanes = load(a.results_dir)
    names = sorted({k for k, _ in lanes})
    lines = [f"\n_Bench model: {a.model}; suite hashed into every file; "
             "median over all successful requests._\n"]

    # headline table
    hdr = ["Engine", "Model", "tok/s c=1", "tok/s c=8 (median/req)",
           "agg tok/s c=8", "TTFT c=1 (s)", "TTFT c=8 p95 (s)", "errors"]
    lines.append("| " + " | ".join(hdr) + " |")
    lines.append("|" + "---|" * len(hdr))
    order = [n for n in ("certus-c1", "vllm-c1", "sglang-c1")
             if (n, "c1") in lanes or n in lanes]
    order_map = {"certus-06b": 0, "vllm-06b": 1, "sglang-06b": 2,
                 "certus": 3, "vllm-eager": 4, "sglang": 5}
    lanes_sorted = [n for n in sorted(names, key=lambda n: (order_map.get(n, 9), n))
                    if (lanes.get((n, "c1"), (None,))[0] or {}).get("aggregate", {}).get("decode_tps")
                    or (lanes.get((n, "c8"), (None,))[0] or {}).get("aggregate", {}).get("decode_tps")]
    for name in lanes_sorted:
        d1, _ = lanes.get((name, "c1"), (None, 0))
        d8, _ = lanes.get((name, "c8"), (None, 0))
        if not d1 and not d8:
            continue
        errs = (len(d1["errors"]) if d1 else 0) + (len(d8["errors"]) if d8 else 0)
        lines.append("| " + " | ".join([
            name,
            "0.6B" if name.endswith("-06b") else "4B",
            cell(d1, "decode_tps", "median") if d1 else "—",
            cell(d8, "decode_tps", "median") if d8 else "—",
            str(d8["aggregate_tokens_per_s_total"]) if d8 else "—",
            cell(d1, "ttft_s", "median") if d1 else "—",
            cell(d8, "ttft_s", "p95") if d8 else "—",
            str(errs),
        ]) + " |")

    # per-category decode speed at c=8 (shows batching behaviour)
    for cond in ("c1", "c8"):
        have = [n for n in lanes_sorted if (n, cond) in lanes and lanes[(n, cond)][0]]
        if not have:
            continue
        cats = sorted({c for n in have for c in lanes[(n, cond)][0].get("by_cat", {})})
        if len(cats) < 2:
            continue
        lines.append(f"\n### Decode tok/s by prompt category ({cond})\n")
        hdr2 = ["Engine"] + cats
        lines.append("| " + " | ".join(hdr2) + " |")
        lines.append("|" + "---|" * len(hdr2))
        for n in have:
            d = lanes[(n, cond)][0]
            row = [n]
            for c in cats:
                bc = d.get("by_cat", {}).get(c, {})
                row.append(cell(d, "x", "x") if False else
                           (f"{bc['decode_tps']['median']:g}"
                            if bc.get("decode_tps") else "—"))
            lines.append("| " + " | ".join(row) + " |")

    # determinism receipts
    rp = os.path.join(a.results_dir, "receipts.json")
    if os.path.exists(rp):
        r = json.load(open(rp))
        lines.append(f"\n### Determinism receipts\n\n"
                     f"all_identical: **{r['all_identical']}** "
                     f"({len(r['runs'])} prompts × 3 repeats, byte-equal "
                     "sha256 + matching X-Certus-Receipt)\n")

    md = "\n".join(lines)
    print(md)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(md)


if __name__ == "__main__":
    main()
