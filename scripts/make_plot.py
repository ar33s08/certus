#!/usr/bin/env python3
"""Bench bar chart from results/*.json -> docs/bench.png"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(results_dir):
    lanes = {}
    for f in sorted(os.listdir(results_dir)):
        if not f.endswith(".json") or f.startswith("metrics"):
            continue
        try:
            d = json.load(open(os.path.join(results_dir, f)))
            base = d["lane"].rsplit("-a", 1)[0]
            name, cond = base.rsplit("-", 1)
        except Exception:
            continue
        n_ok = sum(1 for r in d.get("requests", []) if "error" not in r)
        prev = lanes.get((name, cond))
        if prev is None or n_ok > prev[1]:
            lanes[(name, cond)] = (d, n_ok)
    return lanes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir")
    ap.add_argument("--out", default="docs/bench.png")
    a = ap.parse_args()
    lanes = load(a.results_dir)

    names = sorted({k[0] for k in lanes})
    names = [n for n in names if lanes.get((n, "c1"), (None,))[0]
             or lanes.get((n, "c8"), (None,))[0]]
    order_map = {"certus-06b": 0, "vllm-06b": 1, "sglang-06b": 2,
                 "certus": 3, "vllm-eager": 4, "sglang": 5}
    names = sorted(names, key=lambda n: (order_map.get(n, 9), n))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    plt.rcParams["font.size"] = 9

    def vals(name, cond, getter):
        d = lanes.get((name, cond), (None, 0))[0]
        if not d:
            return 0
        try:
            v = getter(d)
            return v if v else 0
        except (KeyError, TypeError):
            return 0

    x = range(len(names))
    c1 = [vals(n, "c1", lambda d: d["aggregate"]["decode_tps"]["median"])
          for n in names]
    c8 = [vals(n, "c8", lambda d: d["aggregate"]["decode_tps"]["median"])
          for n in names]
    agg = [vals(n, "c8", lambda d: d["aggregate_tokens_per_s_total"])
           for n in names]

    keep = [i for i in range(len(names)) if c1[i] or c8[i] or agg[i]]
    names = [names[i] for i in keep]
    c1 = [c1[i] for i in keep]
    c8 = [c8[i] for i in keep]
    agg = [agg[i] for i in keep]
    x = range(len(names))

    axes[0].bar(x, c1, color="#4C78A8")
    axes[0].set_title("Decode tok/s — 1 stream")
    axes[1].bar(x, c8, color="#F58518")
    axes[1].set_title("Decode tok/s per request — 8 streams")
    axes[2].bar(x, agg, color="#54A24B")
    axes[2].set_title("Aggregate tok/s — 8 streams")
    for ax, series in ((axes[0], c1), (axes[1], c8), (axes[2], agg)):
        ax.set_xticks(list(x))
        ax.set_xticklabels(names, rotation=18, ha="right")
        for i, v in enumerate(series):
            if v:
                ax.text(i, v, f"{v:g}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("Certus vs the incumbents — Qwen3 (0.6B three-way, 4B "
                 "Certus), NVIDIA GB10 (DGX Spark), shared with production "
                 "traffic")
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=160)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
