#!/usr/bin/env python3
"""Concurrency-aware OpenAI streaming bench for certus vs everyone else.

stdlib only. Fires N-way concurrent streaming requests at /v1/chat/completions
and records per-request TTFT, decode tok/s, completion hash. Deterministic
suite: the file is content-hashed into every result.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import statistics
import time
import urllib.request


def stream_one(base_url, model, row, api_key=None, timeout_s=600.0):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": row["prompt"]}],
        "max_tokens": row.get("max_tokens", 256),
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 **({"Authorization": f"Bearer {api_key}"} if api_key else {})})
    t0 = time.monotonic()
    t_first = None
    t_last = None
    pieces = []
    usage_tok = None
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            usage = obj.get("usage")
            if usage and usage.get("completion_tokens"):
                usage_tok = usage["completion_tokens"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = (choices[0].get("delta") or {}).get("content")
            if delta:
                now = time.monotonic()
                if t_first is None:
                    t_first = now
                t_last = now
                pieces.append(delta)
    text = "".join(pieces)
    n_tok = usage_tok if usage_tok else max(1, len(pieces))
    src = "usage" if usage_tok else "chunks"
    decode_s = (t_last - t_first) if (t_last and t_first and t_last > t_first) else None
    tps = ((n_tok - 1) / decode_s) if (decode_s and n_tok > 1) else None
    return {
        "id": row["id"], "cat": row.get("cat", "?"),
        "ttft_s": round(t_first - t0, 4) if t_first else None,
        "decode_tps": round(tps, 2) if tps else None,
        "completion_tokens": n_tok, "tokens_src": src,
        "wall_s": round(time.monotonic() - t0, 3),
        "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "text_len": len(text),
    }


def agg(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    if not vals:
        return None
    vals.sort()
    p95 = vals[min(len(vals) - 1, int(round(0.95 * (len(vals) - 1))))]
    return {"median": round(statistics.median(vals), 3),
            "mean": round(statistics.fmean(vals), 3), "p95": p95,
            "min": vals[0], "max": vals[-1], "n": len(vals)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--suite", required=True)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--api-key")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=None, help="comma cats filter")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.suite) if l.strip()]
    if a.only:
        keep = set(a.only.split(","))
        rows = [r for r in rows if r.get("cat") in keep]
    jobs = []
    for rep in range(a.repeats):
        for r in rows:
            rr = dict(r)
            rr["id"] = f"{r['id']}#r{rep}"
            jobs.append(rr)
    with open(a.suite, "rb") as fh:
        suite_sha = hashlib.sha256(fh.read()).hexdigest()

    results = []
    with cf.ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        futs = [ex.submit(stream_one, a.base_url, a.model, r, a.api_key)
                for r in jobs]
        for f in cf.as_completed(futs):
            try:
                results.append(f.result())
            except Exception as e:  # noqa: BLE001
                results.append({"id": "?", "error": str(e)[:300]})

    ok = [r for r in results if "error" not in r]
    out = {
        "lane": a.label, "base_url": a.base_url, "model": a.model,
        "suite_sha256": suite_sha, "concurrency": a.concurrency,
        "repeats": a.repeats, "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "errors": [r for r in results if "error" in r],
        "aggregate": {"decode_tps": agg(ok, "decode_tps"),
                      "ttft_s": agg(ok, "ttft_s"),
                      "wall_s": agg(ok, "wall_s")},
        "by_cat": {c: {"decode_tps": agg([r for r in ok if r["cat"] == c],
                                         "decode_tps"),
                       "ttft_s": agg([r for r in ok if r["cat"] == c], "ttft_s")}
                   for c in sorted({r["cat"] for r in ok})},
        "aggregate_tokens_per_s_total": round(
            sum(r["completion_tokens"] for r in ok)
            / max(1e-9, sum(r["wall_s"] for r in ok) / max(1, a.concurrency)), 2),
        "requests": results,
    }
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
    a_t = out["aggregate"]["decode_tps"]
    print(f"{a.label}: n={len(ok)} errs={len(results)-len(ok)} "
          f"decode_tps_median={a_t['median'] if a_t else None} "
          f"ttft_median={out['aggregate']['ttft_s']['median'] if out['aggregate']['ttft_s'] else None}")


if __name__ == "__main__":
    main()
