#!/usr/bin/env python3
"""Determinism receipts: fire the same greedy request 3x, prove byte equality.

Uses the server's X-Certus-Receipt header (sha256 of emitted text + build
info) and independently hashes the returned text. Any mismatch exits 1.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request


def one(base_url, model, prompt, max_tokens):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens, "temperature": 0,
    }).encode()
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        receipt_hdr = resp.headers.get("X-Certus-Receipt")
        obj = json.load(resp)
    text = obj["choices"][0]["message"]["content"]
    return text, receipt_hdr, hashlib.sha256(text.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:18400")
    ap.add_argument("--model", default="certus")
    ap.add_argument("--suite", required=True)
    ap.add_argument("--limit", type=int, default=6)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.suite) if l.strip()][: a.limit]
    report = {"runs": [], "all_identical": True}
    for r in rows:
        recs = []
        for _ in range(a.reps):
            text, hdr, sha = one(a.base_url, a.model, r["prompt"],
                                 r.get("max_tokens", 128))
            recs.append({"receipt": hdr, "sha256": sha,
                         "chars": len(text)})
        same_text = len({x["sha256"] for x in recs}) == 1
        same_hdr = len({x["receipt"] for x in recs}) == 1
        ok = same_text and same_hdr
        report["all_identical"] &= ok
        report["runs"].append({"id": r["id"], "identical": ok,
                               "sha256": recs[0]["sha256"],
                               "receipt": recs[0]["receipt"],
                               "reps": a.reps})
        print(f"{r['id']}: {'IDENTICAL' if ok else 'DRIFT'} {recs[0]['sha256'][:16]}")
    with open(a.out, "w") as fh:
        json.dump(report, fh, indent=1)
    print("ALL IDENTICAL" if report["all_identical"] else "DRIFT DETECTED")
    raise SystemExit(0 if report["all_identical"] else 1)


if __name__ == "__main__":
    main()
