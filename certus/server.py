"""Certus server: OpenAI-compatible /v1/chat/completions with receipts.

Every completion carries an X-Certus-Receipt header (and a final SSE
extension object): sha256 of the emitted text + engine build info, so a
verifier can prove three runs of the same prompt produced identical bytes.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from . import __version__
from .engine import SeqState


def create_app(engine) -> FastAPI:
    app = FastAPI(title="certus", version=__version__)
    tok = engine.tok
    model_name = f"certus-{engine.model.mc.name}"

    def render(messages) -> str:
        return tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)

    def submit(messages, max_tokens, temperature):
        text = render(messages)
        ids = tok(text, add_special_tokens=False).input_ids
        seq = SeqState(engine._sid, ids, max_tokens, float(temperature),
                       asyncio.get_event_loop())
        engine._sid += 1
        engine.submit(seq)
        return seq

    def receipt(seq, prompt_sha):
        body = {
            "engine": f"certus/{__version__}",
            "model": model_name,
            "sha256": hashlib.sha256((seq.text or "").encode()).hexdigest(),
            "completion_tokens": seq.n_out,
            "prompt_tokens": len(seq.prompt_ids),
            "prompt_sha256": prompt_sha,
            "temp": seq.temperature,
        }
        return base64_json(body)

    import base64

    def base64_json(d):
        return base64.b64encode(json.dumps(d, sort_keys=True).encode()).decode()

    @app.get("/health")
    async def health():
        alive = engine.thread.is_alive()
        return JSONResponse(
            {"ok": alive, "version": __version__, "stats": engine.stats()},
            status_code=200 if alive else 503)

    @app.get("/metrics")
    async def metrics():
        return engine.stats()

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [
            {"id": model_name, "object": "model", "owned_by": "certus"}]}

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        body = await req.json()
        messages = body.get("messages") or []
        max_tokens = int(body.get("max_tokens") or 256)
        temperature = float(body.get("temperature") or 0.0)
        stream = bool(body.get("stream"))
        prompt_sha = hashlib.sha256(
            json.dumps(messages, sort_keys=True).encode()).hexdigest()
        seq = submit(messages, max_tokens, temperature)
        created = int(time.time())

        if not stream:
            loop = asyncio.get_event_loop()
            while not seq.finished:
                await loop.run_in_executor(None, seq.done_event.wait, 0.5)
            rc = receipt(seq, prompt_sha)
            return JSONResponse({
                "id": f"certus-{seq.sid}", "object": "chat.completion",
                "created": created, "model": model_name,
                "choices": [{"index": 0, "message": {
                    "role": "assistant", "content": seq.text},
                    "finish_reason": "stop" if seq.n_out < max_tokens
                    else "length"}],
                "usage": {"prompt_tokens": len(seq.prompt_ids),
                          "completion_tokens": seq.n_out,
                          "total_tokens": len(seq.prompt_ids) + seq.n_out},
                "certus": json.loads(base64.b64decode(rc)),
            }, headers={"X-Certus-Receipt": rc})

        async def gen():
            pos = 0
            prev_text = ""
            while True:
                if seq.finished:
                    break
                if len(seq.out_queue) > pos + 8 or (seq.finished is False and
                                                    time.monotonic() - seq.created > 2):
                    pass
                await asyncio.sleep(0.004)
                if len(seq.out_queue) != pos:
                    text = tok.decode(seq.out_queue, skip_special_tokens=True)
                    delta = text[len(prev_text):]
                    if delta:
                        chunk = {"id": f"certus-{seq.sid}",
                                 "object": "chat.completion.chunk",
                                 "created": created, "model": model_name,
                                 "choices": [{"index": 0,
                                              "delta": {"content": delta},
                                              "finish_reason": None}]}
                        yield f"data: {json.dumps(chunk)}\n\n".encode()
                    prev_text = text
                    pos = len(seq.out_queue)
            text = tok.decode(seq.out_queue, skip_special_tokens=True)
            delta = text[len(prev_text):]
            if delta:
                chunk = {"id": f"certus-{seq.sid}",
                         "object": "chat.completion.chunk",
                         "created": created, "model": model_name,
                         "choices": [{"index": 0, "delta": {"content": delta},
                                      "finish_reason": "stop"}],
                         "usage": {"prompt_tokens": len(seq.prompt_ids),
                                   "completion_tokens": seq.n_out}}
                yield f"data: {json.dumps(chunk)}\n\n".encode()
            ext = {"id": f"certus-{seq.sid}", "certus": json.loads(
                base64.b64decode(receipt(seq, prompt_sha)))}
            yield f"data: {json.dumps(ext)}\n\n".encode()
            yield b"data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"X-Certus-Receipt":
                                          receipt(seq, prompt_sha)})

    return app
