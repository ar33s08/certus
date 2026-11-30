"""Certus engine: static-slot continuous batching over graph-pinned decode.

One background thread owns the GPU hot loop:
  admit arrivals (eager prefill) -> replay graph[active] -> harvest tokens
  -> retire finished seqs -> compact slots -> repeat.

No allocation happens in the loop. All per-seq state lives in preallocated
device tensors mutated in place, which keeps every CUDA graph valid for the
lifetime of the process.
"""

from __future__ import annotations

import collections
import threading
import time

import torch

from .config import EngineConfig
from .model import CertusModel


class SeqState:
    __slots__ = ("sid", "prompt_ids", "max_tokens", "temperature", "slot",
                 "out_queue", "loop", "done_event", "text", "n_out", "finished",
                 "created", "first_tok_at", "eos_ids", "kind", "alloc")

    def __init__(self, sid, prompt_ids, max_tokens, temperature, loop):
        self.sid = sid
        self.prompt_ids = prompt_ids
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.slot = -1
        self.out_queue = []          # list of token ids (step thread appends)
        self.loop = loop             # asyncio loop for wakeups (may be None)
        self.done_event = threading.Event()
        self.text = None
        self.n_out = 0
        self.finished = False
        self.created = time.monotonic()
        self.first_tok_at = None
        self.eos_ids = ()
        self.kind = "greedy"
        self.alloc: list[int] = []


class CertusEngine:
    def __init__(self, cfg: EngineConfig, tokenizer):
        self.cfg = cfg
        self.tok = tokenizer
        self.model = CertusModel(cfg)
        self.model.load()
        dev = self.model.device
        mc = self.model.mc

        self.bs = cfg.block_size
        self.max_blocks = (cfg.max_len + self.bs - 1) // self.bs
        total_blocks = cfg.max_seqs * self.max_blocks + 32
        nl = self.model.mc.num_hidden_layers
        kv_shape = (nl, total_blocks, self.bs, mc.num_key_value_heads,
                    mc.head_dim)
        self.k_cache = torch.zeros(kv_shape, dtype=torch.bfloat16, device=dev)
        self.v_cache = torch.zeros(kv_shape, dtype=torch.bfloat16, device=dev)
        self.free_blocks = collections.deque(range(1, total_blocks))
        # block 0 is reserved as the null block: inactive graph rows write
        # their current-token KV at pos 0 and must land on dead space.
        self.block_table = torch.zeros((cfg.max_seqs, self.max_blocks),
                                       dtype=torch.int32, device=dev)
        self.seqlen = torch.zeros(cfg.max_seqs, dtype=torch.int32, device=dev)
        self.pos_in = torch.zeros(cfg.max_seqs, dtype=torch.int64, device=dev)
        self.tok_in = torch.zeros(cfg.max_seqs, dtype=torch.int64, device=dev)
        self.tok_out = torch.zeros(cfg.max_seqs, dtype=torch.int64, device=dev)
        self.model.set_cache(self.k_cache, self.v_cache, self.block_table, self.bs)

        self.logits_buf = None  # lazily sized [max_seqs, vocab] for sampling family
        self.graphs: dict[tuple[int, bool], torch.cuda.CUDAGraph] = {}
        self.slots: list[SeqState | None] = [None] * cfg.max_seqs
        self.arrivals: collections.deque[SeqState] = collections.deque()
        self._cv = threading.Condition()
        self._stop = threading.Event()
        self._sid = 0
        self.thread: threading.Thread | None = None
        self.metrics = {"prompts": 0, "tokens_out": 0, "steps": 0,
                        "boot_s": 0.0, "errors": 0}
        self._lock = threading.Lock()
        self.started_at = time.monotonic()

    # ---------------- lifecycle ----------------

    def start(self):
        t0 = time.monotonic()
        self._warmup()
        self._capture_all()
        self.metrics["boot_s"] = time.monotonic() - t0
        self.thread = threading.Thread(target=self._loop, daemon=True,
                                       name="certus-step")
        self.thread.start()

    def stop(self):
        self._stop.set()
        with self._cv:
            self._cv.notify_all()

    # ---------------- warmup + capture ----------------

    def _dummy_state(self, n: int):
        torch.manual_seed(0)
        self.tok_in[:n].random_(0, 1000)
        self.pos_in[:n] = torch.arange(n, device=self.model.device)
        self.seqlen[:n] = n + 1
        for s in range(n):
            row = torch.arange(self.max_blocks, dtype=torch.int32,
                               device=self.model.device) + s * self.max_blocks
            self.block_table[s] = row[: self.max_blocks]

    def _warmup(self):
        self._dummy_state(self.cfg.max_seqs)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self.model.decode(self.cfg.max_seqs, self.tok_in, self.pos_in,
                                  self.seqlen, {"token": self.tok_out})
        torch.cuda.current_stream().wait_stream(s)

    def _capture(self, n: int, sampling: bool):
        g = torch.cuda.CUDAGraph()
        lb = self._logits_buf() if sampling else None
        bufs = {"token": self.tok_out}
        with torch.cuda.graph(g):
            self.model.decode(n, self.tok_in, self.pos_in, self.seqlen,
                              bufs, logits_buf=lb)
        self.graphs[(n, sampling)] = g
        return g

    def _capture_all(self):
        self._dummy_state(self.cfg.max_seqs)
        for n in range(1, self.cfg.max_seqs + 1):
            self._capture(n, sampling=False)
        torch.cuda.synchronize()
        self._reset_gpu_state()

    def _logits_buf(self):
        if self.logits_buf is None:
            self.logits_buf = torch.empty(
                (self.cfg.max_seqs, self.model.mc.vocab_size),
                dtype=torch.bfloat16, device=self.model.device)
        return self.logits_buf

    def _reset_gpu_state(self):
        self.tok_in.zero_()
        self.pos_in.zero_()
        self.seqlen.zero_()
        self.block_table.zero_()
        self.tok_out.zero_()

    def _graph_for(self, n: int, sampling: bool) -> torch.cuda.CUDAGraph:
        key = (n, sampling)
        g = self.graphs.get(key)
        if g is None:
            self._capture(n, sampling)
            g = self.graphs[key]
            # capture mutates state; rewind the live slots by one step
            self._restore_after_capture()
        return g

    def _active_count(self) -> int:
        return sum(1 for s in self.slots if s is not None)

    def _restore_after_capture(self):
        # graph capture advanced pos/seqlen of live slots; rewind by the number
        # of decode() invocations capture performed (one).
        n = self._active_count()
        if n == 0:
            self._reset_gpu_state()
            return
        self.pos_in[:n] -= 1
        self.seqlen[:n] -= 1

    # ---------------- admission ----------------

    def submit(self, seq: SeqState) -> None:
        seq.eos_ids = tuple(self.model.mc.eos_token_ids)
        with self._lock:
            self.metrics["prompts"] += 1
        with self._cv:
            self.arrivals.append(seq)
            self._cv.notify()

    def _admit(self):
        """Prefill whatever fits. Returns after draining arrivals or blocks."""
        while self.arrivals:
            seq = self.arrivals[0]
            active = self._active_count()
            if active >= self.cfg.max_seqs:
                return
            need = len(seq.prompt_ids) + seq.max_tokens + 2
            if need > self.cfg.max_len:
                if len(seq.prompt_ids) + 3 > self.cfg.max_len:
                    # prompt alone cannot fit: reject cleanly, never kill the loop
                    self.arrivals.popleft()
                    seq.text = ""
                    seq.n_out = 0
                    seq.finished = True
                    seq.done_event.set()
                    with self._lock:
                        self.metrics["rejected"] = \
                            self.metrics.get("rejected", 0) + 1
                    continue
                seq.max_tokens = max(1, self.cfg.max_len - len(seq.prompt_ids) - 2)
                need = len(seq.prompt_ids) + seq.max_tokens + 2
            blocks = (need + self.bs - 1) // self.bs
            if blocks > self.max_blocks or len(self.free_blocks) < blocks:
                return
            self.arrivals.popleft()
            slot = self.slots.index(None)
            try:
                self._prefill_into(seq, slot)
            except Exception:  # noqa: BLE001 — the loop must survive anything
                for b in seq.alloc or []:
                    self.free_blocks.append(b)
                seq.alloc = []
                seq.text = ""
                seq.n_out = 0
                seq.finished = True
                seq.done_event.set()
                with self._lock:
                    self.metrics["errors"] += 1

    def _prefill_into(self, seq: SeqState, slot: int):
        ids = torch.tensor(seq.prompt_ids, dtype=torch.long, device=self.model.device)
        T = ids.shape[0]
        blocks = (T + seq.max_tokens + 2 + self.bs - 1) // self.bs
        allocated = [self.free_blocks.popleft() for _ in range(blocks)]
        seq.alloc = allocated
        row = torch.tensor(allocated, dtype=torch.int32, device=self.model.device)
        self.block_table[slot, :blocks] = row
        pos_all = torch.arange(T, device=self.model.device)
        write_idx = row.gather(0, pos_all // self.bs) * self.bs + (pos_all % self.bs)
        h = self.model.prefill(ids, 0, None, write_idx)
        logits = self.model.P["lm"](h[-1:])              # [1, vocab]
        first = int(torch.argmax(logits, dim=-1).item())
        seq.slot = slot
        seq.alloc = allocated
        self.slots[slot] = seq
        self.tok_in[slot] = first
        self.pos_in[slot] = T
        self.seqlen[slot] = T + 1
        seq.n_out = 1
        seq.first_tok_at = time.monotonic()
        self._emit(seq, first)

    def _emit(self, seq: SeqState, token: int):
        seq.out_queue.append(token)
        if seq.loop is not None:
            try:
                seq.loop.call_soon_threadsafe(seq.done_event.set)
            except RuntimeError:
                pass

    # ---------------- step loop ----------------

    def _loop(self):
        while not self._stop.is_set():
            self._admit()
            n = self._active_count()
            if n == 0:
                with self._cv:
                    if not self.arrivals and not self._stop.is_set():
                        self._cv.wait(timeout=0.05)
                continue
            sampling = any(s is not None and s.temperature > 0 for s in self.slots[:n])
            g = self._graph_for(n, sampling)
            g.replay()
            with self._lock:
                self.metrics["steps"] += 1
            if sampling:
                toks = self._sample_from_logits(n)
            else:
                toks = self.tok_out[:n].cpu().tolist()
            evicted = False
            for i in range(n):
                seq = self.slots[i]
                if seq is None:
                    continue
                t = toks[i]
                if t in seq.eos_ids:
                    self._finish(seq)
                    self._release(seq.slot)
                    self.slots[i] = None
                    evicted = True
                    continue
                seq.out_queue.append(t)
                seq.n_out += 1
                with self._lock:
                    self.metrics["tokens_out"] += 1
                if seq.n_out >= seq.max_tokens:
                    self._finish(seq)
                    self._release(seq.slot)
                    self.slots[i] = None
                    evicted = True
                else:
                    if seq.loop is not None:
                        try:
                            seq.loop.call_soon_threadsafe(lambda: None)
                        except RuntimeError:
                            pass
            if evicted:
                self._compact()

    def _sample_from_logits(self, n: int) -> list[int]:
        lb = self.logits_buf[:n]
        toks = []
        for i in range(n):
            seq = self.slots[i]
            temp = seq.temperature if seq is not None else 0.0
            if temp <= 0:
                toks.append(int(torch.argmax(lb[i]).item()))
            else:
                p = torch.softmax(lb[i].float() / temp, dim=-1)
                tk = torch.topk(p, 40)
                j = torch.multinomial(tk.values, 1)
                toks.append(int(tk.indices[j].item()))
        self.tok_in[:n].copy_(torch.tensor(toks, dtype=torch.int64,
                                           device=self.model.device))
        return toks

    def _finish(self, seq: SeqState):
        ids = seq.out_queue
        text = self.tok.decode(ids, skip_special_tokens=True)
        seq.text = text
        seq.finished = True
        seq.done_event.set()

    def _release(self, slot: int):
        seq = self.slots[slot]
        for b in seq.alloc:
            self.free_blocks.append(b)
        seq.alloc = []
        self.seqlen[slot] = 0
        self.pos_in[slot] = 0
        self.tok_in[slot] = 0

    def _compact(self):
        """Move active seqs to slots 0..n-1 preserving order; copy device state."""
        order = [i for i, s in enumerate(self.slots) if s is not None]
        for j, i in enumerate(order):
            if i == j:
                continue
            s = self.slots[i]
            s.slot = j
            self.slots[j] = s
            self.slots[i] = None
            self.block_table[j].copy_(self.block_table[i])
            self.block_table[i].zero_()
            self.seqlen[j].copy_(self.seqlen[i])
            self.seqlen[i].zero_()
            self.pos_in[j].copy_(self.pos_in[i])
            self.pos_in[i].zero_()
            self.tok_in[j].copy_(self.tok_in[i])
            self.tok_in[i].zero_()

    # ---------------- stats ----------------

    def stats(self) -> dict:
        alloc = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        return {**self.metrics,
                "active": self._active_count(),
                "queued": len(self.arrivals),
                "free_blocks": len(self.free_blocks),
                "gpu_alloc_gb": round(alloc, 2),
                "gpu_reserved_gb": round(reserved, 2),
                "fp8": self.model.use_fp8,
                "uptime_s": round(time.monotonic() - self.started_at, 1)}
