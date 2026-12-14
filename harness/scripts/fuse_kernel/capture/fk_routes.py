"""Served routing, taken where the framework picks a MoE layer's experts, inside CUDA graphs as outside them.

Put this directory first on the server's PYTHONPATH and set

    FK_ROUTES="<output directory>[;<slots>[;<width>[;<every k-th layer>]]]"

Every process that imports a known router (`TARGETS`) then appends, on each routing call, the call's top-k expert
ids and weights to a ring on the GPU (`slots` calls, 16384 by default, of up to `width` ids, 2048: a decode step's
rows times top-k; a longer prefill call is cut and kept out of the samples) with one small kernel: the kernel is captured
into the graph like the router's own, so a replay records the experts it routed to, at the rows the graph serves,
and nothing else about the step changes (no eager run: an eager server batches and pads its steps otherwise). A
thread copies the new slots to the host four times a second on its own stream (one request at 5.6 ms a step and
43 routers makes 7700 calls a second) and writes, per call,

    <layer> <rows> <top-k> <experts> <distinct experts> <rows of the most loaded expert>

to <output>/<pid>.routes (a layer is a router object, numbered in the order the process first called it, which is
the model's order). For drivers that need the served routing itself it keeps KEEP steps a (layer, rows), after the
first SKIP (a graph's warm-ups route dummy tokens), in <output>/ids/e<experts>_k<top-k>/r<rows>/<pid>.pt: a list
of {"topk_ids": int32 [rows, k], "topk_weights": float32 [rows, k], "layer", "step", "rows", "experts"}, the k-th
step of every layer at a row count being the same served step. A ring that wraps before the thread reads it loses
calls; the thread logs how many. The kernel is a launch a routing call (4.6 us on MI355X: 1% of a 18.8 ms step at
43 routers); a run that must stay closer to the served step records every k-th layer only, the others launch nothing.

A whole-layer kernel that routes inside itself (a monokernel) calls no router: serve the rows it takes without it
(routing depends on the tokens only); the router calls then show up here. A framework's own decode glue can do the
same: vLLM 0.35's MiniMax-M3 glue takes the pure-decode steps of 24-192 rows (its FlyDSL widths) and routes inside
them, so the 12-12 daily routes run recorded 25948 calls a layer at 8 rows (c1), 2871 at 384 (c48), and one at 64 and
at 128 (c8, c16). `serve_trace.sh --glue-off 1` serves with vLLM's routed-expert capture on, under which that glue
steps aside: routes only, that server's times are not serving's. A width the daily serves with too few calls here is
missing (`fuse_kernel routes --widths`), never filled in from its neighbours.
"""

from __future__ import annotations

import functools
import os
import sys
import threading
import time

# module -> (class, method, (top-k ids, top-k weights) from the method's return value, the router logits from its
# arguments)
TARGETS = {
    "vllm.model_executor.layers.fused_moe.router.fused_moe_router": (
        "FusedMoERouter",
        "select_experts",
        lambda out: (out[1], out[0]),
        lambda args, kwargs: kwargs.get("router_logits", args[1] if len(args) > 1 else None),
    ),
    "sglang.srt.layers.moe.topk": (  # not yet run on a server: check its .routes before trusting it
        "TopK",
        "forward",
        lambda out: (out.topk_ids, out.topk_weights),
        lambda args, kwargs: kwargs.get("router_logits", args[1] if len(args) > 1 else None),
    ),
}
KEEP = 20  # steps a (layer, rows) whose ids and weights are kept
SKIP = (
    5  # the first calls a (layer, rows) left out of what is kept: a graph's warm-up runs route dummy tokens
)


def _kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def record(
        ids,
        weights,
        n,
        ring,
        wring,
        head,
        counter,
        layer,
        rows,
        topk,
        experts,
        width: tl.constexpr,
        slots,
        block: tl.constexpr,
    ):
        c = tl.load(counter)
        slot = c % slots
        for start in range(0, width, block):
            offs = start + tl.arange(0, block)
            v = tl.load(ids + offs, mask=offs < n, other=-1)
            tl.store(ring + slot * width + offs, v.to(tl.int16), mask=offs < width)
            w = tl.load(weights + offs, mask=offs < n, other=0.0)
            tl.store(wring + slot * width + offs, w.to(tl.float32), mask=offs < width)
        tl.store(head + slot * 4 + 0, layer)
        tl.store(head + slot * 4 + 1, rows)
        tl.store(head + slot * 4 + 2, topk)
        tl.store(head + slot * 4 + 3, experts)
        tl.store(counter, c + 1)

    return record


class Recorder:
    def __init__(self, out: str, slots: int, width: int, every: int = 1):
        self.out, self.slots, self.width, self.every = out, slots, width, max(every, 1)
        self.layers: dict[int, int] = {}
        self.ring = self.head = self.counter = None
        self.kernel = None
        self.read = 0
        self.lost = 0
        self.kept: dict[tuple[int, int, int], list] = {}
        self.seen: dict[tuple[int, int], int] = {}
        self.lock = threading.Lock()
        self.capturing = 0
        self.stream = None

    def _setup(self, device) -> None:
        import torch

        self.ring = torch.full((self.slots, self.width), -1, dtype=torch.int16, device=device)
        self.wring = torch.zeros((self.slots, self.width), dtype=torch.float32, device=device)
        self.head = torch.zeros((self.slots, 4), dtype=torch.int32, device=device)
        self.counter = torch.zeros(1, dtype=torch.int64, device=device)
        self.kernel = _kernel()
        self.stream = torch.cuda.Stream(device=device)
        self._guard_captures(torch)
        os.makedirs(self.out, exist_ok=True)
        threading.Thread(target=self._drain, daemon=True, name="fk-routes").start()

    def _guard_captures(self, torch) -> None:
        """A graph capture in global mode fails on any other thread's CUDA call in the meantime (a copy, an
        allocation: hipErrorStreamCaptureUnsupported, and the server dies): count the captures under `lock`, which
        the reader holds while it touches the GPU, so a capture waits for a read to end and a read skips a capture."""
        graph = torch.cuda.CUDAGraph
        begin, end = graph.capture_begin, graph.capture_end
        recorder = self

        def capture_begin(self, *args, **kwargs):
            with recorder.lock:
                recorder.capturing += 1
            try:
                return begin(self, *args, **kwargs)
            except BaseException:
                with recorder.lock:
                    recorder.capturing -= 1
                raise

        def capture_end(self, *args, **kwargs):
            try:
                return end(self, *args, **kwargs)
            finally:
                with recorder.lock:
                    recorder.capturing -= 1

        graph.capture_begin, graph.capture_end = capture_begin, capture_end

    def record(self, router, picked, logits) -> None:
        import torch

        ids, weights = picked

        if self.kernel is None:
            if (
                torch.cuda.is_current_stream_capturing()
            ):  # set up outside a capture, or the graph would own the ring
                print("[fk routes] first routing call inside a graph capture: not recorded", file=sys.stderr)
                return
            self._setup(ids.device)
        layer = self.layers.setdefault(id(router), len(self.layers))
        if layer % self.every:
            return
        ids, weights = ids.contiguous(), weights.contiguous()
        rows, topk = (ids.shape[0], ids.shape[1]) if ids.dim() == 2 else (ids.numel(), 1)
        experts = int(logits.shape[-1]) if torch.is_tensor(logits) else -1
        n = min(ids.numel(), self.width)
        self.kernel[(1,)](
            ids,
            weights,
            n,
            self.ring,
            self.wring,
            self.head,
            self.counter,
            layer,
            rows,
            topk,
            experts,
            width=self.width,
            slots=self.slots,
            block=1024,
        )

    def _drain(self) -> None:
        import torch

        path = os.path.join(self.out, f"{os.getpid()}.routes")
        while True:
            time.sleep(0.25)
            try:
                with self.lock:  # no GPU call while a graph is captured (see _guard_captures)
                    if self.capturing:
                        continue
                    with torch.cuda.stream(self.stream):
                        end = int(self.counter.to("cpu", non_blocking=False)[0])
                        if end <= self.read:
                            continue
                        if end - self.read > self.slots:
                            self.lost += end - self.read - self.slots
                            print(
                                f"[fk routes] the ring wrapped: {self.lost} calls lost so far",
                                file=sys.stderr,
                            )
                            self.read = end - self.slots
                        picks = [i % self.slots for i in range(self.read, end)]
                        index = torch.tensor(picks, device=self.ring.device)
                        head = self.head.index_select(0, index).to("cpu")
                        ring = self.ring.index_select(0, index).to("cpu")
                        wring = self.wring.index_select(0, index).to("cpu")
                self.read = end
                lines, touched = [], set()
                for h, r, w in zip(head.tolist(), ring, wring):
                    layer, rows, topk, experts = h
                    whole = rows * topk <= self.width
                    ids = r[: min(rows * topk, self.width)].to(torch.int64)
                    if not (ids >= 0).any():
                        continue
                    counts = torch.bincount(ids[ids >= 0])
                    lines.append(
                        f"{layer} {rows} {topk} {experts} {int((counts > 0).sum())} {int(counts.max())}\n"
                    )
                    seen = self.seen[layer, rows] = self.seen.get((layer, rows), 0) + 1
                    bucket = self.kept.setdefault((experts, topk, rows), [])
                    if whole and SKIP < seen <= SKIP + KEEP:
                        bucket.append(
                            {
                                "topk_ids": ids.view(rows, topk).to(torch.int32).clone(),
                                "topk_weights": w[: rows * topk].view(rows, topk).clone(),
                                "layer": layer,
                                "step": seen - SKIP - 1,
                                "rows": rows,
                                "experts": experts,
                            }
                        )
                        touched.add((experts, topk, rows))
                with open(path, "a") as f:
                    f.writelines(lines)
                for experts, topk, rows in touched:  # one file a process and (experts, top-k, rows)
                    where = os.path.join(self.out, "ids", f"e{experts}_k{topk}", f"r{rows}")
                    os.makedirs(where, exist_ok=True)
                    torch.save(self.kept[experts, topk, rows], os.path.join(where, f"{os.getpid()}.pt"))
            except Exception as error:  # noqa: BLE001 -- a capture never breaks the server
                print(f"[fk routes] {type(error).__name__}: {error}", file=sys.stderr)


def install() -> None:
    import importlib.abc
    import importlib.util

    fields = os.environ["FK_ROUTES"].split(";")
    recorder = Recorder(
        fields[0],
        int(fields[1]) if len(fields) > 1 and fields[1] else 16384,
        int(fields[2]) if len(fields) > 2 and fields[2] else 2048,
        int(fields[3]) if len(fields) > 3 and fields[3] else 1,
    )

    def patch(module, cls_name, method, pick_ids, pick_logits):
        cls = getattr(module, cls_name)
        original = getattr(cls, method)

        # its signature the original's (functools.wraps): a route that checks the callee's parameters, AKLR's own on
        # the same router, reads the framework's
        @functools.wraps(original)
        def wrapped(self, *args, **kwargs):
            out = original(self, *args, **kwargs)
            try:
                recorder.record(self, pick_ids(out), pick_logits(args, kwargs))
            except Exception as error:  # noqa: BLE001
                print(f"[fk routes] {type(error).__name__}: {error}", file=sys.stderr)
            return out

        setattr(cls, method, wrapped)

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname not in TARGETS:
                return None
            sys.meta_path.remove(self)
            try:
                spec = importlib.util.find_spec(fullname)
            finally:
                sys.meta_path.insert(0, self)
            if spec is None or spec.loader is None:
                return spec
            run = spec.loader.exec_module

            def exec_module(module, _run=run, _name=fullname):
                _run(module)
                patch(module, *TARGETS[_name])

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, Finder())
