# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A compressed layer's kernels between its GEMMs and its attention, as one launch per layer of a verify step.

C4 layers (``gfx950/c4_post_gemm.cuh``): the q/kv norm + RoPE with the SWA ring store, the indexer's q RoPE +
Hadamard + fp4 quant, and both compressors' launches (``compress.py``). C128 layers (``c128_post_gemm.cuh``): the
q/kv store and the compressor's launch. Each role is its original kernel's code on the same operands: bitwise,
checked (outputs, cache rows, state) at the first eager call of each.

SGLang's ``_forward_prepare`` runs inside a window: the calls hand their arguments here and get their outputs'
buffers back, and the launch runs once all are in (C4: right before the indexer's logits read them; C128: at the
compressor). On a C4 layer the compressor runs at the start of the indexer instead of after it, so that its call is
in before the logits (it reads only x and its own state). Anything still held when the window closes runs as it
would have."""

from __future__ import annotations

import torch

from aklr.plugins.sglang.monokernels.deepseek_v4_pro.glue import (
    agreed,
    compress,
    load,
    refused,
    route,
    routed,
)

C4, C128 = "c4_post_gemm", "c128_post_gemm"

SGLANG_READS = {
    "srt/models/deepseek_v4.py": (
        # the call order the window relies on: the q/kv store, then the indexer, then the compressor
        "            if self.indexer is not None:",
        "            if self.compressor is not None:\n",
        # the store's module is looked up at the call, by keyword
        "from sglang.kernels.ops.attention.fused_qk_norm_rope_store import (\n                fused_qk_norm_rope_swa_store,",
        "q = fused_qk_norm_rope_swa_store(\n                q=q,",
        "attn_backend.forward_core_compressor(\n                        x,\n                        forward_batch,\n"
        "                        self.layer_id,\n                        self.compressor,",
    ),
    "srt/layers/attention/dsv4/indexer.py": (
        # the indexer's q quant and logits, through these module names, the logits after the q and its compressor
        "q_fp4, q_scale = aiter_q_indexer_fp4(",
        "logits = aiter_fp4_paged_mqa_logits(",
        "q, weights = c4_indexer.compute_q(q_lora, positions, weights, q_lora_quant)\n        if not skip_compressor:",
    ),
    # what aiter_q_indexer_fp4 launches, for the held call run on its own
    "kernels/ops/attention/dsv4/fp4_indexer_hip.py": (
        "aiter.rope_rotate_activation(\n        q_fp4,\n        q,\n        cos,\n        sin,\n        positions,\n"
        "        rope_dim=_ROPE_DIM,\n        out_scale=q_scale,\n        group_size=_GROUP_SIZE,\n"
        "        shuffle_scale=True,\n        do_rotate_act=True,",
    ),
}

_ORIG: dict = {}  # the SGLang functions the window holds calls of


class _Window:
    def __init__(self, layer, x, forward_batch, backend):
        self.layer, self.x, self.forward_batch, self.backend = layer, x, forward_batch, backend
        self.ratio = layer.compress_ratio
        self.qk = None  # fused_qk_norm_rope_swa_store's kwargs
        self.iq = None  # ((q, cos, sin, positions), q_fp4, q_scale)
        self.ci = None  # compress.py calls: the indexer compressor's, the compressor's
        self.cm = None
        self.compressor = "pending"  # C4: the compressor moves to the start of the indexer


_W: list[_Window] = []


def _window() -> _Window | None:
    return _W[-1] if _W else None


def _qk_args(qk: dict) -> tuple:
    return (
        qk["q"], qk["kv"], qk["kv_norm_weight"], qk["cos_cache"].reshape(-1, 32), qk["sin_cache"].reshape(-1, 32),
        qk["positions"], qk["q_out"].view(torch.uint8), qk["q_rope_out"], qk["swa_cache"].view(torch.uint8),
        qk["swa_rope_cache"], qk["swa_loc"], float(qk["kv_rms_eps"]),
    )  # fmt: skip


def _c_args(c: dict) -> tuple:
    return (c["kv_score_buffer"], c["kv_score_input"], c["out"], c["ape"], *c["plan"][1:3], *c["store"])


def _c4_launch(w: _Window) -> None:
    (q, cos, sin, positions), q_fp4, q_scale = w.iq
    iq = (q.contiguous().view(-1, q.shape[-1]), cos, sin, positions, q_fp4.view(torch.uint8), q_scale)
    load("c4_post_gemm.cuh", "C4PostGemm::run").run(*_qk_args(w.qk), *iq, *_c_args(w.ci), *_c_args(w.cm))


def _c128_launch(qk: dict, c: dict) -> None:
    counters = compress.store_counters(c["out"].device, c["plan"][1].shape[0])
    load("c128_post_gemm.cuh", "C128PostGemm::run").run(*_qk_args(qk), *_c_args(c), counters)


def _separate(w: _Window) -> None:
    """Every held call as SGLang (and compress.py) would have run it."""
    if w.qk is not None:
        _ORIG["qk"](**w.qk)
    if w.iq is not None:
        import aiter
        from sglang.kernels.ops.attention.dsv4 import fp4_indexer_hip as f

        (q, cos, sin, positions), q_fp4, q_scale = w.iq
        aiter.rope_rotate_activation(
            q_fp4, q, cos, sin, positions,
            rope_dim=f._ROPE_DIM, out_scale=q_scale, group_size=f._GROUP_SIZE, shuffle_scale=True, do_rotate_act=True,
        )  # fmt: skip
    for c in (w.ci, w.cm):
        if c is not None:
            compress.launch(c)


def _written(w: _Window) -> list[torch.Tensor]:
    qk = w.qk
    loc = qk["swa_loc"].long().clamp(min=0)
    out = [
        qk["q_out"].clone(),
        qk["q_rope_out"].clone(),
        qk["swa_cache"].view(torch.uint8)[loc],
        qk["swa_rope_cache"][loc],
    ]
    if w.iq is not None:
        out += [w.iq[1].view(torch.uint8).clone(), w.iq[2].clone()]
    for c in (w.ci, w.cm):
        if c is not None:
            out += compress.written(c)
    return out


def _why(w: _Window, fused) -> str | None:
    """Whether the launch writes what the separate calls write, from the same state."""
    calls = [c for c in (w.ci, w.cm) if c is not None]
    for c in calls:
        compress.fill_state(c)
    states = [c["kv_score_buffer"].clone() for c in calls]
    _separate(w)
    want = _written(w)
    for c, s in zip(calls, states):
        c["kv_score_buffer"].copy_(s)
    fused()
    bad = [i for i, (a, b) in enumerate(zip(want, _written(w))) if not torch.equal(a, b)]
    return f"outputs {bad} differ from the separate kernels'" if bad else None


def _own_rows(qk: dict) -> dict:
    """``qk`` storing to SWA rows of its own, apart from the compressor's (``compress.one_request``: the pool's
    last rows): the warm-up's tokens share their ring rows."""
    rows = qk["swa_loc"].shape[0]
    first = qk["swa_cache"].shape[0] - 2 * rows
    loc = torch.arange(first, first + rows, device=qk["swa_loc"].device, dtype=qk["swa_loc"].dtype)
    return {**qk, "swa_loc": loc}


def _why_c4(w: _Window) -> str | None:
    """``_why`` with the compressors cut to one request (``compress.one_request``) and rows of their own."""
    probe = _Window.__new__(_Window)
    probe.qk, probe.iq = _own_rows(w.qk), w.iq
    probe.ci, probe.cm = compress.one_request(w.ci), compress.one_request(w.cm)
    return _why(probe, lambda: _c4_launch(probe))


def _why_c128(qk: dict, c: dict) -> str | None:
    probe = _Window.__new__(_Window)
    probe.qk, probe.iq, probe.ci, probe.cm = _own_rows(qk), None, None, compress.one_request(c)
    return _why(probe, lambda: _c128_launch(probe.qk, probe.cm))


def _flush() -> None:
    """C4: the launch, before the indexer's logits read its outputs."""
    w = _window()
    if w is None or w.ratio != 4 or all(t is None for t in (w.qk, w.iq, w.ci, w.cm)):
        return
    try:
        whole = all(t is not None for t in (w.qk, w.iq, w.ci, w.cm))
        if whole and agreed(C4, lambda: _why_c4(w)):
            _c4_launch(w)
        else:
            _separate(w)
    finally:
        w.qk = w.iq = w.ci = w.cm = None


def _take(c: dict) -> bool:
    """compress.py's hook: takes a compressor's launch into the layer's."""
    w = _window()
    if w is None or c["ratio"] != w.ratio:
        return False
    if w.ratio == 4:
        key = "ci" if c["head_dim"] == 128 else "cm"
        if getattr(w, key) is not None:
            return False
        setattr(w, key, c)
        return True
    qk = w.qk
    if qk is None:
        return False
    if not agreed(C128, lambda: _why_c128(qk, c)):
        return False
    w.qk = None
    _c128_launch(qk, c)
    return True


def _prepare(orig, layer, x, positions, forward_batch, attn_backend, *args, **kwargs):
    ratio = layer.compress_ratio
    if (
        not routed()
        or ratio not in (4, 128)
        or refused(C4 if ratio == 4 else C128)
        or not forward_batch.forward_mode.is_target_verify()
    ):
        return orig(layer, x, positions, forward_batch, attn_backend, *args, **kwargs)
    w = _Window(layer, x, forward_batch, attn_backend)
    _W.append(w)
    try:
        out = orig(layer, x, positions, forward_batch, attn_backend, *args, **kwargs)
        _flush()
        if w.qk is not None:
            _ORIG["qk"](**w.qk)
        return out
    finally:
        _W.pop()


def _qk_store(orig, **kw):
    w = _window()
    if w is None or w.qk is not None or kw.get("q_out") is None or kw.get("q_rope_out") is None:
        return orig(**kw)
    w.qk = kw
    return kw["q_out"]


def _q_indexer(orig, q, cos, sin, positions):
    w = _window()
    if w is None or w.ratio != 4 or w.iq is not None:
        return orig(q, cos, sin, positions)
    import aiter
    from sglang.kernels.ops.attention.dsv4 import fp4_indexer_hip as f

    positions = positions.to(device=q.device, dtype=torch.int64).contiguous()
    q_fp4 = torch.empty((q.shape[0], f._HEADS, f._HEAD_DIM // 2), dtype=aiter.dtypes.fp4x2, device=q.device)
    q_scale = torch.empty((q.shape[0], *f._Q_SCALE_SHAPE), dtype=torch.uint8, device=q.device)
    w.iq = ((q, cos, sin, positions), q_fp4, q_scale)
    return q_fp4, q_scale


def _logits(orig, *args, **kwargs):
    _flush()
    return orig(*args, **kwargs)


def _indexer(orig, indexer, *args, **kwargs):
    w = _window()
    if w is not None and w.ratio == 4 and w.compressor == "pending" and indexer is w.layer.indexer:
        w.compressor = "running"
        w.backend.forward_core_compressor(w.x, w.forward_batch, w.layer.layer_id, w.layer.compressor)
        w.compressor = "ran"
    return orig(indexer, *args, **kwargs)


def _core_compressor(orig, backend, x, forward_batch, layer_id, compressor):
    w = _window()
    if w is not None and w.compressor == "ran" and compressor is w.layer.compressor:
        w.compressor = "done"
        return None
    return orig(backend, x, forward_batch, layer_id, compressor)


def install() -> None:
    from sglang.kernels.ops.attention import fused_qk_norm_rope_store
    from sglang.srt.layers.attention.dsv4 import indexer
    from sglang.srt.layers.attention.dsv4.compressor_v2 import CompressorBackendMixin
    from sglang.srt.models.deepseek_v4 import MQALayer

    _ORIG["qk"] = fused_qk_norm_rope_store.fused_qk_norm_rope_swa_store
    route(MQALayer, "_forward_prepare", _prepare)
    route(fused_qk_norm_rope_store, "fused_qk_norm_rope_swa_store", _qk_store)
    route(indexer, "aiter_q_indexer_fp4", _q_indexer)
    route(indexer, "aiter_fp4_paged_mqa_logits", _logits)
    route(indexer.C4Indexer, "forward", _indexer)
    route(CompressorBackendMixin, "forward_core_compressor", _core_compressor)
    compress.DEFER.append(_take)
