# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the contract says, in torch, in float32: vLLM's compressor at ratio 2 (``fused_save_compress_norm``: the
ring, the two pooling formulas, RMSNorm, the V4 record) and its index keys (``k_norm_rope_mxfp4_cache``), then
deepseek_v41_mono_index_layer's reference at ratio 2 on the written caches.

The check takes the pools by their decoded values: each record within a step of the reference's (as
deepseek_v41_mono_layer's SWA records), each key value within a code step (a bf16 step of the latent moves a code
of the key), each ring row within a float32 GEMM's rounding; every byte no row writes exact. The selection is
checked on the launch's own keys, the layer on the launch's selection where it differs in near ties."""

import torch

from aklr.plugins.vllm.models.deepseek_v41.index_layer.reference import (
    _E2M1,
    _key_bytes,
    _key_values,
    _selection,
    _selection_failure,
)
from aklr.plugins.vllm.models.deepseek_v41.mono_layer.reference import (
    NOPE,
    MonoLayerReference,
    _bf,
    _ceil_exp,
    _cos_sin,
    _front,
    _pool_failure,
    _pow2,
    _rms_norm,
    _rope,
    _write_records,
)

__all__ = ["INDEX_PAGE", "MAX_KEYS", "RATIO", "RING", "CompressIndexLayerReference"]

RATIO = 2
RING = 8  # a request's ring rows (vLLM's: drafts, the bonus row and the previous row, to a power of two >= 8)
INDEX_PAGE = 128 // RATIO  # keys an index-K page
MAX_KEYS = 16384  # a row's keys at most: vLLM's max_model_len at compress ratio 2
_KEY_ROPE = 64  # the index key's dims RoPE leaves
_GRID = torch.tensor(_E2M1[:8])
_RING_WIDTH = 2.0**-12  # a ring row's error, relative to the row's largest: a float32 GEMM's order over 5120


def _compress(call, normed, ratio):
    """(latent [rows, 512] bf16 values, the rows closing a group, the ring after the step, else None) of vLLM's
    compressor at ``ratio`` on the rows' layer input ``normed``: at ratio 1 each row's projection unpooled."""
    kv_score = normed @ call["comp_wkv_gate"].float().T
    if ratio == 1:
        closes = torch.ones_like(call["positions"], dtype=torch.bool)
        return _bf(_rms_norm(kv_score, call["comp_norm_weight"])), closes, None
    positions, slots = call["positions"].long(), call["comp_state_slots"].long()
    state = call["comp_state"].clone(memory_format=torch.contiguous_format)
    rows = state.flatten(0, 1)[:, 0]
    first = int(slots[0])
    ring_prev = rows[first - first % RING + (first - 1) % RING].clone()  # read before the step's writes
    closes = ((positions + 1) % RATIO == 0) & (slots >= 0)
    pooled = kv_score.new_zeros(len(positions), 512)
    for t in closes.nonzero().flatten().tolist():
        if t == 0:
            kp, sp, kc, sc = ring_prev[:512], ring_prev[512:], kv_score[0, :512], kv_score[0, 512:]
            peak = torch.maximum(sp, sc)
            wp, wc = torch.exp(sp - peak), torch.exp(sc - peak)
            pooled[t] = (kp * wp + kc * wc) / (wp + wc)
        else:
            pair = kv_score[t - 1 : t + 1]
            pooled[t] = (pair[:, :512] * pair[:, 512:].softmax(0)).sum(0)
    live = slots >= 0
    rows[slots[live]] = kv_score[live]
    return _bf(_rms_norm(pooled, call["comp_norm_weight"])), closes, state


def _mxfp4_codes(x):
    """x [rows, 128] in aiter's one-step MXFP4: (value bytes [rows, 64], low nibble the even dim; E8M0 codes [rows,
    4])."""
    groups = x.unflatten(-1, (-1, 32))
    sixth = torch.tensor(1 / 6, dtype=torch.float32, device=x.device)
    code = _ceil_exp(groups.abs().amax(-1, keepdim=True).clamp(min=6 * 2.0**-126) * sixth)
    scaled = (groups * _pow2(254 - code)).clamp(-6, 6).flatten(-2)
    magnitude = scaled.abs()
    step = torch.where(magnitude < 2, 0.5, torch.where(magnitude < 4, 1.0, 2.0))
    rounded = torch.round(magnitude / step) * step
    nibble = (rounded[..., None] == _GRID.to(x.device)).int().argmax(-1) | (torch.signbit(scaled).int() << 3)
    return (nibble[:, ::2] | (nibble[:, 1::2] << 4)).to(torch.uint8), code.squeeze(-1).to(torch.uint8)


def _write_keys(cache, slots, keys):
    """Each row's index key [rows, 128] into aiter's MXFP4 pages at its slot (-1: none)."""
    keep = slots >= 0
    if not keep.any():
        return
    values, codes = _mxfp4_codes(keys[keep])
    at_values, at_codes, at = _key_bytes(cache, slots[keep])
    flat = cache.view(cache.shape[0], -1)
    flat[at, at_values] = values
    flat[at, at_codes] = codes


def _step_rows(call, latent, closes, ratio):
    """(compressed slots, index slots, values [rows, 512] of the records, index keys [rows, 128]) of the rows: a
    closing row not a pad (slot -1) writes group i = p // ratio at its slots of the two caches (pages of 128 //
    ratio keys), else -1."""
    positions = call["positions"].long()
    i = positions // ratio
    page = 128 // ratio
    live = closes & (call["slots"].long() >= 0)
    comp_page, req = call["comp_cache"].shape[1], call["token_to_req"].long()
    comp_slots = call["comp_block_table"].long()[req, i // comp_page] * comp_page + i % comp_page
    index_slots = call["index_block_table"][0].long()[i // page] * page + i % page
    cos, sin = _cos_sin(call["cos_sin"], i * ratio)
    values = torch.cat((latent[:, :NOPE], _rope(latent[:, NOPE:], cos, sin)), dim=-1)
    k = _bf(latent @ call["index_wk"].float().T)
    k = _bf(_rms_norm(k, call["index_k_norm_weight"]))
    keys = torch.cat((k[:, :_KEY_ROPE], _bf(_rope(k[:, _KEY_ROPE:], cos, sin))), dim=-1)
    none = torch.full_like(i, -1)
    return torch.where(live, comp_slots, none), torch.where(live, index_slots, none), values, keys


def _written(calls, rank, ratio):
    """rank's call with its step's writes: (call with comp_cache, index_k and comp_state (ratio 2) updated, the
    written compressed, index and ring slots (ratio 2, else None))."""
    call = calls[rank]
    seam = _front(calls, rank)[0]
    latent, closes, state = _compress(call, seam[4], ratio)
    comp_slots, index_slots, values, keys = _step_rows(call, latent, closes, ratio)
    comp_cache = call["comp_cache"].clone(memory_format=torch.contiguous_format)
    _write_records(comp_cache, comp_slots, values)
    index_k = call["index_k"].clone(memory_format=torch.contiguous_format)
    _write_keys(index_k, index_slots, keys)
    if state is None:
        return {**call, "comp_cache": comp_cache, "index_k": index_k}, (comp_slots, index_slots, None)
    updated = {**call, "comp_cache": comp_cache, "index_k": index_k, "comp_state": state}
    return updated, (comp_slots, index_slots, call["comp_state_slots"].long())


def _key_failure(actual, expected, slots):
    """Why actual, the index cache after the rows' writes, is not expected, or None: each key at slots (-1: none)
    within a code step of the reference's (at the larger of the two's scales), every other byte exact."""
    slots = slots[slots >= 0]
    untouched = torch.ones_like(expected.reshape(expected.shape[0], -1), dtype=torch.bool)
    if len(slots):
        at_values, at_codes, at = _key_bytes(expected, slots)
        untouched[at, at_values] = False
        untouched[at, at_codes] = False
    if not actual.reshape(untouched.shape)[untouched].equal(expected.reshape(untouched.shape)[untouched]):
        return "a byte no row writes changed"
    if not len(slots):
        return None
    (got, got_scale), (want, want_scale) = _key_values(actual, slots), _key_values(expected, slots)

    def step(v, scale):
        m = v.abs() / scale
        return torch.where(m < 2, 0.5, torch.where(m < 4, 1.0, 2.0)) * scale

    ok = (got - want).abs() <= torch.maximum(step(got, got_scale), step(want, want_scale))
    if ok.all():
        return None
    r, c = (~ok).nonzero()[0].tolist()
    return f"{int((~ok).sum())} key values past a code step; the first: slot {int(slots[r])} dim {c}"


def _ring_failure(actual, expected, slots):
    """Why actual, the ring after the rows' writes, is not expected, or None: each row at slots (-1: none) within a
    float32 GEMM's rounding of the reference's, every other row exact."""
    got, want = actual.flatten(0, 1)[:, 0], expected.flatten(0, 1)[:, 0]
    slots = slots[slots >= 0]
    written = torch.zeros(want.shape[0], dtype=torch.bool, device=want.device)
    written[slots] = True
    if not got[~written].equal(want[~written]):
        return "a ring row no row writes changed"
    error = (got[slots] - want[slots]).abs()
    if (error <= _RING_WIDTH * want[slots].abs().amax(-1, keepdim=True)).all():
        return None
    return f"ring rows past the GEMM's rounding: {float(error.max())}"


def _same_sets(got, want):
    return all(
        torch.equal(g[g >= 0].sort().values, w[w >= 0].sort().values) for g, w in zip(got, want, strict=True)
    )


class CompressIndexLayerReference(MonoLayerReference):
    """The layer on every rank: each rank's compressor and key writes, its selection on its keys, then
    deepseek_v41_mono_layer's reference at the source's ratio on that selection and the written compressed cache."""

    ratio = RATIO

    def reference(self, calls, rank):
        written = [_written(calls, r, self.ratio) for r in range(len(calls))]
        steps = [w[0] for w in written]
        selections = [_selection(steps, r, self.ratio) for r in range(len(steps))]
        layered = [
            {**c, "ratio": self.ratio, "topk_indices": s[0]} for c, s in zip(steps, selections, strict=True)
        ]
        expected = dict(super().reference(layered, rank))
        comp_slots, index_slots, ring_slots = written[rank][1]
        topk, scores = selections[rank]
        expected["layer_on"] = lambda taken: super(CompressIndexLayerReference, self).reference(
            [{**c, "topk_indices": taken.to(c["positions"].device)} for c in layered], rank
        )
        # the selection on the launch's own keys (the shared index cache: every rank's alike)
        expected["select_on"] = lambda index_k: _selection(
            [{**c, "index_k": index_k.to(c["positions"].device)} for c in steps], rank, self.ratio
        )
        return expected | {
            "topk_indices": topk,
            "scores": scores,
            "comp_cache": steps[rank]["comp_cache"],
            "index_k": steps[rank]["index_k"],
            "comp_state": steps[rank].get("comp_state"),
            "pool_slots": (comp_slots, index_slots, ring_slots),
        }

    def check(self, outputs, expected, schema):
        comp_slots, index_slots, ring_slots = expected["pool_slots"]
        checks = [
            ("comp_cache", _pool_failure(outputs["comp_cache"], expected["comp_cache"], comp_slots)),
            ("index_k", _key_failure(outputs["index_k"], expected["index_k"], index_slots)),
        ]
        if ring_slots is not None:
            checks.append(
                ("comp_state", _ring_failure(outputs["comp_state"], expected["comp_state"], ring_slots))
            )
        failures = {name: why for name, why in checks if why is not None}
        if failures:
            return failures
        topk, scores = expected["select_on"](outputs["index_k"])
        why, _ = _selection_failure(outputs["topk_indices"], {"topk_indices": topk, "scores": scores})
        if why is None:
            why = self.pool_failure(outputs, scores, expected)
        if why is not None:
            return {"topk_indices": why}
        if not _same_sets(outputs["topk_indices"].to(topk.device), expected["topk_indices"]):
            expected = {**expected, **expected["layer_on"](outputs["topk_indices"])}
        written = {
            n: expected[n] for n in ("comp_cache", "index_k", "comp_state", "topk_indices") if n in outputs
        }
        return super().check({**outputs, **written}, expected, schema)

    def pool_failure(self, outputs, scores, expected):
        """Why the launch's other outputs of its selection (its keys scored ``scores``) are not the contract's, or
        None."""
        return None
