# SPDX-License-Identifier: Apache-2.0
"""The Qwen3.8-Flash-Next launches on gfx950, host side: the buffers, the step's tensors and the launch sequence
of a verify (and of an MTP draft step), each launch an AKLR op of ``contract.py`` called through ``api.py``.

A verify of R requests x L tokens is 13 launches: layer 0 behind the prelude (the token embedding and the n-gram
history: ``qwen38_verify_entry``), layers 1-3 with layer 1's PLE in front (``qwen38_verify_ple_layers``), then 11
launches of 3 GDN + 1 QSA layers (``qwen38_verify_layers``), the last one followed by the model-level
hyper-connection mixer (``qwen38_verify_last_layers``). Launch i reads the residual streams launch i - 1 wrote, so
the streams alternate between two buffers. A draft step is one launch
(``qwen38_mtp_draft``).

Every buffer but the caches is allocated at construction, before SGLang sizes the KV cache. A launch is an op
call: the op takes the layer's weights, SGLang's pools and the step's tensors by name, and the schema serving the
call compiles at the batch size's first, eager forward (the decode graph runner's warmup); a graph replays the
launches it captured. A launch the op does not serve raises: a captured step cannot fall back.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Optional

import torch

from .contract import GDN_CONV, HC_DIM, HIDDEN

GDN_CONV_DIM = GDN_CONV
NPART = HIDDEN // 16  # sums of squares a row and stream, one a 16 columns
PLE_STATE_LEN = 9
CONV_SLOT_BYTES = GDN_CONV_DIM * 3 * 2  # bf16 [10240, 3] a mamba slot
SSM_SLOT_ELEMENTS = 48 * 128 * 128
PLE_STATE_SLOT_BYTES = HC_DIM * PLE_STATE_LEN * 2
# the checked steps' keys kept (eager steps of new tensors would otherwise grow the set)
EAGER_KEYS = 64

# The SGLang names this module reads, by file under the sglang package (``f(p)``: a
# parameter, ``"x"``: a string literal); test/unit/test_contract.py pins them.
SGLANG_READS = {
    "srt/model_executor/forward_context.py": (
        "get_req_to_token_pool",
        "get_token_to_kv_pool",
    ),
    "srt/mem_cache/memory_pool.py": (
        "req_to_token",
        "req_index_to_mamba_index_mapping",
        "mamba2_layer_cache",
        # aklr: SGLang 0.5.23's request pool hands out the GDN and PLE states by layer
        # id (its KV pool has no layer_router, SGLang 1.0's)
        "short_conv_layer_cache",
        "short_conv_layer_intermediate_cache",
        "conv",
        "temporal",
        "intermediate_ssm",
        "intermediate_conv_window",
        "ngram_pool",
        "get_key_buffer",
        "get_value_buffer",
    ),
    "srt/mem_cache/ple_state_pool.py": (
        "context",
        "intermediate_context",
        "layer_cache",
        "layer_intermediate_cache",
    ),
    "srt/mem_cache/qsa_kv_pool.py": (
        "get_qsa_key_state_buffer",
        "get_qsa_compressed_k_buffer",
        "qsa_rope_position_buffer",
        "qsa_num_request_slots",
    ),
    "srt/model_executor/forward_batch_info.py": (
        "forward_mode",
        "batch_size",
        "input_ids",
        "positions",
        "out_cache_loc",
        "req_pool_indices",
        "seq_lens",
    ),
    # ForwardMode and CaptureHiddenMode, in forward_batch_info.py before forward_mode.py
    "srt/model_executor/forward_mode.py|srt/model_executor/forward_batch_info.py": (
        "is_draft_extend_v2",
        "is_decode",
    ),
}


def no_capture(what: str) -> None:
    """Raise inside a CUDA graph capture: builds, binds and allocations run eagerly."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"Qwen3.8-Flash-Next monokernel: {what} inside a graph capture; the "
            "decode graph runner's eager warmup prepares every batch size first"
        )


def ensure_writable_flydsl_cache() -> None:
    """Point FlyDSL at a writable cache (aiter sets a read-only one)."""
    cur = os.environ.get("FLYDSL_RUNTIME_CACHE_DIR")
    if cur and os.access(cur, os.W_OK):
        return
    path = Path.home() / ".flydsl" / "cache"
    path.mkdir(parents=True, exist_ok=True)
    os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = str(path)


def launch_plans(kinds: list[str]) -> list[tuple[str, list[int]]]:
    """The verify's launches: (layer kinds, layer ids). Layer 0 alone behind the
    prelude, layers 1-3 behind layer 1's PLE, then 3 GDN + 1 QSA a launch."""
    n = len(kinds)
    plans = [(kinds[0], [0]), (",".join(kinds[1:4]), [1, 2, 3])]
    plans += [(",".join(kinds[b : b + 4]), list(range(b, b + 4))) for b in range(4, n, 4)]  # fmt: skip
    return plans


def _step_reasons(fb, pos, R: int, L: int) -> list[str]:
    reasons = []
    for name in ("input_ids", "out_cache_loc", "req_pool_indices", "seq_lens"):
        t = getattr(fb, name)
        if t.dtype != torch.int64:
            reasons.append(f"forward_batch.{name} is {t.dtype}, the kernel reads int64")
    if pos.dtype != torch.int64 or pos.dim() not in (1, 2) or pos.stride(-1) != 1:
        reasons.append(f"positions {pos.dtype} of shape {tuple(pos.shape)}")
    if fb.req_pool_indices.numel() != R:
        reasons.append(f"{fb.req_pool_indices.numel()} request slots for {R} requests")
    if fb.input_ids.numel() != R * L:
        reasons.append(f"{fb.input_ids.numel()} rows for {R} requests x {L} tokens")
    return reasons


def _qsa_buffers(kvp, layer_id: int):
    return (
        kvp.get_key_buffer(layer_id),
        kvp.get_value_buffer(layer_id),
        kvp.get_qsa_key_state_buffer(layer_id),
        kvp.get_qsa_compressed_k_buffer(layer_id),
    )


def _hybrid_pool(kvp):
    """aklr: SGLang 0.5.23's pool of the mamba and PLE states, by layer id: the request
    pool (``HybridReqToTokenPool``), which SGLang's own GDN backend and Qwen4-Exp's PLE
    read them from; 0.5.23's KV pool has no ``layer_router``."""
    from sglang.srt.model_executor.forward_context import get_req_to_token_pool

    return get_req_to_token_pool()


def gdn_cache(kvp, layer_id: int):
    """A GDN layer's conv / SSM states and their verify intermediates."""
    if getattr(kvp, "layer_router", None) is None:  # aklr: SGLang 0.5.23
        return _hybrid_pool(kvp).mamba2_layer_cache(layer_id)
    r = kvp.layer_router.read(layer_id, "state")
    return r.view.mamba2_layer_cache(r.view_layer_id)


def ple_states(kvp, layer_id: int):
    """The PLE short-conv state and its verify intermediate."""
    if getattr(kvp, "layer_router", None) is None:  # aklr: SGLang 0.5.23
        rtp = _hybrid_pool(kvp)
        return rtp.short_conv_layer_cache(layer_id), rtp.short_conv_layer_intermediate_cache(layer_id)
    r = kvp.layer_router.read(layer_id, "short_conv")
    return r.view.layer_cache(r.view_layer_id), r.view.layer_intermediate_cache(r.view_layer_id)


def ring_width(kvp) -> int:
    """Index-key ring slots a request in SGLang's QSA pool."""
    return kvp.qsa_rope_position_buffer.shape[0] // kvp.qsa_num_request_slots


def qsa_cache_reasons(kvp, layer_id: int) -> list[str]:
    k_buf, v_buf, ring, comp = _qsa_buffers(kvp, layer_id)
    reasons = []
    # 4 slots (one group): a verify row past the pending group overwrites one of its
    # members, and a rejected row's key stays there, so the group can later compress
    # with it (as in SGLang's own verify). 8 slots (two groups, sgl-project/sglang#47051)
    # keep every pending member.
    if ring_width(kvp) not in (4, 8):
        reasons.append(f"an index-key ring of {ring_width(kvp)} slots a request")
    for name, b in (("K", k_buf), ("V", v_buf)):  # 64-bit addressed (any pool size)
        if b.dtype != torch.bfloat16 or not b.is_contiguous() or b.shape[-2:] != (2, 256):  # fmt: skip
            reasons.append(
                f"layer {layer_id}: the {name} cache is {b.dtype} "
                f"{tuple(b.shape)}, the kernel writes contiguous bf16 [slots, 2, 256]"
            )
    for name, b in (("index-key ring", ring), ("compressed index keys", comp)):
        if b.dtype != torch.bfloat16:  # aklr: --qsa-indexer-dtype fp8_e4m3
            reasons.append(f"layer {layer_id}: the {name} are {b.dtype}, the kernel reads bf16")
        if not b.is_contiguous() or b.numel() * b.element_size() >= 2**32:
            reasons.append(
                f"layer {layer_id}: the {name} must be contiguous and under 4 GiB (32-bit buffer offsets)"
            )
    return reasons


def cache_reasons(kinds, rtp, kvp, R: int, L: int) -> list[str]:
    """What the kernel assumes of SGLang's caches for a verify of R requests:
    dtypes, layouts, and request slot r owning row r of every verify scratch."""
    reasons = []
    mamba_map = rtp.req_index_to_mamba_index_mapping
    if mamba_map.dtype not in (torch.int32, torch.int64):
        reasons.append(f"the mamba slot map is {mamba_map.dtype}")
    if rtp.req_to_token.dtype != torch.int32:
        reasons.append(f"req_to_token is {rtp.req_to_token.dtype}, not int32")
    ngram = rtp.ngram_pool
    ctx, ictx = ngram.context, ngram.intermediate_context
    if ctx is None or ctx.dtype != torch.int64 or not ctx.is_contiguous() or ctx.shape[1] != 2:  # fmt: skip
        reasons.append("the n-gram context must be contiguous int64 [slots, 2]")
    if (
        ictx is None
        or ictx.dtype != torch.int64
        or ictx.shape[0] < R
        or tuple(ictx.shape[1:]) != (L, 2)
        or not ictx.is_contiguous()
    ):
        reasons.append(
            f"the n-gram intermediate context must be contiguous int64 [>= {R}, {L}, 2] "
            "(the verify scratch of speculative decoding)"
        )
    ssm_dtypes = set()
    for layer_id, kind in enumerate(kinds):
        if kind == "qsa":
            reasons += qsa_cache_reasons(kvp, layer_id)
            continue
        cache = gdn_cache(kvp, layer_id)
        conv, ssm = cache.conv[0], cache.temporal
        ssm_dtypes.add(ssm.dtype)
        if conv.dtype != torch.bfloat16 or not conv.is_contiguous() or conv[0].numel() * 2 != CONV_SLOT_BYTES:
            reasons.append(
                f"layer {layer_id}: the conv state is {conv.dtype} "
                f"{tuple(conv.shape)}, the kernel reads contiguous bf16 "
                f"[slots, {GDN_CONV_DIM}, 3]"
            )
        if (
            ssm.dtype not in (torch.float32, torch.bfloat16)
            or not ssm.is_contiguous()
            or ssm[0].numel() != SSM_SLOT_ELEMENTS
        ):
            reasons.append(
                f"layer {layer_id}: the SSM state is {ssm.dtype} "
                f"{tuple(ssm.shape)}, the kernel reads contiguous f32 or bf16 "
                "[slots, 48, 128, 128]"
            )
        issm = cache.intermediate_ssm
        icw = cache.intermediate_conv_window
        icw = icw[0] if icw else None
        if (
            issm is None
            or icw is None
            or issm.dtype != ssm.dtype
            or not issm.is_contiguous()
            or issm.shape[0] < R
            or issm.shape[1] != L
            or icw.dtype != torch.bfloat16
            or icw.shape[0] < R
            or icw.shape[1] != L
            # SGLang's deduplicated windows on ROCm (the contract's inter_conv)
            or conv_window(icw) is None
        ):
            # under --enable-linear-replayssm-spec SGLang keeps no per-draft state
            reasons.append(
                f"layer {layer_id}: needs the per-draft-token intermediate SSM "
                f"and conv states of {R} requests x {L} tokens, which the "
                "kernel writes"
            )
        if layer_id == 1:
            state, istate = ple_states(kvp, layer_id)
            if (
                istate is None
                or istate.dtype != torch.bfloat16
                or not istate.is_contiguous()
                or istate.shape[0] < R
                or istate.shape[1] != L
                or istate.stride(1) != HC_DIM * PLE_STATE_LEN
            ):
                reasons.append(
                    "layer 1: needs the PLE's intermediate short-conv state, bf16 "
                    f"[>= {R}, >= {L}, {HC_DIM}, {PLE_STATE_LEN}]"
                )
            if (
                state.dtype != torch.bfloat16
                or not state.is_contiguous()
                or state[0].numel() * 2 != PLE_STATE_SLOT_BYTES
            ):
                reasons.append(
                    "layer 1: the PLE short-conv state must be contiguous bf16 "
                    f"[slots, {HC_DIM}, {PLE_STATE_LEN}]"
                )
    if len(ssm_dtypes) > 1:
        reasons.append(f"the GDN layers' SSM states differ in dtype: {ssm_dtypes}")
    return reasons


PLE_LAUNCH = 1  # the launch whose first layer (1) carries the PLE


def _ops():
    from aklr.plugins.sglang.monokernels.qwen38_flash_next import api

    return api


def _launch(op, what: str, **call):
    """``op(**call)``, raising where AKLR does not serve it: a step SGLang routed to the launches cannot fall
    back (a captured graph replays whatever ran at capture). The spec asks ``unserved`` first."""
    from aklr.core.runtime.dispatch import FallbackReason

    out = op(**call)
    if isinstance(out, FallbackReason):
        raise RuntimeError(f"Qwen3.8-Flash-Next monokernel: {what} fell back ({out.value})")
    return out


class _Unserved(Exception):
    """A call AKLR serves no kernel (``_asked``)."""


def _asked(op, what: str, **call):
    """Raise ``_Unserved`` where AKLR would not run ``op(**call)``; launch nothing."""
    reason = op.fallback_reason(**call)
    if reason is not None:
        why = reason.value
        if why == "out_of_contract":
            why += ": " + _mismatches(op, call)
        raise _Unserved(f"{op.__name__} ({what}): {why}")


def _prefixed(prefix: str, tensors: dict) -> dict:
    return {prefix + k: v for k, v in tensors.items()}


def conv_window(icw: torch.Tensor) -> Optional[torch.Tensor]:
    """The physical rows [rows, channels, L + 2] under SGLang's deduplicated verify window view
    ``icw`` [rows, L, channels, 3] (token j's window: columns j .. j + 2), or None for another layout."""
    rows, L, ch, w = icw.shape
    if w != 3 or icw.stride()[1:] != (1, L + 2, 1) or icw.stride(0) != ch * (L + 2):
        return None
    return torch.as_strided(icw, (rows, ch, L + 2), (icw.stride(0), L + 2, 1))


def gdn_tensors(kvp, layer_id: int) -> dict:
    """A GDN layer's states and verify scratch, by the contract's names."""
    cache = gdn_cache(kvp, layer_id)
    return {
        "conv_state": cache.conv[0],
        "ssm_state": cache.temporal,
        "inter_ssm": cache.intermediate_ssm,
        "inter_conv": conv_window(cache.intermediate_conv_window[0]),
    }


def qsa_tensors(kvp, layer_id: int) -> dict:
    """A QSA layer's caches, by the contract's names."""
    k, v, ring, comp = _qsa_buffers(kvp, layer_id)
    return {"k_cache": k, "v_cache": v, "index_ring": ring, "index_comp": comp}


class VerifyRunner:
    """Target verify of R <= ``max_reqs`` requests x L tokens (topk 1): the whole model, the embedding to the
    final mixer, in 13 launches."""

    def __init__(
        self,
        *,
        kinds: list[str],
        layers: dict,
        final: dict,
        ngram: dict,
        embed_w: torch.Tensor,
        cos_sin,
        ntok: int,
        max_reqs: int,
        eos_token_id: int,
        device,
    ):
        ensure_writable_flydsl_cache()
        self.kinds, self.layers, self.final, self.ngram = kinds, layers, final, ngram
        self.embed_w = embed_w
        self.cos_sin = cos_sin  # () -> SGLang's bf16 RoPE table (a cached cast)
        self.L, self.max_reqs = int(ntok), int(max_reqs)
        self.eos_token_id = int(eos_token_id)
        self.plans = launch_plans(kinds)
        S = self.max_reqs * self.L
        bf16 = dict(dtype=torch.bfloat16, device=device)
        self.h_bufs = [torch.empty(S, HC_DIM, **bf16) for _ in range(2)]
        self.emb_buf = torch.empty(S, HIDDEN, **bf16)
        self.x_buf = torch.empty(S, HIDDEN, **bf16)
        self._checked: set = set()
        # every RoPE table a graph's launches read: SGLang replaces its cached bf16 cast when the table grows,
        # and a graph still reads the old one
        self._held: dict = {}

    def step_tensors(self, fb, pos) -> dict:
        """The step's tensors every launch takes, and SGLang's pools checked once a batch size and buffers."""
        from sglang.srt.model_executor.forward_context import get_req_to_token_pool, get_token_to_kv_pool

        rtp, kvp = get_req_to_token_pool(), get_token_to_kv_pool()
        R = int(fb.batch_size)
        if pos.dim() == 2 and pos.stride(0) < pos.shape[1]:
            # an eager step's text positions broadcast to the 3 MRoPE axes (stride 0): the ops take rows apart
            pos = pos.contiguous()
        cos = self.cos_sin()
        key = (R, pos.data_ptr(), fb.input_ids.data_ptr(), cos.data_ptr(), rtp.req_to_token.data_ptr())
        if key not in self._checked:
            no_capture("checking a new batch's tensors")
            reasons = _step_reasons(fb, pos, R, self.L) + cache_reasons(self.kinds, rtp, kvp, R, self.L)
            if reasons:
                raise ValueError("Qwen3.8-Flash-Next monokernel: " + "; ".join(reasons))
            if len(self._checked) >= EAGER_KEYS:  # eager steps of new tensors: keep the set small
                self._checked.clear()
            self._checked.add(key)
            self._held[cos.data_ptr()] = cos
        return (
            rtp,
            kvp,
            {
                "positions": pos,
                "req_pool_indices": fb.req_pool_indices,
                "seq_lens": fb.seq_lens,
                "out_cache_loc": fb.out_cache_loc,
                "req_to_token": rtp.req_to_token,
                "cos_sin": cos,
                "rope_pos_ring": kvp.qsa_rope_position_buffer,
                "mamba_map": rtp.req_index_to_mamba_index_mapping,
                "ring": ring_width(kvp),
            },
        )

    def _layer(self, kvp, layer_id: int, prefix: str) -> dict:
        kind = self.kinds[layer_id]
        state = gdn_tensors(kvp, layer_id) if kind == "gdn" else qsa_tensors(kvp, layer_id)
        weights = {k: v for k, v in self.layers[layer_id].items() if not k.startswith("ple_")}
        return _prefixed(prefix, {**weights, **state})

    def unserved(self, fb, pos) -> Optional[str]:
        """Why AKLR serves this verify step's calls no kernel (the first launch it would not run, the step's real
        pools and positions), or None: nothing launched, no device work."""
        try:
            self.launch(fb, pos, dry=True)
        except _Unserved as e:
            return str(e)
        return None

    def launch(self, fb, pos, dry: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """A verify step with RoPE positions ``pos`` (SGLang's MRoPE positions where the model enables them)
        -> (the final mixer's output x [S, HIDDEN], the residual streams after the last layer [S, HC_DIM]).
        ``dry``: only ask AKLR whether it serves each call (``unserved``)."""
        api = _ops()
        _launched = _asked if dry else _launch
        R = int(fb.batch_size)
        S = R * self.L
        rtp, kvp, step = self.step_tensors(fb, pos)
        last = len(self.plans) - 1
        h = None
        for i, (_, layer_ids) in enumerate(self.plans):
            out = self.h_bufs[i % 2][:S]
            prefixes = [
                ("gdn%d_" % j) if self.kinds[lid] == "gdn" else "qsa_" for j, lid in enumerate(layer_ids)
            ]
            call = {"h_out": out}
            for lid, p in zip(layer_ids, prefixes):
                call |= self._layer(kvp, lid, p)
            if i == 0:
                ple = rtp.ngram_pool
                _launched(
                    api.qwen38_verify_entry,
                    "the entry launch",
                    **{k: step[k] for k in ("positions", "req_pool_indices", "seq_lens", "mamba_map")},
                    input_ids=fb.input_ids,
                    embed_weight=self.embed_w,
                    **self.ngram,
                    ngram_context=ple.context,
                    ngram_inter_context=ple.intermediate_context,
                    eos_token_id=self.eos_token_id,
                    ple_embedding=self.emb_buf[:S],
                    **call,
                )
            else:
                call |= {"h_in": h, **step}
                if i == PLE_LAUNCH:
                    state, istate = ple_states(kvp, layer_ids[0])
                    ple = {k: v for k, v in self.layers[layer_ids[0]].items() if k.startswith("ple_")}
                    _launched(
                        api.qwen38_verify_ple_layers,
                        "the PLE launch",
                        ple_embedding=self.emb_buf[:S],
                        ple_state=state,
                        ple_inter_state=istate,
                        **ple,
                        **call,
                    )
                elif i == last:
                    _launched(
                        api.qwen38_verify_last_layers,
                        "the last launch",
                        hidden=self.x_buf[:S],
                        **self.final,
                        **call,
                    )
                else:
                    _launched(api.qwen38_verify_layers, f"launch {i}", **call)
            h = out
        return self.x_buf[:S], h


class DraftRunner:
    """MTP (NEXTN) draft steps of R <= ``max_reqs`` requests, one launch each: the input fusion, the QSA layer
    and the draft's mixer. A draft extend runs R x ``ntok_extend`` rows, a draft decode step R x 1."""

    def __init__(
        self, *, views: dict, embed_w, cos_sin, layer_id: int, ntok_extend: int, max_reqs: int, device
    ):
        ensure_writable_flydsl_cache()
        # aklr: () -> the draft's token embedding, read at each step: SGLang 0.5.23 replaces it with the
        # target's after the build (init_lm_head)
        self.views, self.embed_w, self.cos_sin = views, embed_w, cos_sin
        self.layer_id = layer_id
        self.L_ext, self.max_reqs = int(ntok_extend), int(max_reqs)
        S = self.max_reqs * self.L_ext
        bf16 = dict(dtype=torch.bfloat16, device=device)
        self.x_buf = torch.empty(S, HIDDEN, **bf16)
        # draft step i + 1 reads step i's output: a step writes the buffer its input does not overlap, chosen by
        # address so a capture repeats warmup
        self.hc_bufs = [torch.empty(S, HC_DIM, **bf16) for _ in range(2)]
        # a chain step's input_ids is a new tensor each step (topk_index.flatten()): the launch reads a copy at a
        # fixed address, so the graph a warmup ran is the one its capture finds
        self.ids_buf = torch.zeros(S, dtype=torch.int64, device=device)
        # the same for hidden states that are not a previous step's output: with rejection sampling
        # select_top_k_tokens makes a new tensor each step
        self.hin_buf = torch.zeros(S, HC_DIM, **bf16)
        self._checked: set = set()
        self._held: dict = {}

    def unserved(self, fb, hidden_states: torch.Tensor) -> Optional[str]:
        """Why AKLR serves this draft step's call no kernel (its real pools), or None; nothing launched."""
        try:
            self.launch(fb, hidden_states, dry=True)
        except _Unserved as e:
            return str(e)
        return None

    def launch(self, fb, hidden_states: torch.Tensor, dry: bool = False):
        """A draft step -> (the draft mixer's output x [S, HIDDEN], the hyper-connection hidden states
        [S, HC_DIM]). ``dry``: only ask AKLR whether it serves the call (``unserved``)."""
        from sglang.srt.model_executor.forward_context import get_req_to_token_pool, get_token_to_kv_pool

        rtp, kvp = get_req_to_token_pool(), get_token_to_kv_pool()
        R, S = int(fb.batch_size), int(fb.input_ids.numel())
        if dry:
            hidden_states = self.hin_buf[:S]
        elif not any(_overlaps(b, hidden_states) for b in self.hc_bufs):
            self.hin_buf[:S].copy_(hidden_states)
            hidden_states = self.hin_buf[:S]
        hc = self.hc_bufs[1 if _overlaps(self.hc_bufs[0], hidden_states) else 0]
        if not dry:
            self.ids_buf[:S].copy_(fb.input_ids.view(-1))
        cos = self.cos_sin()
        key = (R, S, fb.positions.data_ptr(), cos.data_ptr(), rtp.req_to_token.data_ptr())
        if key not in self._checked and not dry:
            no_capture("checking a new draft batch's tensors")
            reasons = _step_reasons(fb, fb.positions, R, S // R) + qsa_cache_reasons(kvp, self.layer_id)
            if reasons:
                raise ValueError("Qwen3.8-Flash-Next monokernel: " + "; ".join(reasons))
            self._checked.add(key)
            self._held[cos.data_ptr()] = cos
        (_asked if dry else _launch)(
            _ops().qwen38_mtp_draft,
            "the MTP draft launch",
            input_ids=self.ids_buf[:S],
            embed_weight=self.embed_w(),
            hidden_in=hidden_states,
            positions=fb.positions,
            out_cache_loc=fb.out_cache_loc,
            req_pool_indices=fb.req_pool_indices,
            req_to_token=rtp.req_to_token,
            cos_sin=cos,
            rope_pos_ring=kvp.qsa_rope_position_buffer,
            ring=ring_width(kvp),
            **self.views,
            **_prefixed("qsa_", qsa_tensors(kvp, self.layer_id)),
            h_out=hc[:S],
            hidden=self.x_buf[:S],
        )
        return self.x_buf[:S], hc[:S]


def _overlaps(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether two tensors' memory ranges overlap."""
    a0, b0 = a.data_ptr(), b.data_ptr()
    a1 = a0 + a.numel() * a.element_size()
    b1 = b0 + b.numel() * b.element_size()
    return a0 < b1 and b0 < a1


def draft_eligible(fb, hidden_states: Optional[torch.Tensor], L_ext: int, max_reqs: int) -> bool:  # fmt: skip
    """A draft step the launch takes: R <= ``max_reqs`` whole requests, a draft
    extend of ``L_ext`` rows each or a draft decode of one, on the target's bf16
    hyper-connection hidden states."""
    R = int(fb.batch_size)
    hs = hidden_states
    if not 1 <= R <= max_reqs or hs is None:
        return False
    if hs.dtype != torch.bfloat16 or hs.shape[-1] != HC_DIM or not hs.is_contiguous():
        return False
    n = int(fb.input_ids.numel())
    if fb.forward_mode.is_draft_extend_v2():
        return n == R * L_ext and hs.shape[0] == n
    return fb.forward_mode.is_decode() and n == R and hs.shape[0] == R


def _stand_in_pools(device, R: int, L: int, ring: int, ssm_dtype, map_dtype) -> dict:
    """The smallest pools and step tensors of a verify (or draft) of R requests x L rows: what AKLR's dispatch
    reads of a call (dtypes, shapes, layouts) before SGLang sizes the real ones."""
    z = functools.partial(torch.zeros, device=device)
    S, slots = R * L, 2 * R
    mrope = z(3, S + 1, dtype=torch.int64)[:, :S]  # rows of a wider buffer, as SGLang's MRoPE positions
    return {
        "positions": mrope,
        "req_pool_indices": z(R, dtype=torch.int64),
        "seq_lens": z(R, dtype=torch.int64),
        "out_cache_loc": z(S, dtype=torch.int64),
        "req_to_token": z(slots, 64, dtype=torch.int32),
        "cos_sin": z(64, 64, dtype=torch.bfloat16),
        "rope_pos_ring": z(slots * ring, 3, dtype=torch.int64),
        "mamba_map": z(slots, dtype=map_dtype),
        "ring": ring,
        "gdn": {
            "conv_state": z(1, GDN_CONV_DIM, 3, dtype=torch.bfloat16),
            "ssm_state": z(1, 48, 128, 128, dtype=ssm_dtype),
            "inter_ssm": z(R, L, 48, 128, 128, dtype=ssm_dtype),
            "inter_conv": z(R, GDN_CONV_DIM, L + 2, dtype=torch.bfloat16),
        },
        "qsa": {
            "k_cache": z(64, 2, 256, dtype=torch.bfloat16),
            "v_cache": z(64, 2, 256, dtype=torch.bfloat16),
            "index_ring": z(slots * ring, 1, 128, dtype=torch.bfloat16),
            "index_comp": z(16, 1, 128, dtype=torch.bfloat16),
        },
    }


def _mismatches(op, call) -> str:
    """The call's tensors whose dtype, rank, axis range, alignment, contiguity or overlap with a written tensor the
    op's contract does not take (a call AKLR finds out of contract): what start-up logs."""
    from aklr.core.contract.semantics import torch_dtypes

    contract = op.contract if hasattr(op, "contract") else None
    if contract is None:
        from . import contract as C

        contract = next(c for c in C.CONTRACTS if c.contract_id.split("@")[0] == op.__name__)
    out = []
    for name, spec in contract.tensors().items():
        t = call.get(name)
        if not isinstance(t, torch.Tensor):
            continue
        dtypes = {d for any_of in spec.dtype.any_of or () for d in torch_dtypes(any_of.value)}
        if dtypes and t.dtype not in dtypes:
            out.append(f"{name} {t.dtype}")
        axes = contract.domain.axes
        for dim, n in zip(spec.shape if isinstance(spec.shape, tuple) else (), t.shape, strict=False):
            a = axes.get(dim) if isinstance(dim, str) else None
            if a is not None and (not a.lo <= n <= a.hi or n % a.multiple_of):
                out.append(f"{name} {dim}={n} outside {a.lo}..{a.hi}")
        if isinstance(spec.shape, tuple) and t.dim() != len(spec.shape):
            out.append(f"{name} rank {t.dim()} {tuple(t.shape)}")
        elif isinstance(spec.shape, tuple) and any(
            isinstance(d, int) and d != n for d, n in zip(spec.shape, t.shape, strict=True)
        ):
            out.append(f"{name} {tuple(t.shape)}")
        if t.data_ptr() % 16:
            out.append(f"{name} unaligned")
        if t.device != call["positions"].device:
            out.append(f"{name} on {t.device}")
        if name != "positions" and not t.is_contiguous():
            out.append(f"{name} strides {t.stride()}")

    def span(t):  # the bytes a view reaches
        return t.data_ptr(), t.data_ptr() + t.element_size() * (
            1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride()))
        )

    tensors = {n: span(t) for n, t in call.items() if isinstance(t, torch.Tensor) and t.numel()}
    for name in contract.mutable_inputs:
        if name not in tensors:
            continue
        lo, hi = tensors[name]
        for other, (lo2, hi2) in tensors.items():
            if other != name and lo2 < hi and lo < hi2:
                out.append(f"{name} overlaps {other}")
                break
    for name, attr in contract.attrs.items():
        value = call.get(attr.param_name or name)
        if value is not None and value not in attr.values:
            out.append(f"{name}={value!r}")
    return ", ".join(out[:8]) or "no tensor-level mismatch"


def verify_unserved(model, kinds, widths, ssm_dtype, eos_token_id: int) -> dict:
    """Each verify width (rows) at which AKLR serves some launch no kernel: {rows: (op, why)}. The calls are
    built on the model's weights (its first layers of each launch kind, the last launch's layers 44-47) and
    stand-in pools, asked before SGLang sizes the real ones."""
    from . import weights

    m, copies = model.model, {}
    params = weights.param_ptrs(model)
    used = sorted(
        {i for _, ids in launch_plans(kinds)[:3] for i in ids}
        | {i for _, ids in launch_plans(kinds)[-1:] for i in ids}
    )
    layers = {i: weights.layer_views(m.layers[i], i, kinds[i], copies, params) for i in used}
    final = weights.mixer_views(m.hyper_connection_mixer, copies, params)
    ngram = weights.ngram_views(m.layers[1].ple, copies, params)
    embed_w, map_dtype = m.embed_tokens.weight, torch.int32
    api, device = _ops(), embed_w.device
    plans = launch_plans(list(kinds))
    out = {}
    for rows in widths:
        R, L = rows // 4, 4
        p = _stand_in_pools(device, R, L, 4, ssm_dtype, map_dtype)
        step = {k: v for k, v in p.items() if k not in ("gdn", "qsa")}
        bf16 = functools.partial(torch.zeros, dtype=torch.bfloat16, device=device)
        h = {"h_out": bf16(rows, HC_DIM)}

        def call_of(i, h=h, p=p):
            call = dict(h)
            for j, lid in enumerate(plans[i][1]):
                # a pool of its own a layer: AKLR takes no call whose mutable tensors overlap
                state = {k: v.clone() for k, v in (p["gdn"] if kinds[lid] == "gdn" else p["qsa"]).items()}
                weights_ = {k: v for k, v in layers[lid].items() if not k.startswith("ple_")}
                call |= _prefixed(f"gdn{j}_" if kinds[lid] == "gdn" else "qsa_", {**weights_, **state})
            return call

        ngram_pool = {
            "ngram_context": torch.zeros(1, 2, dtype=torch.int64, device=device),
            "ngram_inter_context": torch.zeros(R, L, 2, dtype=torch.int64, device=device),
        }
        checks = [
            (
                "qwen38_verify_entry",
                api.qwen38_verify_entry,
                dict(
                    **{k: step[k] for k in ("positions", "req_pool_indices", "seq_lens", "mamba_map")},
                    input_ids=torch.zeros(rows, dtype=torch.int64, device=device),
                    embed_weight=embed_w,
                    eos_token_id=eos_token_id,
                    ple_embedding=bf16(rows, HIDDEN),
                    **ngram,
                    **ngram_pool,
                    **call_of(0),
                ),
            ),
            (
                "qwen38_verify_ple_layers",
                api.qwen38_verify_ple_layers,
                dict(
                    h_in=bf16(rows, HC_DIM),
                    ple_embedding=bf16(rows, HIDDEN),
                    ple_state=bf16(1, HC_DIM, PLE_STATE_LEN),
                    ple_inter_state=bf16(R, L, HC_DIM, PLE_STATE_LEN),
                    **{k: v for k, v in layers[plans[1][1][0]].items() if k.startswith("ple_")},
                    **step,
                    **call_of(1),
                ),
            ),
            (
                "qwen38_verify_layers",
                api.qwen38_verify_layers,
                dict(h_in=bf16(rows, HC_DIM), **step, **call_of(2)),
            ),
            (
                "qwen38_verify_last_layers",
                api.qwen38_verify_last_layers,
                dict(
                    h_in=bf16(rows, HC_DIM),
                    hidden=bf16(rows, HIDDEN),
                    **final,
                    **step,
                    **call_of(len(plans) - 1),
                ),
            ),
        ]
        for name, op, call in checks:
            reason = op.fallback_reason(**call)
            if reason is not None:
                why = reason.value
                if why == "out_of_contract":
                    why += ": " + _mismatches(op, call)
                out[rows] = (name, why)
                break
    return out


def draft_unserved(model, widths) -> dict:
    """Each draft step (requests, rows) at which AKLR does not serve qwen38_mtp_draft: {(R, rows): why}, the
    calls built on the draft's weights and stand-in pools."""
    from . import weights

    views = weights.mtp_views(model, {}, weights.param_ptrs(model))
    embed_w = model.model.embed_tokens.weight
    api, device = _ops(), embed_w.device
    out = {}
    for R, S in widths:
        p = _stand_in_pools(device, R, S // R, 4, torch.bfloat16, torch.int32)
        bf16 = functools.partial(torch.zeros, dtype=torch.bfloat16, device=device)
        reason = api.qwen38_mtp_draft.fallback_reason(
            input_ids=torch.zeros(S, dtype=torch.int64, device=device),
            embed_weight=embed_w,
            hidden_in=bf16(S, HC_DIM),
            positions=torch.zeros(S, dtype=torch.int64, device=device),
            **{
                k: p[k]
                for k in (
                    "out_cache_loc",
                    "req_pool_indices",
                    "req_to_token",
                    "cos_sin",
                    "rope_pos_ring",
                    "ring",
                )
            },
            **views,
            **_prefixed("qsa_", p["qsa"]),
            h_out=bf16(S, HC_DIM),
            hidden=bf16(S, HIDDEN),
        )
        if reason is not None:
            out[(R, S)] = reason.value
    return out
