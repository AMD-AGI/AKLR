# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1-Flash's prefill all-reduces beside the layer's own work, on vLLM 0.35.0 (a route with no op behind
it).

A decoder layer of a prefill step sums two partials over the TP group: wo_b's (the attention's output) and the
MoE's, ``[rows, 5120]`` bf16 each. vLLM runs each in line on the layer's stream; at 16384 rows (168 MB, past aiter's
64 MiB cap, so RCCL) each takes about 1.6 ms on MI355X at TP4, some 40% of a layer, and the ranks wait on the links
while their compute units idle. Under vLLM's SWA bounded replay the first 20 layers run on every row of a step and
the rest on a small replay batch, so a step of 16384 prompt rows spends about 70 of its 190 ms in these sums.

From ``MIN_ROWS`` rows the route runs a layer's attention as vLLM does, on all the rows, and the rest by chunks of
about ``CHUNK_ROWS`` rows (``chunks``): wo_a and wo_b of every chunk, then the FFN seam and the MoE of each. Each
chunk's two sums go to vLLM's RCCL communicator on a side stream as soon as the chunk's partial is written, while the
layer's stream goes on with the next chunk's work; the layer's stream waits for a chunk's attention sum just before
its FFN seam reads it, and for every sum before the layer returns. RCCL moves the data with few compute units, so
both streams make progress (aiter's custom all-reduce, which vLLM runs below 64 MiB, takes compute units and gains
nothing here). The layer's outputs are vLLM's tensors in vLLM's layout; the residual stream and the mixes are
written by the same aiter seam launch vLLM calls, one call a chunk.

Measured in one server on MI355X x4 (TP4, DSpark k5, ``--monokernel``), the route turned off and on between runs
(prefill bursts of 8192-token prompts, decode 2 tokens): 16384-row steps 186 to 167 ms (16 requests at a time,
88k to 98k prompt tokens/s), 8192-row steps 126 to 121 ms TTFT (one at a time); e2e 8k/1k, AKLR on without the
route and with it, about 12.1k to 12.7k tok/s/chip at 48 requests, 8.4k to 8.7k at 16, c1 and c4 alike (the
plugins' README has the runs). Each chunk costs the MoE another pass over the experts' weights: run by chunks
without the side stream, the 16384-row step is 205 ms. Three or four chunks a 16384-row step served best; five
gained 1%, six lost 12%.

What is not vLLM's bit for bit: the sums. vLLM sums a whole step's partial at once, through RCCL from 6554 rows, and
RCCL's order of the ranks' terms for an element (each a bf16 rounding) depends on the size of the message and on
the element's place in it, so a row's sum already differs between vLLM's 8192-row and 16384-row steps. The route
sums each chunk the same way, as a smaller message; its sums are RCCL's of the same partials in another order. The
chunked GEMMs, seams and MoE are each a row's own work, but a kernel aiter picks by the rows of a call may sum a row
in another order too.

Left to vLLM: steps of fewer rows, CUDA graph capture and piecewise graphs (a prefill step past the capture sizes
runs eager), the first layer (its seam reads the embedding), sequence parallelism and MegaMoE, a seam that is not
aiter's fused one with the norm folded in (gfx942's), TP 1 and a TP group without vLLM's RCCL communicator. The mono
decode layers serve no step of ``MIN_ROWS`` rows. Every decision reads what every rank has alike (the step's rows,
the layer, vLLM's configuration), so the ranks call the same sums in the same order.
``AKLR_DISABLE=deepseek_v41_prefill_overlap@1.0`` turns the route off (it has no contract: the id names it for that
alone)."""

from __future__ import annotations

import logging
from dataclasses import replace

import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import original, vllm_route

__all__ = ["CHUNK_ROWS", "MIN_ROWS", "ROUTE_ID", "chunks"]

_LOGGER = logging.getLogger(__name__)
# what AKLR_DISABLE names the route by
ROUTE_ID = "deepseek_v41_prefill_overlap@1.0"
_MODEL = "vllm.models.deepseek_v41.amd.model"
_ROCM = "vllm.models.deepseek_v41.amd.rocm"
_VERSIONS = ("0.35.0",)
# the fewest rows of a step the route takes
MIN_ROWS = 8192
# about the rows of a chunk
CHUNK_ROWS = 4096
# the attention modules whose _o_proj hands its input back, for the layer's route to project by chunks
_DEFERRED: set[int] = set()
# the side stream of each device the sums run on
_STREAMS: dict[torch.device, torch.cuda.Stream] = {}
_SAID: set[str] = set()


def chunks(rows: int) -> list[tuple[int, int]]:
    """The row ranges a step of ``rows`` rows is cut into: the nearest count of ``CHUNK_ROWS``, as equal as can be."""
    n = max(1, round(rows / CHUNK_ROWS))
    edges = [rows * i // n for i in range(n + 1)]
    return list(zip(edges[:-1], edges[1:]))


def _say(msg: str) -> None:
    if msg not in _SAID:
        _SAID.add(msg)
        _LOGGER.warning("aklr DeepSeek-V4.1 prefill overlap: %s", msg)


@vllm_route(f"{_ROCM}.DeepseekV41ROCMAiterMLAAttention.forward", f"{_ROCM}.DeepseekV41ROCMAiterMLAAttention._o_proj",
            versions=_VERSIONS)  # fmt: skip
def _o_proj(self, attn_out, positions):
    """The attention's output as it is, unprojected, while the layer's route projects it by chunks; vLLM's
    otherwise."""
    if id(self) in _DEFERRED:
        return attn_out
    return FallbackReason.OUT_OF_CONTRACT


def _rows(attn_out, start: int, end: int):
    """Rows ``start`` to ``end`` of the attention's output (a tensor, or its MXFP8 values and scales)."""
    if isinstance(attn_out, torch.Tensor):
        return attn_out[start:end]
    data = attn_out.data[start:end]
    return replace(attn_out, data=data, scale=attn_out.scale[start:end], orig_shape=data.shape)


def _why_not(layer, x, positions, residual) -> str | None:
    """Why the route leaves this call of ``layer`` to vLLM, or None."""
    from vllm.forward_context import in_piecewise_cudagraph
    from vllm.model_executor.layers.mhc import HAS_AITER_MHC, HAS_AITER_MHC_FUSED_POST_PRE_DELAYED_RMS_NORM

    if positions.shape[0] < MIN_ROWS:
        return "rows"
    if torch.cuda.is_current_stream_capturing() or in_piecewise_cudagraph():
        return "graph"
    if residual is None or x.dim() != 2:
        return "first layer"
    if layer.use_sequence_parallel or getattr(layer.ffn, "use_mega_moe", False):
        return "sequence parallel or MegaMoE"
    seam = layer.mhc_pre_delayed
    if not (
        HAS_AITER_MHC
        and HAS_AITER_MHC_FUSED_POST_PRE_DELAYED_RMS_NORM
        and layer.fuse_seam_norm
        and layer.mhc_seam is None
        and not layer.ffn_seam_mxfp8
        and layer.hc_ffn_fn_packed is not None
        and layer.ffn_norm.weight.dtype == torch.bfloat16
        and residual.dim() == 3
        and residual.shape[-2] == 4
        and residual.shape[-1] % 256 == 0
        and getattr(seam, "_forward_method", None) == seam.forward_hip
    ):
        return "not aiter's fused FFN seam"
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    rccl = getattr(tp.device_communicator, "pynccl_comm", None)
    if tp.world_size == 1 or rccl is None or rccl.disabled:
        return "no RCCL communicator"
    return None


@vllm_route(
    f"{_MODEL}.DeepseekV4Model.forward", f"{_MODEL}.DeepseekV4DecoderLayer.forward", versions=_VERSIONS
)
def _forward(self, x, positions, input_ids, pre_mix=None, post_mix=None, res_mix=None, residual=None,
             engram_hashes=None, engram_mask=None):  # fmt: skip
    """A prefill step's layer with its two sums by chunks of rows, each on a side stream beside the next chunk's work
    (``_tail``); vLLM's layer otherwise. The hook's check of the caller passes on ``forward(`` in
    ``DeepseekV4Model.forward``'s own definition: the model calls its layers from ``_run_layers``."""
    if ROUTE_ID in env.disabled_contracts():
        return FallbackReason.DISABLED
    why = _why_not(self, x, positions, residual)
    if why is not None:
        if why not in ("rows", "graph", "first layer"):
            _say(f"vLLM's layer: {why}")
        return FallbackReason.OUT_OF_CONTRACT
    from functools import partial

    from vllm.models.deepseek_v41.amd.mhc import mhc_pre_delayed_mxfp8

    if self.mono is not None:
        out = self.mono(self, x, positions, residual, post_mix, res_mix, pre_mix, engram_hashes, engram_mask)
        if out is not None:
            return out
    # vLLM's attention seam, as its forward runs it eagerly (no mHC overlap stream outside a graph capture)
    mhc_pre = self.mhc_pre_delayed
    attn_pre_fn = partial(mhc_pre_delayed_mxfp8, mhc_pre) if self.attn_seam_mxfp8 else mhc_pre
    pre_args = (
        self.hc_attn_fn,
        self.hc_attn_scale,
        self.hc_attn_base,
        self.rms_norm_eps,
        self.hc_eps,
        self.hc_eps,
        self.hc_post_alpha,
        self.hc_sinkhorn_iters,
    )
    norm = {
        "norm_weight": self.attn_norm.weight,
        "norm_eps": self.attn_norm.variance_epsilon,
        "fn_packed": self.hc_attn_fn_packed,
    }
    if self.engram is not None and engram_hashes is not None:
        residual = self.mhc_post(x, residual, post_mix, res_mix)
        residual = self.engram(residual, engram_hashes[:, self.engram.layer_hash_index], engram_mask)
        residual, post_mix, res_mix, x, attn_pre = attn_pre_fn(residual, *pre_args, pre_mix=pre_mix, **norm)
    else:
        residual, post_mix, res_mix, x, attn_pre = attn_pre_fn(
            residual, *pre_args, pre_mix=pre_mix, sublayer_out=x, post_layer_mix=post_mix, comb_res_mix=res_mix,
            **norm,
        )  # fmt: skip
    attn = self.attn
    _DEFERRED.add(id(attn))
    try:
        attn_out = attn(positions, x, None)
    finally:
        _DEFERRED.discard(id(attn))
    return _tail(self, attn_out, positions, input_ids, residual, post_mix, res_mix, attn_pre)


def _stream(device: torch.device) -> torch.cuda.Stream:
    stream = _STREAMS.get(device)
    if stream is None:
        stream = _STREAMS[device] = torch.cuda.Stream(device=device)
    return stream


def _tail(layer, attn_out, positions, input_ids, residual, post_mix, res_mix, attn_pre):
    """From the attention's output on, by chunks: wo_a and wo_b, the sum, the FFN seam, the MoE and its sum; each
    chunk's sums on the side stream while the next chunk's work runs."""
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.distributed import get_tp_group

    rccl = get_tp_group().device_communicator.pynccl_comm
    main = torch.cuda.current_stream()
    side = _stream(residual.device)
    attn, ffn = layer.attn, layer.ffn
    rows = positions.shape[0]
    bounds = chunks(rows)
    # every tensor the side stream reads, kept alive until the layer's stream has waited for it
    held: list[torch.Tensor] = []

    def reduce(part: torch.Tensor, out: torch.Tensor) -> torch.cuda.Event:
        side.wait_stream(main)
        rccl.all_reduce(part, out, stream=side)
        held.append(part)
        done = torch.cuda.Event()
        done.record(side)
        return done

    try:
        # wo_a and wo_b by chunks, each partial summed in place on the side stream
        parts, sums = [], []
        reduce_results = attn.wo_b.reduce_results
        attn.wo_b.reduce_results = False
        try:
            for start, end in bounds:
                part = original(_o_proj)(attn, _rows(attn_out, start, end), positions[start:end])
                parts.append(part)
                sums.append(reduce(part, part))
        finally:
            attn.wo_b.reduce_results = reduce_results
        # the FFN seam and the MoE by chunks, each MoE partial summed into its rows of the output
        residual_out = torch.empty_like(residual)
        out = torch.empty((rows, layer.hidden_size), dtype=residual.dtype, device=residual.device)
        mixes = []
        moe_config = ffn.experts.moe_config
        skip = moe_config.skip_final_all_reduce
        for (start, end), part, summed in zip(bounds, parts, sums, strict=True):
            main.wait_event(summed)
            post_c, comb_c, x_c, pre_c = rocm_aiter_ops.mhc_mega_post_pre_delayed_rms_norm(
                residual[start:end],
                layer.hc_ffn_fn_packed,
                layer.hc_ffn_scale,
                layer.hc_ffn_base,
                layer.rms_norm_eps,
                layer.hc_eps,
                layer.hc_eps,
                layer.hc_post_alpha,
                layer.hc_sinkhorn_iters,
                attn_pre[start:end],
                part,
                post_mix[start:end],
                res_mix[start:end],
                layer.ffn_norm.weight,
                layer.ffn_norm.variance_epsilon,
                residual_out[start:end],
            )
            mixes.append((post_c, comb_c, pre_c))
            moe_config.skip_final_all_reduce = True
            try:
                moe_part = ffn(x_c, None if input_ids is None else input_ids[start:end])
            finally:
                moe_config.skip_final_all_reduce = skip
            reduce(moe_part, out[start:end])
    finally:
        main.wait_stream(side)
        held.clear()
    post_mix, res_mix, pre_mix = (torch.cat(m) for m in zip(*mixes, strict=True))
    _say(f"a layer's sums beside its work, by chunks of about {CHUNK_ROWS} rows")
    return out, residual_out, post_mix, res_mix, pre_mix
