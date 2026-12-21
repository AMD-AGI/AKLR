# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import contextlib
import copy
import math
import statistics
import weakref
from collections.abc import Callable
from functools import cache, partial
from types import SimpleNamespace
from typing import Any

import torch

from aklr.core.operator import Baseline
from aklr.core.operator.baseline import (
    MAX_ROTATED_COPIES,
    REPLAYS,
    ROTATING_BUFFER_MB,
    WARMUP_CALLS,
    Performance,
)
from aklr.plugins.sglang.monokernels.kimi_k3.mla.reference import EPS, PADDING_ENTRY, sizes

KERNEL_HEADS = 16  # aiter's MLA decode kernel's: sglang pads this rank's 12 with heads of zeros
KV_SPLITS = 32  # of a request's entries at the most: AiterAttnBackend.max_split_per_batch with draft tokens
# aiter's plan of the launch's work, as make_mla_decode_meta_data_buffer returns it, by mla_decode_fwd's names
PLAN = "work_meta_data work_indptr work_info_set reduce_indptr reduce_final_map reduce_partial_map".split()


class KimiK3MlaBaseline(Baseline):
    """A Kimi-K3 MLA layer's attention on one rank, from the stream entering the layer to o_proj's input, as
    sglang v1.0.0 runs it on gfx950 in a target-verify step with the e2e recipe's flags (TP 8, no DCP,
    --kv-cache-dtype fp8_e4m3, the aiter attention backend) and environment (SGLANG_USE_AITER=1): the
    functions its modules call, in their order, on the operator's tensors.

    The read is attn_res_hip, the launch AttnResidual.forward makes of the whole stream; an MLA layer starts
    no block, so no bank row is written. A server's MoE layer other than the first is handed that read from
    the layer before, whose column tail computes it in the launch that gathers the stream: that launch is
    the group's, and this is the same read on this rank alone.

    forward_absorb_rocm_prepare: fused_qkv_a_proj_with_mqa and q_b_proj are unquantized linears, the two
    norms one fused_qk_rmsnorm_bf16, the absorb by w_kc rocm_absorb_q_bmm. forward_absorb_rocm_core: the
    step's entries are written by MLATokenToKVPool.set_kv_buffer, the attention is
    AiterAttnBackend._mla_decode_fwd_with_head_pad on the work plan make_mla_meta_data makes of the step's
    lengths, the absorb by w_vc rocm_absorb_v_bmm. The output gate is g_proj's linear, then the gate's
    kernel where it covers the tensors and torch's sigmoid and product where not, as _gated_o_proj_forward.

    What sglang makes once and a layer's call finds made is made once here too: the read's score weight
    for the two weights it is the product of, at load, and the attention's work plan for each kv_indptr,
    before a step's layers (_held); the KV cache's scale, with the backend (_k_scale).

    The KV write and rocm_absorb_v_bmm read the server's flags. Where no server published any, as under
    AKLR's evaluation, the core runs under sglang's RuntimeContext.override_server_args: sglang's defaults
    are the process's configuration for it, and what was there before is back after it.
    """

    def run(self, **c: Any) -> torch.Tensor:
        # on use: AKLR also loads without sglang
        from sglang.kernels.ops.attention.attn_res_hip import attn_res_hip
        from sglang.kernels.ops.elementwise import mla_output_gate
        from sglang.srt.layers.attention import aiter_backend
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
        from sglang.srt.mem_cache import memory_pool
        from sglang.srt.model_executor.runner import get_is_capture_mode
        from sglang.srt.models.deepseek_common.attention_forward_methods import forward_mla_rocm

        n = sizes(c)
        prefix, heads = c["prefix"], n["heads"]
        d_kv = n["kv_rank"] + n["d_rope"]
        steps = prefix.shape[0] // n["requests"]
        linear = UnquantizedLinearMethod()

        # AttnResidual.forward on the whole stream, no read staged: _aggregate_hip with get_cw's product
        score_weight = _held(
            lambda: (c["res_norm_weight"].float() * c["res_proj_weight"].squeeze().float()).contiguous(),
            c["res_norm_weight"],
            c["res_proj_weight"],
        )
        x = torch.empty_like(prefix)
        attn_res_hip(
            prefix,
            c["bank"],
            score_weight,
            c["in_norm_weight"],
            x,
            c["n_blocks"],
            EPS,
            EPS,
            addend=None,
            prefix_out=prefix,
            write_prefix=False,
        )

        # forward_absorb_rocm_prepare: prepare_qkv_latent, the norms, q_b_proj_forward, the absorb by w_kc
        attn = SimpleNamespace(
            w_kc=c["w_kc"],
            w_vc=c["w_vc"],
            w_scale=1.0,
            num_local_heads=heads,
            o_proj=SimpleNamespace(weight=c["g_weight"]),  # read for its dtype alone: unquantized, as g_proj
        )
        latent = linear.apply(SimpleNamespace(weight=c["qkv_a_weight"]), x, None)
        q, latent_cache = latent.split([n["q_rank"], d_kv], dim=-1)
        k_nope = latent_cache[..., : n["kv_rank"]]
        q, k_nope = forward_mla_rocm.fused_qk_rmsnorm_bf16(
            q, c["q_a_norm_weight"], EPS, k_nope, c["kv_a_norm_weight"], EPS
        )
        k_nope = k_nope.unsqueeze(1)
        k_rope = latent_cache[..., n["kv_rank"] :].unsqueeze(1)
        q = linear.apply(SimpleNamespace(weight=c["q_b_weight"]), q, None).view(
            -1, heads, n["d_nope"] + n["d_rope"]
        )
        q_nope, q_rope = q.split([n["d_nope"], n["d_rope"]], dim=-1)
        q_nope_out = forward_mla_rocm.rocm_absorb_q_bmm(
            attn, q_nope, is_capture_mode=get_is_capture_mode()
        ).transpose(0, 1)

        # forward_absorb_rocm_core, then AiterAttnBackend.forward_extend of a target-verify step
        q = torch.cat([q_nope_out, q_rope], dim=-1)
        k = torch.cat([k_nope, k_rope], dim=-1)
        fp8 = aiter_backend.fp8_dtype
        layer = SimpleNamespace(tp_q_head_num=heads, v_head_dim=n["kv_rank"])
        # sglang's pool of the full attention layers' caches, of this layer's alone: nothing is allocated
        pool = object.__new__(memory_pool.MLATokenToKVPool)
        vars(pool).update(
            size=c["kv_cache"].shape[0] - 1,
            page_size=1,
            dtype=fp8,
            store_dtype=torch.uint8,
            start_layer=0,
            kv_buffer=[c["kv_cache"]],
            dsa_kv_cache_store_fp8=False,
            layer_transfer_counter=None,
        )
        backend = SimpleNamespace(
            kv_cache_dtype=fp8,
            input_dtype=torch.bfloat16,
            page_size=1,
            dcp_world_size=1,
            num_head_padded=KERNEL_HEADS,
            mla_kernel_num_head_padded=KERNEL_HEADS,
            head_pad_mode="zero",
            attn_dp_enabled=False,
            max_split_per_batch=KV_SPLITS,
        )
        backend._asm_ps_supports_qlen = partial(aiter_backend.AiterAttnBackend._asm_ps_supports_qlen, backend)
        plan = _held(lambda: _work_plan(backend, c["kv_indptr"], steps), c["kv_indptr"])
        k_descale = _k_scale(q.device)
        with _configuration():
            pool.set_kv_buffer(
                layer, memory_pool.KVWriteLoc(c["out_cache_loc"]), k, k_nope, layer_id_override=0
            )
            attn_output = aiter_backend.AiterAttnBackend._mla_decode_fwd_with_head_pad(
                backend,
                q,
                pool.get_key_buffer(0).view(-1, 1, 1, d_kv),
                layer,
                kv_indptr=c["kv_indptr"],
                kv_indices=c["kv_indices"],
                max_seqlen_q=steps,
                sm_scale=(n["d_nope"] + n["d_rope"]) ** -0.5,
                logit_cap=0.0,
                q_scale=k_descale,
                kv_scale=k_descale,
                intra_batch_mode=aiter_backend.intra_batch_mode,
                num_kv_splits=KV_SPLITS,
                **plan,
            )
            values = forward_mla_rocm.rocm_absorb_v_bmm(attn, attn_output.view(-1, heads, n["kv_rank"]))

        # _gated_o_proj_forward: the gate of the attention's input, then forward_pre_o_proj's return
        gate = linear.apply(SimpleNamespace(weight=c["g_weight"]), x, None)
        if mla_output_gate.covered(values, gate):
            return mla_output_gate.kimi_k3_mla_output_gate(values, gate)
        return values * torch.sigmoid(gate)

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """fn(**inputs) timed as Baseline.profile times it, but on rotated's copies, not on copies of the
        inputs whole: with the KV cache copied there would be one, its request's entries read from the
        GPU's cache every time. Every copy is called before the graph is captured, so what a first call
        makes once is not in the graph.
        """
        copies = self.rotated(inputs)
        count = len(copies)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for i in range(max(WARMUP_CALLS, count)):
                fn(**copies[i % count])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            results = [fn(**each) for each in copies]
        del results
        graph.replay()
        events = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(REPLAYS)
        ]
        for start, end in events:
            start.record()
            graph.replay()
            end.record()
        torch.cuda.synchronize()
        ms = statistics.median(start.elapsed_time(end) for start, end in events) / count
        return Performance(ms=ms, metrics=self.metrics(inputs, ms))

    def rotated(self, inputs: dict[str, Any]) -> list[dict[str, Any]]:
        """The inputs as many times as it takes for what a call reads, the layer's weights, the step's
        tensors and its requests' KV entries, to fill ROTATING_BUFFER_MB: a call then finds none of it in
        the GPU's cache, as a layer's call does in serving, the other layers having run in between. The KV
        cache is the server's one, so all share it; the rest is each copy's own. Each copy's requests hold
        entries no other copy's do, laid out as given: every entry's index moved on by the same count, a
        whole number of the step's entries, around the cache's end and past the padding entry. No more
        copies than the cache has entries for.
        """
        cache = inputs["kv_cache"]
        rest = {name: value for name, value in inputs.items() if name != "kv_cache"}
        entries = int(inputs["kv_indptr"][-1])  # a call reads
        held = cache.shape[0] - 1  # entries requests can hold: all but the padding one
        read = entries * cache[0].nbytes + sum(v.nbytes for v in rest.values() if isinstance(v, torch.Tensor))
        count = min(MAX_ROTATED_COPIES, math.ceil(ROTATING_BUFFER_MB * 2**20 / read), max(held // entries, 1))
        copies = []
        for i in range(count):
            # as the inputs are: a tensor's strides too, which a kernel's speed may hang on
            its = copy.deepcopy(rest)
            for name in ("kv_indices", "out_cache_loc"):
                moved = (its[name] - 1 + i * entries) % held + 1
                its[name] = torch.where(its[name] == PADDING_ENTRY, its[name], moved.to(its[name].dtype))
            copies.append(its | {"kv_cache": cache})
        return copies


def _configuration() -> Any:
    """For the calls of sglang's that read the server's flags (rocm_absorb_v_bmm reads
    enable_amd_monokernel, set_kv_buffer whether DCP is on): nothing where a server published them; where
    none did, as under AKLR's evaluation, sglang's defaults, which are the flags of its normal path, by the
    override sglang's own tests use.
    """
    from sglang.srt.runtime_context import get_context

    context = get_context()
    if context.is_config_namespace_published("exec"):
        return contextlib.nullcontext()
    return context.override_server_args()


def _work_plan(backend: Any, kv_indptr: torch.Tensor, steps: int) -> dict[str, torch.Tensor]:
    """What AiterAttnBackend.init_forward_metadata makes for a target-verify step of requests of steps
    tokens each, beyond kv_indptr and kv_indices: each request's rows, its last page's length and aiter's
    plan of the launch's work, by the names _mla_decode_fwd_with_head_pad passes them on.
    """
    from sglang.srt.layers.attention.aiter_backend import AiterAttnBackend, fast_mode, intra_batch_mode

    requests = kv_indptr.shape[0] - 1
    qo_indptr = torch.arange(0, (1 + requests) * steps, steps, dtype=torch.int32, device=kv_indptr.device)
    last_page_lens = torch.ones(requests, dtype=torch.int32, device=kv_indptr.device)
    plan = AiterAttnBackend.make_mla_decode_meta_data_buffer(backend, steps, requests)
    work_metadata, work_indptr, work_info_set, *reduce = plan
    AiterAttnBackend.make_mla_meta_data(
        backend,
        qo_indptr,
        kv_indptr,
        last_page_lens,
        work_metadata,
        work_info_set,
        work_indptr,
        *reduce,
        steps,
        fast_mode=fast_mode,
        max_split_per_batch=KV_SPLITS,
        intra_batch_mode=intra_batch_mode,
    )
    return {"qo_indptr": qo_indptr, "kv_last_page_lens": last_page_lens} | dict(zip(PLAN, plan, strict=True))


@cache
def _k_scale(device: torch.device) -> torch.Tensor:
    """AiterAttnBackend.k_scale, 1: the entries are stored unscaled."""
    return torch.ones(1, dtype=torch.float32, device=device)


# by the tensors' ids: a weak reference to each with its version then, and what was made
HELD: dict[tuple[int, ...], tuple[list[tuple[weakref.ref[torch.Tensor], int]], Any]] = {}


def _held(make: Callable[[], Any], *tensors: torch.Tensor) -> Any:
    """make(), made once for the tensors and held while they live unwritten, as sglang holds it from before
    the layer's call on.
    """
    key = tuple(id(tensor) for tensor in tensors)
    now = [(weakref.ref(tensor), tensor._version) for tensor in tensors]
    if key not in HELD or HELD[key][0] != now:
        for gone in [old for old, (of, _) in HELD.items() if any(ref() is None for ref, _ in of)]:
            del HELD[gone]
        HELD[key] = (now, make())
    return HELD[key][1]
