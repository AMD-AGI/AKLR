# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4's interleave prefill context parallelism on breakable CUDA graphs, on ROCm, until SGLang carries it
(sgl-project/sglang#43819, open).

A recipe asks for it with ``--cuda-graph-backend-prefill breakable`` beside ``--enable-prefill-cp --cp-strategy
interleave``. SGLang 0.5.23 admits CP prefill graphs for other models only, and its ROCm DeepSeek-V4 backend builds a
CP graph's prefill metadata with the live token count where the graph holds the bucket's. Eager CP spends ~4,900
launches on an extend, so a 2K-token extend on a long cached prefix takes ~190 ms of which ~80 ms is GPU work. Steps
around SGLang's code:

- ``supports_prefill_cp_bcg`` also admits DeepSeek-V4 (interleave CP, DSV4 prefill attention, one DP and EP rank) on
  ROCm, only where the recipe asked for breakable prefill graphs: SGLang turns CP prefill graphs on by default where
  it supports them, and no other configuration changes here.
- In a CP prefill graph, the prefill metadata's global KV write fields take the bucket-sized ``out_cache_loc``, the
  CP reindex takes CP's ``local_index``, and SWA replay starts are padded to the CP layout (#43819's changes).
- DSpark beside prefill graphs needs the scheduler's WAR barrier on ROCm too (#43819's AgentX runs set
  ``SGLANG_ENABLE_WAR_BARRIER=1``), which fences the scheduler's next shared-buffer write behind the forward's reads.
  After every step it costs decode the overlap scheduler's CPU/GPU overlap (+10-17% a step at 4-8 requests), so here
  the barrier follows a forward that ran an extend; decode steps run as SGLang runs them on ROCm.
"""

from __future__ import annotations

import contextvars
from typing import NamedTuple, Optional

import torch

from aklr.plugins.sglang.hook import sglang_route

VERSIONS = ("0.5.23",)
_BCG = "sglang.srt.layers.cp.bcg"
_HIP = "sglang.srt.layers.attention.deepseek_v4_backend_hip_radix"
_SCHEDULER = "sglang.srt.managers.scheduler.Scheduler"

# the SGLang code the steps rely on, file under sglang/: names (tests/plugins check they are in the installed SGLang)
SGLANG_READS = {
    "srt/layers/cp/bcg/__init__.py": ["def supports_prefill_cp_bcg"],
    "srt/arg_groups/cuda_graph_hook.py": [
        "def apply_prefill_cp_cuda_graph_default",
        "if cfg.cuda_graph_backend_prefill is not None:",
    ],
    "srt/arg_groups/overrides.py": [
        "attention_backends_of,",
        "model_config_of,",
        "resolved_view,",
        "resolving_view,",
    ],
    "srt/model_executor/cuda_graph_config.py": ['BREAKABLE = "breakable"'],
    "srt/layers/cp/utils.py": ["def is_cp_active"],
    "srt/layers/attention/deepseek_v4_backend_hip_radix.py": [
        "def init_forward_metadata_prefill",
        "use_prefill_cuda_graph: bool = False",
        "padded_num_tokens = sum(cp_metadata.per_rank_actual_token)",
        "num_tokens=num_tokens if cp_active else None",
        "core_attn_metadata.apply_cp_reindex(num_tokens=num_tokens)",
        "def make_core_attn_metadata",
        "apply_cp_reindex = _cuda_backend.DSV4AttnMetadata.apply_cp_reindex",
    ],
    "srt/layers/attention/deepseek_v4_backend.py": ["local_index: Optional[torch.Tensor] = None"],
    "srt/managers/scheduler.py": [
        "def _apply_war_barrier",
        "self._apply_war_barrier()",
        "last_shared_read_runner",
        "shared_read_done_event",
        "SGLANG_FORCE_COARSE_WAR_BARRIER",
        "def run_batch",
    ],
}

# whether this process's prefill graphs serve DeepSeek-V4 under CP (the scheduler's builds its graph runner)
on = False
# the extend this process last ran, for the WAR barrier
_RAN_EXTEND = "_aklr_ran_extend"


def requested(server_args) -> bool:
    """Whether a recipe asked for breakable prefill graphs beside DeepSeek-V4's interleave prefill CP on ROCm."""
    from sglang.srt.arg_groups.overrides import (
        attention_backends_of,
        model_config_of,
        resolved_view,
        resolving_view,
    )
    from sglang.srt.model_executor.cuda_graph_config import Backend
    from sglang.srt.utils import is_hip

    cfg, view = resolving_view(server_args), resolved_view(server_args)
    architectures = model_config_of(server_args).hf_config.architectures or ()
    prefill_backend, _ = attention_backends_of(view)
    return bool(
        cfg.cuda_graph_backend_prefill == Backend.BREAKABLE
        and is_hip()
        and cfg.enable_prefill_cp
        and cfg.cp_strategy == "interleave"
        and cfg.pp_size == 1
        and cfg.dp_size == 1
        and (cfg.ep_size or 1) == 1
        and view.attn_cp_size > 1
        and view.attn_cp_size == cfg.tp_size
        and prefill_backend == "dsv4"
        and any(a.startswith("DeepseekV4ForCausalLM") for a in architectures)
    )


@sglang_route(f"{_BCG}.supports_prefill_cp_bcg", versions=VERSIONS, around=True)
def supports_prefill_cp_bcg(orig, server_args) -> bool:
    global on
    if orig(server_args):
        return True
    if requested(server_args):
        on = True
        return True
    return False


class _Graph(NamedTuple):
    """A CP prefill graph's metadata build: the bucket's token count, CP's padded count and local rows."""

    write_tokens: int
    padded_tokens: int
    local_index: Optional[torch.Tensor]


_graph: contextvars.ContextVar[Optional[_Graph]] = contextvars.ContextVar("aklr_dsv4_cp_graph", default=None)


def _cp_active(forward_batch) -> bool:
    from sglang.srt.layers.cp.utils import is_cp_active

    return is_cp_active(forward_batch)


@sglang_route(
    f"{_HIP}.DeepseekV4HipRadixBackend.init_forward_metadata_prefill", versions=VERSIONS, around=True
)
def init_forward_metadata_prefill(
    orig,
    self,
    max_seq_len,
    req_pool_indices,
    seq_lens,
    seq_lens_cpu,
    out_cache_loc,
    num_tokens,
    extend_seq_lens,
    extend_seq_lens_cpu,
    need_compress=True,
    use_prefill_cuda_graph=False,
    compress_gpu_plan=False,
    extend_start_loc=None,
    attach_decode_streams=False,
    low_ratio_decode_rows=False,
    swa_replay_start=None,
    exact_num_tokens=True,
    forward_batch=None,
):
    call = {name: value for name, value in locals().items() if name != "orig"}
    if not (on and use_prefill_cuda_graph and forward_batch is not None and _cp_active(forward_batch)):
        return orig(**call)
    cp_metadata = forward_batch.attn_cp_metadata
    token = _graph.set(
        _Graph(
            write_tokens=out_cache_loc.shape[0],
            padded_tokens=sum(cp_metadata.per_rank_actual_token),
            local_index=getattr(cp_metadata, "local_index", None),
        )
    )
    try:
        return orig(**call)
    finally:
        _graph.reset(token)


@sglang_route(f"{_HIP}.DeepseekV4HipRadixBackend.make_core_attn_metadata", versions=VERSIONS, around=True)
def make_core_attn_metadata(
    orig,
    self,
    req_to_token,
    req_pool_indices_repeated,
    seq_lens_casual,
    max_seq_len,
    out_loc,
    need_compress=True,
    is_prefill=False,
    num_tokens=None,
    dspark_block_size=None,
    swa_replay_start=None,
    num_groups=None,
):
    graph = _graph.get()
    if graph is not None and is_prefill and num_tokens is not None:
        num_tokens = graph.write_tokens
        if swa_replay_start is not None and swa_replay_start.shape[0] < graph.padded_tokens:
            swa_replay_start = torch.nn.functional.pad(
                swa_replay_start, (0, graph.padded_tokens - swa_replay_start.shape[0])
            )
    call = {name: value for name, value in locals().items() if name not in ("orig", "graph")}
    return orig(**call)


@sglang_route(f"{_HIP}.DSV4AttnMetadata.apply_cp_reindex", versions=VERSIONS, around=True)
def apply_cp_reindex(orig, self, num_tokens=None, local_index=None):
    graph = _graph.get()
    if graph is not None and local_index is None:
        return orig(self, num_tokens=graph.write_tokens, local_index=graph.local_index)
    return orig(self, num_tokens=num_tokens, local_index=local_index)


@sglang_route(f"{_SCHEDULER}.run_batch", versions=VERSIONS, around=True)
def run_batch(orig, self, batch, pp_proxy_tensors=None):
    if on:
        setattr(self, _RAN_EXTEND, batch.forward_mode.is_extend())
    return orig(self, batch, pp_proxy_tensors=pp_proxy_tensors)


@sglang_route(f"{_SCHEDULER}._apply_war_barrier", versions=VERSIONS, around=True)
def apply_war_barrier(orig, self):
    if not (on and getattr(self, _RAN_EXTEND, False)):
        return orig(self)
    # SGLang's barrier, as with SGLANG_ENABLE_WAR_BARRIER=1 (which still fences every other step)
    from sglang.srt.environ import envs

    runner = self.model_worker.last_shared_read_runner
    event = runner.shared_read_done_event
    runner.shared_read_done_event = None
    if event is not None and not envs.SGLANG_FORCE_COARSE_WAR_BARRIER.get():
        self.schedule_stream.wait_event(event)
    else:
        self.schedule_stream.wait_stream(self.forward_stream)
    return None
