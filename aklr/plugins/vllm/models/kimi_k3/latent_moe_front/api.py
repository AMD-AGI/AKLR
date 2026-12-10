# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The latent-MoE front's api and its vLLM routes.

vLLM 0.34.0 runs every MoE layer of Kimi-K3 on its stock path (``KimiMoE.forward``, ``models/kimi_k3/amd/linear.py``):
the gate's GEMM, then in the runner the latent down projection's GEMM and, after the shared experts have started on
their own stream, the router's top-k and aiter's fused MoE. The op computes the gate's logits, the top-k and the
latent rows in one launch; the routes run it where the layer starts and hand its outputs to vLLM's own calls.
vLLM 0.35.0 runs the same path inside its merged front (``forward_merged_front``, where it has concatenated the
shared experts' gate-up, the gate and the projection's weights on gfx950: ``merged_front_weight``), except at the
rows it runs that one merged GEMM for instead (``_merged_front_core``: above the shared experts' stream threshold,
up to 4096): at those rows the layer stays vLLM's.

- ``KimiMoE.forward`` (the decoder layer calls it as ``self.mlp(hidden_states)``): the op on the layer's rows where
  it serves them, then vLLM's own forward, with the outputs kept while it runs;
- the gate's forward returns the op's logits;
- the runner's ``apply_routed_input_transform`` returns the op's latent rows beside the layer's rows, as vLLM's own
  returns them;
- the router's ``select_experts`` returns the op's top-k tensors where the router would compute them from these
  logits as the op does (sigmoid scores, the gate's bias, one group, renormalized, nothing done to the ids after).

Each of these is a value vLLM's own call computes from the same rows, so a call the routes do not answer (another
caller, a router the op is not) computes it as before: every route answers only for the memory of the rows and
logits the op was given and wrote. ``AKLR_DISABLE=kimi_k3_latent_moe_front@1.0`` runs vLLM's own calls.

The op's kernels wait inside a launch, one workgroup for another, and a wait that gives up fails its tokens and goes
on. Before the first launch of a row count the route makes the waits of the kernel that serves it last as long as
vLLM lets a step run (``_raise_waits``): one gives up only after vLLM has stopped the step, never in a step whose
output leaves.

Where kimi_k3_latent_moe_front_fp8 has a measured schema (its dispatcher would serve a call of its rows), the route
serves the layer's rows on it: the latent down projection's weight float8_e4m3fn, a float32 scale a row (the
weight's copy quantized once, ``_fp8_weights``), the rows, the gate and the top-k as the bf16 op's. The copy (about
26 MB a layer: 2.4 GB on a rank for Kimi-K3's 92) is made at the layer's first call outside a graph capture (vLLM's
profiling run, so its memory counts there), and only then; a call the fp8 op declines runs the bf16 op.
``AKLR_DISABLE=kimi_k3_latent_moe_front_fp8@1.0`` keeps every layer on the bf16 op.

Each worker's log says what the routes do, at warning level, each line once: ``aklr latent-MoE front route serves:
first at <rows> rows, layer <index>`` at the first call the op serves; ``aklr latent-MoE front route falls back:
<what>`` for each distinct reason the routes leave a layer to vLLM, with the row count of its first call."""

from __future__ import annotations

import dataclasses
import functools
import importlib
import json
import logging
import threading

import torch

from aklr.core.contract.locate import committed_schema_paths, op_dir
from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.models.kimi_k3.latent_moe_front.contract import (
    KIMI_K3_LATENT_MOE_FRONT,
    KIMI_K3_LATENT_MOE_FRONT_FP8,
)

__all__ = ["kimi_k3_latent_moe_front", "kimi_k3_latent_moe_front_fp8"]

_LOGGER = logging.getLogger(__name__)
_K3 = ("0.34.0", "0.35.0")
_GROUP = "kimi_k3.latent_moe_front"
_KIMI = "vllm.models.kimi_k3.amd"
_KIMI_MOE = f"{_KIMI}.linear.KimiMoE"
_RUNNER = f"{_KIMI}.latent_moe_runner.ROCmLatentMoERunner"
_FUSED_MOE = "vllm.model_executor.layers.fused_moe"
# vLLM's routers whose choice is the op's for sigmoid scores, the layer's bias and one group
_ROUTERS = ("GroupedTopKRouter", "FusedTopKBiasRouter")


@api(KIMI_K3_LATENT_MOE_FRONT)
def kimi_k3_latent_moe_front(
    x,
    gate_weight,
    correction_bias,
    down_weight,
    topk_weights,
    topk_ids,
    routed_scaling_factor=1.0,
    logits=None,
    latent=None,
): ...


@api(KIMI_K3_LATENT_MOE_FRONT_FP8)
def kimi_k3_latent_moe_front_fp8(
    x,
    gate_weight,
    correction_bias,
    down_weight,
    down_scale,
    topk_weights,
    topk_ids,
    routed_scaling_factor=1.0,
    logits=None,
    latent=None,
): ...


@dataclasses.dataclass
class _Kept:
    """The op's outputs for a layer's rows while vLLM's forward of the layer runs: the layer, its rows (by memory and
    shape), the logits, the latent rows and the top-k tensors."""

    moe: object
    rows: tuple
    logits: torch.Tensor
    latent: torch.Tensor
    topk: tuple


class _Call(threading.local):
    """The layer's kept outputs, a thread's own (micro-batches may run their layers on threads of their own)."""

    kept: _Kept | None = None


_CALL = _Call()
_SAID: set[str] = set()
# (op, device, rows) whose serving kernel's waits were raised, or that the dispatcher declined but for warm-up
_RAISED: set[tuple[str, torch.device, int]] = set()
# a layer's fp8 copy of its down weight (codes, row scales), or None where the fp8 op serves none, by id(layer)
_FP8: dict[int, tuple[torch.Tensor, torch.Tensor] | None] = {}


@vllm_route(f"{_KIMI}.linear.KimiDecoderLayer.forward", f"{_KIMI_MOE}.forward", versions=_K3, group=_GROUP)
def _moe(self, hidden_states):
    """vLLM's own ``KimiMoE.forward``, with the op's outputs for the layer's rows kept for the routes below where
    the op serves them; else vLLM's forward untouched. The decoder layer calls it from ``forward`` and from
    ``forward_attn_residual``: the hook's check of the caller passes on ``forward(`` in ``KimiDecoderLayer.forward``'s
    own definition."""
    kept = _front(self, hidden_states)
    if kept is None:
        return FallbackReason.OUT_OF_CONTRACT
    _CALL.kept = kept
    try:
        return original(_moe)(self, hidden_states)
    finally:
        _CALL.kept = None


@vllm_route(
    f"{_KIMI_MOE}.forward",
    f"{_FUSED_MOE}.router.gate_linear.GateLinear.forward",
    versions=_K3,
    group=_GROUP,
)
def _gate(self, x):
    """The op's logits for the kept layer's gate and rows, as ``GateLinear.forward`` returns them; any other call
    is vLLM's GEMM. No function of vLLM's names ``forward`` where it calls the gate (the call goes through
    ``Module.__call__``): the hook's check of the caller passes on ``forward(`` in ``KimiMoE.forward``'s own
    definition."""
    kept = _CALL.kept
    if kept is None or self is not kept.moe.gate or _rows(x) != kept.rows:
        return FallbackReason.OUT_OF_CONTRACT
    return (kept.logits, None) if self.return_bias else kept.logits


@vllm_route(
    f"{_RUNNER}._fused_forward",
    f"{_FUSED_MOE}.runner.moe_runner.MoERunner.apply_routed_input_transform",
    versions=_K3,
    group=_GROUP,
)
def _routed_input(self, hidden_states):
    """The op's latent rows for the kept layer's runner and rows, beside the rows for the shared experts, as vLLM's
    own returns them; any other call is vLLM's projection."""
    kept = _CALL.kept
    if kept is None or self is not kept.moe.experts or _rows(hidden_states) != kept.rows:
        return FallbackReason.OUT_OF_CONTRACT
    return kept.latent, hidden_states


@vllm_route(
    f"{_FUSED_MOE}.runner.moe_runner.MoERunner._apply_quant_method",
    f"{_FUSED_MOE}.router.fused_moe_router.FusedMoERouter.select_experts",
    versions=_K3,
    group=_GROUP,
)
def _select_experts(self, hidden_states, router_logits, topk_indices_dtype=None, *, input_ids=None):
    """The op's top-k tensors for the kept layer's router and the op's logits, where the router asks for int32 ids;
    any other call is vLLM's routing (from the same logits)."""
    kept = _CALL.kept
    if (
        kept is None
        or self is not kept.moe.experts.router
        or not _same(router_logits, kept.logits)
        or topk_indices_dtype not in (None, torch.int32)
    ):
        return FallbackReason.OUT_OF_CONTRACT
    return kept.topk


def _front(moe, x) -> _Kept | None:
    """The op's outputs for ``moe``'s rows ``x``, or None where the routes leave the layer to vLLM: the stock path
    makes the calls the routes answer with what the op computes (``_not_the_ops``), a committed schema has a
    workload of the rows and the op's dispatcher takes the call."""
    n = x.shape[0] if x.dim() == 2 else -1
    fp8 = _fp8_weights(moe, x)
    other = _not_the_ops(moe, x)
    if other is not None:
        _falls_back(other, n)
        return None
    if n not in _committed_rows():
        _falls_back("rows no kernel is committed for", n)
        return None
    router = moe.experts.router
    device = x.device
    topk = (
        torch.empty((n, router.top_k), dtype=torch.float32, device=device),
        torch.empty((n, router.top_k), dtype=torch.int32, device=device),
    )
    logits = torch.empty((n, moe.gate.weight.shape[0]), dtype=torch.float32, device=device)
    transform = moe.experts.routed_input_transform
    latent = torch.empty((n, transform.weight.shape[0]), dtype=x.dtype, device=device)
    args = (x, moe.gate.weight.data, moe.gate.e_score_correction_bias.data, transform.weight.data, *topk)
    kwargs = {
        "routed_scaling_factor": float(router.routed_scaling_factor),
        "logits": logits,
        "latent": latent,
    }
    served = FallbackReason.OUT_OF_CONTRACT
    if fp8 is not None:
        fp8_args = (*args[:3], *fp8, *args[4:])
        if ("fp8", device, n) not in _RAISED:
            _raise_waits(kimi_k3_latent_moe_front_fp8, ("fp8", device, n), fp8_args, kwargs)
        served = kimi_k3_latent_moe_front_fp8(*fp8_args, **kwargs)
        what = "the fp8 op"
        if isinstance(served, FallbackReason):
            _falls_back(f"the fp8 op declines ({served.value}): the bf16 op", n)
    if isinstance(served, FallbackReason):
        if ("bf16", device, n) not in _RAISED:
            _raise_waits(kimi_k3_latent_moe_front, ("bf16", device, n), args, kwargs)
        served, what = kimi_k3_latent_moe_front(*args, **kwargs), "the op"
    if isinstance(served, FallbackReason):
        _falls_back(f"the op declines ({served.value})", n)
        return None
    logits, weights, ids, latent = served
    _serves(n, getattr(moe, "layer_idx", None), what)
    return _Kept(moe, _rows(x), logits, latent, (weights, ids))


def _raise_waits(op, key: tuple, args, kwargs) -> None:
    """Before the first launch of ``op`` at a row count on a device (``key``): the waits of the kernel the
    dispatcher serves the call with give up no sooner than vLLM gives up on the step (its runtime's
    ``FrontState.wait_seconds``, which its launches' builds read). A call the dispatcher declines for warm-up is asked
    again at the next."""
    device = args[0].device
    served = op.serving(*args, **kwargs)
    if isinstance(served, FallbackReason):
        if served is not FallbackReason.NOT_WARMED:
            _RAISED.add(key)
        return
    # the kernel's module (aklr's Python builders' metadata): its package holds the kernel's other sources
    runtime = importlib.import_module(f"{served.misc['module_name'].rpartition('.')[0]}.runtime")
    state = runtime.state(device.index)
    state.wait_seconds = max(state.wait_seconds, _step_seconds())
    _RAISED.add(key)


def _fp8_weights(moe, x) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The layer's fp8 copy of its down weight (float8_e4m3fn codes, float32 row scales [rows, 1]: max |row| / 448,
    the codes to nearest, kimi_k3_fp8_linear's format) where the fp8 op would serve a call of its rows, else None;
    decided at the layer's first call outside a graph capture (vLLM's profiling run, so that the copy's memory counts
    there), by the dispatcher's answer for a call of the op's fewest rows."""
    key = id(moe)
    if key in _FP8:
        return _FP8[key]
    if torch.cuda.is_current_stream_capturing():
        return None
    try:
        weight = moe.experts.routed_input_transform.weight.data
        gate = moe.gate
    except AttributeError:
        _FP8[key] = None
        return None
    rows = min(_fp8_rows(), default=None)
    if rows is None or weight.dtype != torch.bfloat16 or weight.dim() != 2:
        _FP8[key] = None
        return None
    device = weight.device
    probe = (
        torch.empty((rows, weight.shape[1]), dtype=torch.bfloat16, device=device),
        gate.weight.data,
        gate.e_score_correction_bias.data,
        torch.empty(weight.shape, dtype=torch.float8_e4m3fn, device=device),
        torch.empty((weight.shape[0], 1), dtype=torch.float32, device=device),
        torch.empty((rows, moe.experts.router.top_k), dtype=torch.float32, device=device),
        torch.empty((rows, moe.experts.router.top_k), dtype=torch.int32, device=device),
    )
    served = kimi_k3_latent_moe_front_fp8.serving(
        *probe,
        routed_scaling_factor=1.0,
        logits=torch.empty((rows, gate.weight.shape[0]), dtype=torch.float32, device=device),
        latent=torch.empty((rows, weight.shape[0]), dtype=torch.bfloat16, device=device),
    )
    if isinstance(served, FallbackReason) and served is not FallbackReason.NOT_WARMED:
        _falls_back(f"no fp8 op ({served.value}): the bf16 op", x.shape[0])
        _FP8[key] = None
        return None
    rows_ = weight.float()
    scale = rows_.abs().amax(dim=1, keepdim=True).clamp_min(1e-30) / 448.0
    codes = (rows_ / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    _FP8[key] = (codes.contiguous(), scale.contiguous())
    if "fp8 copies" not in _SAID:
        _SAID.add("fp8 copies")
        _LOGGER.warning("aklr latent-MoE front route: the down weights' fp8 copies made (the fp8 op serves)")
    return _FP8[key]


@functools.cache
def _fp8_rows() -> frozenset[int]:
    """The row counts kimi_k3_latent_moe_front_fp8's committed schemas have a workload of."""
    rows: set[int] = set()
    for path in committed_schema_paths(op_dir(KIMI_K3_LATENT_MOE_FRONT_FP8.op_package)):
        data = json.loads(path.read_text())
        if data["contract_id"] == KIMI_K3_LATENT_MOE_FRONT_FP8.contract_id:
            rows.update(workload["axes"]["n_tokens"] for workload in data["workloads"])
    return frozenset(rows)


def _step_seconds() -> int:
    """How long vLLM lets a step run: its executor's timeout on a worker's execute_model."""
    from vllm import envs

    return int(envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS)


def _not_the_ops(moe, x) -> str | None:
    """What keeps vLLM's stock path from computing, for this layer and these rows, the op's outputs where the
    routes answer its calls with them (the first that applies, in the route's log's words), or None:

    - bf16 rows of the layer's width in one piece, a step that is not split into micro-batches (a path the op was
      not measured on; the kernels' scratch is a stream's own, so fronts on two streams may overlap) and not
      batch-invariant (vLLM's gate is then a bf16 GEMM cast to float32);
    - a runner that hands the router the gate's logits and the projection's rows as they are: no gate of its own,
      no naive dispatch, no prefill context parallelism, experts that are not monolithic (those route by
      themselves and never ask the router);
    - a gate that returns float32 logits of the rows as they are (an unquantized bf16 weight, no bias);
    - a latent projection that is the rows times its unquantized weight (no bias);
    - a router whose choice is the op's: sigmoid scores, this layer's bias, one group, renormalized, with nothing
      done to the ids after (no fused shared experts, no padding rows skipped, no hash table, no vision bias, no
      EPLB map, no capture or replay of the choice)."""
    gate, runner = moe.gate, moe.experts
    router = runner.router
    transform = getattr(runner, "routed_input_transform", None)
    checks = (
        ("rows that are not bf16", lambda: x.dtype != torch.bfloat16),
        ("rows that are not a matrix", lambda: x.dim() != 2),
        ("rows in more than one piece", lambda: not x.is_contiguous()),
        ("micro-batches", _micro_batched),
        ("batch-invariant mode", lambda: _vllm_flag("VLLM_BATCH_INVARIANT")),
        # vLLM 0.35.0's one GEMM for the shared experts' gate-up, the gate and the projection at these rows: its
        # forward then asks none of the routes for the op's outputs
        ("vLLM's merged front GEMM", lambda: _merged_gemm(moe, x.shape[0])),
        ("a gate inside the runner", lambda: getattr(runner, "gate", None) is not None),
        (
            "dispatch and combine around the experts",
            lambda: getattr(runner, "do_naive_dispatch_combine", False),
        ),
        (
            "prefill context parallel",
            lambda: getattr(getattr(runner, "moe_config", None), "pcp_size", 1) != 1,
        ),
        (
            "monolithic experts",
            lambda: getattr(getattr(runner, "_quant_method", None), "is_monolithic", False),
        ),
        ("a gate whose logits are not float32", lambda: gate.out_dtype != torch.float32),
        ("a gate with a bias", lambda: getattr(gate, "bias", None) is not None),
        ("a gate that is quantized", lambda: not gate.is_unquantized),
        ("no latent projection", lambda: transform is None),
        ("a projection with a bias", lambda: getattr(transform, "bias", None) is not None),
        (
            "a projection that is quantized",
            lambda: type(getattr(transform, "quant_method", None)).__name__ != "UnquantizedLinearMethod",
        ),
        (f"another router ({type(router).__name__})", lambda: type(router).__name__ not in _ROUTERS),
        ("scores that are not sigmoid", lambda: router.scoring_func != "sigmoid"),
        ("weights that are not renormalized", lambda: not router.renormalize),
        ("a router without a correction bias", lambda: router.e_score_correction_bias is None),
        (
            "another correction bias than the gate's",
            lambda: not _same(router.e_score_correction_bias.data, gate.e_score_correction_bias.data),
        ),
        (
            "expert groups",
            lambda: getattr(router, "num_expert_group", 1) != 1 or getattr(router, "topk_group", 1) != 1,
        ),
        ("fused shared experts", lambda: getattr(router, "num_fused_shared_experts", 0)),
        ("padding rows skipped", lambda: getattr(router, "skip_padding", False)),
        ("a hash table", lambda: getattr(router, "_hash_indices_table", None) is not None),
        ("a vision bias", lambda: getattr(router, "bias_vl", None) is not None),
        ("EPLB", lambda: getattr(router, "eplb_state", None) is not None),
        ("a routing capture", lambda: getattr(router, "capture_fn", None) is not None),
        ("a routing replay", lambda: getattr(router, "_routing_replay_out", None) is not None),
    )
    return next((what for what, applies in checks if _applies(applies)), None)


def _merged_gemm(moe, rows: int) -> bool:
    """Whether vLLM 0.35.0's merged front runs its one GEMM at ``rows`` rows of ``moe`` (``_merged_front_core``):
    the layer has the merged weight, and the rows are past the shared experts' stream threshold (or that stream is
    off) and at most 4096; at fewer it asks the gate and the projection, whose calls the routes answer."""
    if getattr(moe, "merged_front_weight", None) is None:
        return False
    from vllm import envs

    gate_and_projection = rows > 4096 or (
        not envs.VLLM_DISABLE_SHARED_EXPERTS_STREAM
        and rows <= envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD
    )
    return not gate_and_projection


def _vllm_flag(name: str) -> bool:
    """vLLM's environment switch ``name``; off where there is no vLLM."""
    try:
        from vllm import envs
    except ImportError:
        return False
    return bool(getattr(envs, name, False))


def _micro_batched() -> bool:
    """Whether the step runs as micro-batches (dual-batch overlap or vLLM's ubatching)."""
    try:
        from vllm.forward_context import get_forward_context, is_forward_context_available
    except ImportError:
        return False
    return is_forward_context_available() and get_forward_context().ubatch_slices is not None


def _applies(check) -> bool:
    """Whether ``check()`` holds; a check that cannot be read (an attribute this vLLM does not have) holds, so that
    the layer stays on vLLM's path."""
    try:
        return bool(check())
    except Exception:  # noqa: BLE001 -- what an object of another vLLM lacks
        return True


@functools.cache
def _committed_rows() -> frozenset[int]:
    """The row counts the op's committed schemas have a workload of: any other count is no call of the op's."""
    rows: set[int] = set()
    for path in committed_schema_paths(op_dir(KIMI_K3_LATENT_MOE_FRONT.op_package)):
        rows.update(workload["axes"]["n_tokens"] for workload in json.loads(path.read_text())["workloads"])
    return frozenset(rows)


def _falls_back(reason: str, rows: int) -> None:
    """One line for each distinct reason the routes leave a layer to vLLM, once per process (the first call's row
    count is not part of the reason): a warning, so that it shows at any vLLM log level."""
    if reason not in _SAID:
        _SAID.add(reason)
        _LOGGER.warning("aklr latent-MoE front route falls back: %s, first at %d rows", reason, rows)


def _serves(rows: int, layer: int | None, what: str = "the op") -> None:
    """The route's line on each op's first served call."""
    if f"serves {what}" not in _SAID:
        _SAID.add(f"serves {what}")
        _LOGGER.warning(
            "aklr latent-MoE front route serves %s: first at %d rows%s",
            what,
            rows,
            "" if layer is None else f", layer {layer}",
        )


def _rows(x) -> tuple:
    """Rows by their memory and shape: KimiMoE.forward hands its callees a view of the rows, another object of the
    same memory."""
    return x.data_ptr(), tuple(x.shape)


def _same(a, b) -> bool:
    """Whether ``a`` is ``b``'s bytes: a parameter's ``.data`` is a new tensor at each read."""
    return a.data_ptr() == b.data_ptr() and a.shape == b.shape and a.dtype == b.dtype
