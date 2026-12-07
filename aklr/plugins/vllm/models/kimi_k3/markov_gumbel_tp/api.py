# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The TP-split Markov chain's api and its vLLM route.

vLLM's Kimi-K3.1 image runs a DSpark draft step's Markov loop through ``akr_sampling.markov_sequential``: the base
logits, then amd_kernels' one launch over the whole vocabulary on every TP rank (else it returns False and vLLM runs
its loop). The route takes that call for the request counts the committed schemas serve and hands it to the op, whose
kernel waits inside itself on every other rank of the TP group: a rank that serves a call while another declines it
leaves the first spinning until its wait gives up. Every decision here therefore reads only what is the same on every
rank: the step's requests and draft steps, vLLM's TP group, whether a graph is being captured, and verdicts the ranks
agree on over the TP group (the dispatcher's, the peer memory's setup, the warm-up's check against amd_kernels' chain).

The kernel keeps its group's state in its own sources (their ``runtime.py``): the route sets it up through the module
of the kernel the dispatcher serves the call with, before that kernel's first call, and watches its FAILED word after
every step (``failstop``). ``AKLR_DISABLE=kimi_k3_markov_gumbel_tp@1.0`` hands every call to the image's chain."""

from __future__ import annotations

import functools
import importlib
import json
import logging

import torch
import torch.distributed as dist

from aklr.core.contract.locate import committed_schema_paths, op_dir
from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.kimi_k3.markov_gumbel_tp import failstop
from aklr.plugins.vllm.models.kimi_k3.markov_gumbel_tp.contract import KIMI_K3_MARKOV_GUMBEL_TP

__all__ = ["ROUTE", "RouteState", "kimi_k3_markov_gumbel_tp", "markov_sequential"]

_LOGGER = logging.getLogger(__name__)
# the last item of the warm-up's verdict keys in place of ``capturing``: its operands are its own, not a step's
_WARM_UP = "warm-up"
# the dispatcher's refusals that read a call's Point (its requests and draft steps) alone, not its operands: agreed
# at one call of a Point (eager, captured or the warm-up's), they hold for every call of it
_POINT_REFUSALS = frozenset(
    (
        FallbackReason.DISABLED,
        FallbackReason.NO_SCHEMA,
        FallbackReason.NO_WORKLOAD,
        FallbackReason.NOT_MEASURED,
        FallbackReason.INACCURATE,
        FallbackReason.NOT_QUALIFIED,
    )
)


class RouteState:
    """What the route keeps between calls in a process: one per process (``ROUTE``)."""

    def __init__(self) -> None:
        # the first eager served call of a device runs every committed request count against amd_kernels' chain
        self.check = True
        self.seen: set[str] = set()
        # the group state by (device, the serving kernel's package), None where the ranks agreed it cannot be set up
        self.groups: dict[tuple[torch.device, str], object | None] = {}
        # the warm-up check's agreed verdict by (device, requests, steps)
        self.checked: dict[tuple[torch.device, int, int], bool] = {}
        # the (device, steps) whose committed request counts every rank has run eagerly
        self.warmed: set[tuple[torch.device, int]] = set()
        # the dispatcher's agreed verdict by (device, requests, steps, capturing), the warm-up's by (device,
        # requests, steps, _WARM_UP): (None, the serving kernel's package) where it serves the call, else (the
        # reason, None)
        self.verdicts: dict[tuple, tuple[FallbackReason | None, str | None]] = {}
        # an identity row mapping by (device, slots): a replicated cache's rows are the request slots
        self.identity: dict[tuple[torch.device, int], torch.Tensor] = {}


ROUTE = RouteState()


@api(KIMI_K3_MARKOV_GUMBEL_TP)
def kimi_k3_markov_gumbel_tp(
    base,
    w1,
    w2,
    input_ids,
    anchor_idx,
    idx_mapping,
    sample_pos,
    temperature,
    seeds,
    row_mapping,
    cache,
    tp_size=8,
    tokens=None,
): ...


def _once(reason: str) -> None:
    """Log each distinct reason the route hands a call back to vLLM, once per process."""
    if reason not in ROUTE.seen:
        ROUTE.seen.add(reason)
        _LOGGER.warning("aklr TP Markov chain route falls back: %s", reason)


@functools.cache
def _committed() -> tuple[frozenset[int], frozenset[int]]:
    """The request counts and the draft step counts the committed schemas serve: any other goes back to vLLM before
    the dispatcher's verdict, which every rank agrees on with a collective at each new count."""
    rows, steps = set(), set()
    for path in committed_schema_paths(op_dir(KIMI_K3_MARKOV_GUMBEL_TP.op_package)):
        schema = json.loads(path.read_text())
        steps.add(schema["axes"]["n_steps"]["value"])
        rows.update(w["axes"]["n_rows"] for w in schema["workloads"])
    return frozenset(rows), frozenset(steps)


def _tp():
    """vLLM's TP group."""
    from vllm.distributed import get_tp_group

    return get_tp_group()


def _step_seconds() -> int:
    """How long vLLM lets a step run: its executor's timeout on a worker's execute_model."""
    from vllm import envs

    return int(envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS)


def _group(device: torch.device, package: str, tp):
    """The group state on ``device`` of the kernel in ``package``, set up through that kernel's runtime over vLLM's
    TP group by the first call that gets here (every rank's, outside a capture), its fail-stop watched after every
    step; None where the ranks agreed it cannot be. The kernel's waits give up no sooner than vLLM gives up on the
    step (a rank late by more than the runtime's own 10 s delays vLLM's own layers as long), as the latent-MoE
    tail's do."""
    key = (device, package)
    if key not in ROUTE.groups:
        runtime = importlib.import_module(f"{package}.runtime")
        group = runtime.setup(tp.cpu_group, tp.rank_in_group, tp.world_size, device)
        if group is not None:
            group.wait_seconds = max(group.wait_seconds, _step_seconds())
            failstop.watch(group)
        ROUTE.groups[key] = group
    return ROUTE.groups[key]


def _all_ranks(ok: bool, cpu_group) -> bool:
    """Whether every rank of ``cpu_group`` (None: this rank alone) passed ``ok``; every rank calls it at the same
    point."""
    if cpu_group is None:
        return ok
    flags = [None] * dist.get_world_size(cpu_group)
    dist.all_gather_object(flags, ok, group=cpu_group)
    return all(flags)


def markov_chain(spec):
    """amd_kernels' fused Markov chain the Kimi-K3.1 image set up for the DSpark speculator ``spec`` (its
    ``_akr_markov``, read here alone): the state its launch takes, None where the image set none up."""
    return getattr(spec, "_akr_markov", None)


@vllm_route(
    "vllm.v1.worker.gpu.spec_decode.dspark.speculator.DSparkSpeculator._sample_sequential",
    "vllm.models.kimi_k3.amd.akr_sampling.markov_sequential",
    versions=("0.0.0+kk31.020490a.rocm100.rocm100",),
)
def markov_sequential(spec, num_reqs, head_hidden):
    """A DSpark draft step's Markov loop after the draft backbone (``_sample_sequential``), where the image has set
    amd_kernels' chain up for the speculator (``spec._akr_markov``): the base logits of the step's ``num_reqs``
    requests' draft positions from ``head_hidden``, then every draft token into ``spec.draft_tokens`` and the logits
    into the draft logits cache (``spec.draft_logits``, its batch-sharded ``row_mapping`` honoured). Returns True, as
    the image's does when its launch serves the step.

    Taken: the request counts of the committed schemas (1 to 16) at their draft steps (4), on a TP group of 8 ranks.
    Every other call stays the image's (amd_kernels' launch, else vLLM's loop).

    vLLM captures its draft steps in graphs, and the dispatcher serves a Point inside a capture only once it ran
    outside one. So the first call every rank's dispatcher agrees to serve, eagerly, sets the kernel's group up and
    runs every committed request count against amd_kernels' chain on the same operands before anything else
    (``_warm``): every rank reaches it at the same point, and no capture then finds a count unwarmed. A count whose
    tokens or cached logits differ on any rank stays with the image.

    What the ranks already agreed on a call's Point goes back before its base logits are computed (``_known``): the
    image computes them again on any call handed back, and a captured graph would replay both."""
    state = markov_chain(spec)
    if state is None:
        _once("the image has no fused Markov chain for this speculator")
        return FallbackReason.OUT_OF_CONTRACT
    if KIMI_K3_MARKOV_GUMBEL_TP.contract_id in env.disabled_contracts():
        return FallbackReason.DISABLED
    steps = spec.num_speculative_steps
    rows, served_steps = _committed()
    if num_reqs not in rows or steps not in served_steps:
        _once(f"{num_reqs} requests of {steps} draft steps, none of the committed schemas'")
        return FallbackReason.NO_WORKLOAD
    if spec.draft_logits is None:
        _once("greedy drafting (no draft logits cache)")
        return FallbackReason.OUT_OF_CONTRACT
    tp = _tp()
    if tp.world_size != KIMI_K3_MARKOV_GUMBEL_TP.attrs["tp_size"].values[0]:
        _once(f"a TP group of {tp.world_size} ranks")
        return FallbackReason.OUT_OF_CONTRACT
    device = head_hidden.device
    capturing = torch.cuda.is_current_stream_capturing()
    key = (device, num_reqs, steps, capturing)
    known = _known(key)
    if known is not None:
        return known
    sample_hidden = head_hidden[spec.sample_indices[: num_reqs * steps]]
    base = spec.model.compute_draft_logits(sample_hidden)
    args, kwargs = _call(spec, base, num_reqs, tp.world_size)
    reason, package = _agreed(args, kwargs, key, tp.cpu_group)
    if reason is not None:
        return reason
    if capturing and (device, package) not in ROUTE.groups:
        _once(
            f"first reached inside a graph capture ({num_reqs} requests): the peer memory is set up, and every "
            "request count warmed, at an eager call"
        )
        return FallbackReason.NOT_WARMED
    if _group(device, package, tp) is None:
        return FallbackReason.OUT_OF_CONTRACT
    if not capturing and (device, steps) not in ROUTE.warmed:
        _warm(spec, device, steps, tp, state)
    if not ROUTE.checked.get((device, num_reqs, steps), True):
        return FallbackReason.INACCURATE
    _served(args, kwargs)
    return True


def _known(key) -> FallbackReason | None:
    """What the ranks already agreed for a call of ``key`` (device, requests, steps, capturing): its own verdict's
    refusal; a refusal of its Point agreed at another call of it (eager, captured or the warm-up's,
    ``_POINT_REFUSALS``); a group of the serving kernel that the ranks could not set up; the warm-up check's
    verdict. None where the call is to be agreed."""
    device, rows, steps, capturing = key
    own, *others = (
        ROUTE.verdicts.get(k, (None, None))
        for k in (key, (device, rows, steps, not capturing), (device, rows, steps, _WARM_UP))
    )
    if own[0] is not None:
        return own[0]
    for reason, _ in others:
        if reason in _POINT_REFUSALS:
            return reason
    if any(
        package is not None and ROUTE.groups.get((device, package), True) is None
        for _, package in (own, *others)
    ):
        return FallbackReason.OUT_OF_CONTRACT
    if not ROUTE.checked.get((device, rows, steps), True):
        return FallbackReason.INACCURATE
    return None


def _call(spec, base, rows: int, world: int):
    """The op's call of the speculator's step: (its tensors, the rest by name). A base not laid out as [rows * steps,
    vocab] rows is passed as is (the dispatcher declines it, on every rank alike)."""
    steps = spec.num_speculative_steps
    if base.dim() == 2 and base.shape[0] == rows * steps and base.is_contiguous():
        base = base.view(rows, steps, base.shape[1])
    head = spec.model.model.markov_head
    cache = spec.draft_logits.values
    row_mapping = spec.draft_logits.row_mapping
    if row_mapping is None:
        row_mapping = _identity(cache.device, spec.temperature.shape[0])
    num_sample = rows * steps
    args = (
        base,
        head.markov_w1.weight,
        head.markov_w2.weight,
        spec.input_buffers.input_ids,
        spec._anchor_idx[:rows],
        spec.sample_idx_mapping[:num_sample].view(rows, steps),
        spec.sample_pos[:num_sample].view(rows, steps),
        spec.temperature,
        spec.seeds,
        row_mapping,
        cache,
    )
    return args, {"tp_size": world, "tokens": spec.draft_tokens[:rows, :steps]}


def _identity(device: torch.device, slots: int) -> torch.Tensor:
    """The row mapping of a replicated cache (``draft_logits_row`` without one: the request slot), made once."""
    key = (device, slots)
    if key not in ROUTE.identity:
        ROUTE.identity[key] = torch.arange(slots, dtype=torch.int32, device=device)
    return ROUTE.identity[key]


def _warm(spec, device: torch.device, steps: int, tp, state) -> None:
    """Every committed request count run once at ``steps`` draft steps, eagerly, through the dispatcher (which serves
    a Point inside a graph capture only once it ran outside one), each checked where ``ROUTE.check`` against amd_kernels'
    chain (the image's ``spec._akr_markov``) on the same private operands: on every rank at the same point, in the
    same order. Its operands are the same on every rank: the speculator's Markov weights, base logits drawn from a
    seeded generator, requests 0..rows - 1 at temperatures 1, 0.7 and 0 in turn, a replicated cache of their own.
    Their verdicts are kept apart from the steps' (``_WARM_UP``): a step's call agrees on its own operands."""
    ROUTE.warmed.add((device, steps))
    fused, reason_of, scratch, _ = state
    head = spec.model.model.markov_head
    w1, w2 = head.markov_w1.weight, head.markov_w2.weight
    vocab = w1.shape[0]
    warmed = []
    for rows in sorted(_committed()[0]):
        gen = torch.Generator(device).manual_seed(rows)
        base = (torch.randn(rows, steps, vocab, generator=gen, device=device) * 4).to(torch.bfloat16)
        slots = torch.arange(rows, device=device)
        ids = (slots.to(torch.int32) * 7919 + 11) % vocab
        idx = slots[:, None].expand(rows, steps).contiguous()
        pos = (slots[:, None] * 37 + torch.arange(1, steps + 1, device=device)).contiguous()
        temperature = torch.tensor([1.0, 0.7, 0.0], device=device).repeat(rows)[:rows].contiguous()
        seeds = slots * 2654435761 + 0x5EED
        mapping = torch.arange(rows, dtype=torch.int32, device=device)
        ours = torch.zeros(rows, steps, vocab, dtype=torch.bfloat16, device=device)
        tokens = torch.zeros(rows, steps, dtype=torch.int64, device=device)
        args = (base, w1, w2, ids, slots, idx, pos, temperature, seeds, mapping, ours)
        kwargs = {"tp_size": tp.world_size, "tokens": tokens}
        reason, _ = _agreed(args, kwargs, (device, rows, steps, _WARM_UP), tp.cpu_group)
        if reason is not None:
            continue
        _served(args, kwargs)
        if ROUTE.check:
            theirs, their_tokens = torch.zeros_like(ours), torch.zeros_like(tokens)
            their_args = (
                base,
                w1,
                w2,
                ids,
                slots,
                their_tokens,
                idx,
                pos,
                temperature,
                seeds,
                theirs,
                scratch,
            )
            same = True
            if reason_of(*their_args) is None:
                fused(*their_args)
                same = torch.equal(tokens, their_tokens) and torch.equal(ours, theirs)
            ROUTE.checked[(device, rows, steps)] = _all_ranks(same, tp.cpu_group)
        warmed.append(rows)
    _LOGGER.warning(
        "aklr TP Markov chain: %d request counts of %d draft steps run eagerly before any graph capture (%s); against "
        "amd_kernels' chain: %s",
        len(warmed),
        steps,
        ", ".join(map(str, warmed)),
        "every one bit for bit"
        if all(ROUTE.checked.get((device, r, steps), True) for r in warmed)
        else "some differ (kept with the image)",
    )


def _why(args, kwargs) -> str:
    """Which rule of the contract or of AKLR's dispatch key the call breaks, as far as the route can tell: the TP size
    outside the contract's values, a shape outside its axes, else the dispatch key's own rules (a tensor's dtype,
    alignment, strides, a written tensor's shared bytes: ``declined_rule``)."""
    from aklr.plugins.vllm.models.kimi_k3.layer_post.api import declined_rule

    contract = KIMI_K3_MARKOV_GUMBEL_TP
    names = ("base", "w1", "w2", "input_ids", "anchor_idx", "idx_mapping", "sample_pos", "temperature", "seeds",
             "row_mapping", "cache")  # fmt: skip
    call = dict(zip(names, args, strict=True)) | kwargs
    values = contract.attrs["tp_size"].values
    if kwargs["tp_size"] not in values:
        return f"tp_size {kwargs['tp_size']} is none of the contract's {list(values)}"
    base, cache = call["base"], call["cache"]
    if base.dim() != 3 or cache.dim() != 3 or tuple(cache.shape[1:]) != tuple(base.shape[1:]):
        return f"shapes: base {tuple(base.shape)}, cache {tuple(cache.shape)}"
    return declined_rule(contract, call)


def _layout(args, kwargs) -> str:
    """The call as the dispatch key reads it: each tensor's shape, strides, dtype and first byte's offset past 16."""
    parts = []
    for i, value in enumerate((*args, *kwargs.values())):
        if hasattr(value, "data_ptr"):
            dtype = str(value.dtype).removeprefix("torch.")
            parts.append(
                f"#{i} {tuple(value.shape)}/{tuple(value.stride())} {dtype} +{value.data_ptr() % 16}"
            )
        else:
            parts.append(f"#{i}={value!r}")
    return ", ".join(parts)


def _agreed(args, kwargs, key, cpu_group) -> tuple[FallbackReason | None, str | None]:
    """The dispatcher's verdict on the call, the same on every rank of ``cpu_group``: (None, the package of the kernel
    it serves the call with) where every rank's serves it, else (the reason of the first rank, in rank order, whose
    declines it, None), logged once with the rule the call breaks where it is out of the contract. Agreed at a key's
    first call, which every rank reaches at the same point, and kept for the key's later calls, but for NOT_WARMED:
    a Point warms at its first eager call."""
    if key in ROUTE.verdicts:
        return ROUTE.verdicts[key]
    served = kimi_k3_markov_gumbel_tp.serving(*args, **kwargs)
    local = served.value if isinstance(served, FallbackReason) else None
    reasons = [local]
    if cpu_group is not None:
        reasons = [None] * dist.get_world_size(cpu_group)
        dist.all_gather_object(reasons, local, group=cpu_group)
    verdict = next((FallbackReason(r) for r in reasons if r is not None), None)
    if verdict is not None:
        rule = f" ({_why(args, kwargs)})" if verdict is FallbackReason.OUT_OF_CONTRACT else ""
        _once(f"the dispatcher's verdict: {verdict.value}{rule}: {_layout(args, kwargs)}")
    # the kernel's module (aklr's Python builders' metadata): its package holds the kernel's other sources
    package = None if verdict is not None else served.misc["module_name"].rpartition(".")[0]
    if verdict is not FallbackReason.NOT_WARMED:
        ROUTE.verdicts[key] = (verdict, package)
    return verdict, package


def _served(args, kwargs) -> None:
    """The op on a call every rank's dispatcher agreed to serve: this rank declining it now would leave the others
    waiting in the kernel, so it raises instead."""
    out = kimi_k3_markov_gumbel_tp(*args, **kwargs)
    if isinstance(out, FallbackReason):
        raise RuntimeError(
            f"aklr TP Markov chain: this rank's dispatcher declines ({out.value}) a call every TP rank's agreed to "
            "serve; the other ranks have launched it (AKLR_DISABLE=kimi_k3_markov_gumbel_tp@1.0 runs the image's chain)"
        )
