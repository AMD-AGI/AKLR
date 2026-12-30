# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3 and Kimi-K3.1 decoder layers from o_proj on as one launch (kimik3_post_attn) on SGLang 1.0.0's own path,
without --enable-amd-monokernel.

Everything is decided before any graph is captured, and the same on every TP rank: at the end of the model's load
each rank states why it cannot take the launch and which step shapes it would route, and the ranks gather both; then
each rank's dispatcher is asked, launching nothing, which of those shapes it serves for every variant of the layers,
and a shape any rank declines is left to SGLang; then each rank compiles every variant of the remaining shapes and
builds its own buffers, launching nothing, and each maps the others' buffers from what they offered, the ranks
gathering after both, so that a rank that cannot leaves the layers to SGLang on every rank before any is in a launch;
then every variant is launched once on every rank, outside any capture, and the ranks gather that too. A step is then
routed by its own shape alone
(``routed_rows``), which every rank reads alike. A captured graph cannot fall back within a step, so a launch that
declines after that is an error.

Kimi-K3.1's DSA layers can take their attention in a routed step from one launch more (``dsa_front_route``), loaded the
same way after this one. Where a rank cannot, their attention stays SGLang's and this route is as without it.

The MLA layers' attention of those steps is one launch too where every rank serves it (mla_front_route), and so is
the KDA layers' (kda_front_route), else SGLang's own.

With --enable-amd-monokernel SGLang's monokernel owns these layers: nothing here is installed.
"""

from __future__ import annotations

import copy
import logging
import sys
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.models.kimi_k3 import dsa_front_route, kda_front_route, mla_front_route

__all__ = ["agreed", "default_kernel", "install", "install_after_load", "routed_rows", "step_shapes"]

_LOGGER = logging.getLogger(__name__)

# rows of the verify steps of one and two whole requests, by model: the widths the launch is measured at
WIDTHS = {"KimiK3ForConditionalGeneration": (8, 16), "KimiK31ForConditionalGeneration": (5, 10)}
TP_SIZE = 8
MAX_BANK_BLOCKS = 8


def default_kernel() -> Callable:
    """``post_attn/``'s kimi_k3_post_attn: the copy whose front takes the shared experts' gate and up into SiTU in
    fp32, as SGLang 1.0.0 does. Where no schema of it is served (none with measured values) every warm-up launch
    declines, so nothing is installed."""
    from aklr.plugins.sglang.models.kimi_k3.post_attn.api import kimi_k3_post_attn

    return kimi_k3_post_attn


def step_shapes(widths: Sequence[int], tokens: int, capture_bs: Sequence[int]) -> frozenset[tuple[int, int]]:
    """(requests, rows) of the widths of whole requests that have a decode graph of their own. A step pads up to the
    next captured size, so a width without one is never seen; with no captured graphs every width is seen as it is."""
    return frozenset(
        (w // tokens, w) for w in widths if w % tokens == 0 and (not capture_bs or w // tokens in capture_bs)
    )


def agreed(states: Sequence[tuple[Sequence[str], frozenset]]) -> tuple[list[str], frozenset]:
    """(reasons, shapes) over the ranks' (reasons, shapes): no shapes where any rank has a reason or they differ."""
    reasons = [f"rank {rank}: {why}" for rank, (whys, _) in enumerate(states) for why in whys]
    shapes = {s for _, s in states}
    if len(shapes) > 1:
        reasons.append(f"the ranks see different step shapes: {sorted(sorted(s) for s in shapes)}")
    if reasons:
        return reasons, frozenset()
    served = shapes.pop()
    return ([], served) if served else (["no decode graph of one or two whole requests"], frozenset())


def routed_rows(forward_batch: Any, served: frozenset[tuple[int, int]]) -> int | None:
    """The step's rows where it is a routed verify step, else None. Reads only what every rank has alike."""
    if not served or not forward_batch.forward_mode.is_target_verify():
        return None
    requests, rows = int(forward_batch.batch_size), int(forward_batch.input_ids.shape[0])
    return rows if (requests, rows) in served else None


def _gather_tp(obj: Any) -> list[Any]:
    import torch.distributed as dist
    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().tp_group
    out: list[Any] = [None] * group.world_size
    dist.all_gather_object(out, obj, group=group.cpu_group)
    return out


def _mono_enabled() -> bool:
    from sglang.srt.runtime_context import get_exec

    return bool(get_exec().kernel.enable_amd_monokernel)


def _covered(model: Any) -> dict[int, Any]:
    return {
        i: layer for i, layer in enumerate(model.language_model.model.layers) if hasattr(layer.mlp, "experts")
    }


def _server_reasons(runner: Any) -> list[str]:
    """Why the server's setup keeps the launch off, asked before any layer is read."""
    import torch.distributed as dist
    from sglang.srt.kernel_plugins.amd.binding import features_in_use
    from sglang.srt.runtime_context import get_parallel, get_server_args

    from aklr.plugins.sglang.models import moe_blocks
    from aklr.plugins.sglang.monokernels.kimik3 import spec

    parallel = get_parallel()
    if parallel.pp_size > 1:
        return ["pipeline parallelism: the layer list holds stand-ins for the other stages' layers"]
    if parallel.tp_size != TP_SIZE or dist.get_world_size() != TP_SIZE:
        return [
            f"TP{parallel.tp_size} in a default group of {dist.get_world_size()} ranks: the launch is built "
            f"for a default group of TP{TP_SIZE} ranks alone"
        ]
    member = spec.SPEC_K31 if type(runner.model).__name__ == "KimiK31ForConditionalGeneration" else spec.SPEC
    unaccepted = sorted(features_in_use(get_server_args()) - member.features, key=lambda f: f.name)
    reasons = [f"{f.value} is in use, which the monokernel's spec does not accept" for f in unaccepted]
    if moe_blocks.runtime_falls_back():
        reasons.append(
            "SGLang's MoE settings keep these calls on SGLang (EPLB, expert recording, returned or "
            "simulated routing and the like)"
        )
    return reasons


def _local_reasons(runner: Any) -> list[str]:
    """Why this rank cannot take the launch: the server's setup, then the checks the monokernel's spec makes of
    the config and each layer."""
    from aklr.plugins.sglang.monokernels.kimik3 import spec

    if unsupported := _server_reasons(runner):
        return unsupported
    reasons = list(spec.config_disable_reasons(None, runner.model_config.hf_config))
    backbone, covered = runner.model.language_model.model, _covered(runner.model)
    if not covered or backbone.attn_bank is None:
        return [*reasons, "no layer with a latent MoE, or no attention-residual bank"]
    reasons += [why for i, layer in covered.items() for why in spec.layer_reasons(i, layer)]
    # the routed forward does not call the layer's DWDP hooks around its attention
    reasons += [
        f"layer {i}: KDA DWDP"
        for i, layer in covered.items()
        if getattr(layer, "_kda_dwdp", None) is not None
    ]
    if max(spec.variant(layer)[0] for layer in covered.values()) > MAX_BANK_BLOCKS:
        reasons.append(f"a layer reads more than {MAX_BANK_BLOCKS} bank rows")
    return reasons


def _served_shapes(runner: Any, widths: Sequence[int]) -> frozenset[tuple[int, int]]:
    from sglang.srt.runtime_context import get_exec, get_spec

    graph = get_exec().graph.cuda_graph_config
    capture_bs = [] if graph is None else list(graph.decode.bs or [])
    return step_shapes(widths, int(get_spec().speculative_num_draft_tokens or 1), capture_bs)


def install(
    runner: Any,
    *,
    kernel: Callable | None = None,
    dsa: Callable | None = None,
    gather: Callable[[Any], list] = _gather_tp,
    mono_enabled: Callable[[], bool] = _mono_enabled,
    front_kernel: Callable | None = None,
    kda_front_kernel: Callable | None = None,
) -> list[str]:
    """Wrap the covered layers where every rank can; else change nothing. Returns why not (empty: installed).

    The checks before the first ``gather`` read only what every rank has alike, so all ranks reach it or none does."""
    if mono_enabled():
        _LOGGER.warning(
            "aklr Kimi-K3 kda_front route not installed: --enable-amd-monokernel: the monokernel launches "
            "kimik3_kda_front itself"
        )
        return ["--enable-amd-monokernel: SGLang's monokernel owns these layers"]
    if getattr(runner, "is_draft_worker", False):
        return ["a draft worker"]
    widths = WIDTHS.get(type(runner.model).__name__)
    if widths is None:
        return ["not Kimi-K3 or Kimi-K3.1"]
    reasons, served = agreed(gather((_local_reasons(runner), _served_shapes(runner, widths))))
    if reasons:
        return reasons
    kernel = kernel or default_kernel()
    # every rank drops the same shapes before any launch: a rank whose dispatcher declines would otherwise leave
    # its peers waiting inside a launch
    declined = gather(_declines(runner.model, served, kernel))
    why = [f"rank {rank}: {text}" for rank, by_shape in enumerate(declined) for text in by_shape.values()]
    served = served.difference(*declined)
    if not served:
        return why
    prepared = gather(_prepare_each_variant(runner.model, served, kernel))
    if reasons := [f"rank {rank}: {text}" for rank, (text, _) in enumerate(prepared) if text]:
        return reasons
    connected = gather(_connect(runner.model, [offers for _, offers in prepared]))
    if reasons := [f"rank {rank}: {text}" for rank, text in enumerate(connected) if text]:
        return reasons
    failed = gather(_launch_each_variant(runner.model, served, kernel))
    if any(failed):
        reasons = [f"rank {rank}: {f[1]}" for rank, f in enumerate(failed) if f]
        if len({f and f[0] for f in failed}) > 1:
            # a rank that passed that launch is inside one that waits for the others' data: end the start here,
            # not at the launch's own wait deadline
            raise RuntimeError(
                "Kimi-K3 post_attn: the ranks' warm-up launches parted: " + "; ".join(reasons[:4])
            )
        return reasons
    if why:
        _LOGGER.warning("aklr Kimi-K3 post_attn route: left to SGLang: %s", "; ".join(why[:4]))
    front = _dsa_front(runner.model, served, dsa, gather)
    mla = mla_front_route.set_up(
        _covered(runner.model), served, front_kernel, gather, TP_SIZE, MAX_BANK_BLOCKS
    )
    kda = kda_front_route.set_up(_covered(runner.model), served, kda_front_kernel, gather, TP_SIZE)
    _wrap(runner.model, served, kernel, front, mla, kda)
    return []


def _dsa_front(model: Any, served: frozenset, kernel: Callable | None, gather: Callable) -> _Front | None:
    """Kimi-K3.1's DSA layers' front for the routed steps' shapes every rank serves it at, else None: asked, compiled,
    connected and launched once as post_attn's launch is. Collective wherever a covered layer is one it takes, which
    every rank sees alike."""
    layers = dsa_front_route.dsa_layers(_covered(model), TP_SIZE)
    if not layers:
        return None
    kernel = kernel or dsa_front_route.default_kernel()
    declined = gather(dsa_front_route.declines(layers, served, kernel, TP_SIZE, MAX_BANK_BLOCKS))
    why = [f"rank {rank}: {text}" for rank, by_shape in enumerate(declined) for text in by_shape.values()]
    taken = served.difference(*declined)
    if taken:
        prepared = gather(
            dsa_front_route.prepare_each_variant(layers, taken, kernel, TP_SIZE, MAX_BANK_BLOCKS)
        )
        failures = [f"rank {rank}: {text}" for rank, (text, _) in enumerate(prepared) if text]
        if not failures:
            connected = gather(_connect(model, [offers for _, offers in prepared]))
            failures = [f"rank {rank}: {text}" for rank, text in enumerate(connected) if text]
        if not failures:
            failed = gather(
                dsa_front_route.launch_each_variant(layers, taken, kernel, TP_SIZE, MAX_BANK_BLOCKS)
            )
            failures = [f"rank {rank}: {f[1]}" for rank, f in enumerate(failed) if f]
            if failures and len({f and f[0] for f in failed}) > 1:
                raise RuntimeError(
                    "Kimi-K3.1 dsa_front: the ranks' warm-up launches parted: " + "; ".join(failures[:4])
                )
        if failures:
            why, taken = why + failures, frozenset()
    if why:
        _LOGGER.warning("aklr Kimi-K3 dsa_front route: left to SGLang: %s", "; ".join(why[:4]))
    if not taken:
        return None
    _LOGGER.warning(
        "aklr Kimi-K3 dsa_front route: %d DSA layers, step shapes (requests, rows) %s",
        len(layers),
        sorted(taken),
    )
    return _Front(kernel, {rows for _, rows in taken}, {i: args for i, (_, args) in layers.items()})


def _variant_calls(model: Any, rows: int):
    """(name, call) of every (bank rows, starting block) the covered layers have, at ``rows``; every rank in the
    same order."""
    from aklr.plugins.sglang.monokernels.kimik3 import spec

    covered = _covered(model)
    first = covered[min(covered)]
    args, device = spec.layer_call_args(first), first.self_attn.o_proj.weight.device
    for n_blocks, new_block in sorted({spec.variant(layer) for layer in covered.values()}):
        name = f"{rows} rows, {n_blocks} bank rows{', starting a block' if new_block else ''}"
        yield name, spec.stand_in_call(rows, n_blocks, new_block, device, TP_SIZE) | args


def _declines(model: Any, served: frozenset, kernel: Callable) -> dict[tuple[int, int], str]:
    """The step shapes this rank's dispatcher does not serve for every variant, with why. Nothing is launched."""
    declined = {}
    for shape in sorted(served):
        try:
            for name, call in _variant_calls(model, shape[1]):
                if (reason := kernel.fallback_reason(**call)) is not None:
                    declined[shape] = f"{name}: {reason.value}"
                    break
        except Exception as e:  # raised here, it would leave the other ranks in the gather
            declined[shape] = f"{shape[1]} rows: {e!r}"
    return declined


def _prepare_each_variant(model: Any, served: frozenset, kernel: Callable) -> tuple[str | None, dict]:
    """Every (rows, bank rows, starting block) compiled and this rank's own buffers built, launching nothing and
    calling on no other rank: (what it raised, else None; {kernel module: this rank's offer to its ``connect``})."""
    offers, name = {}, "setup"
    try:
        for _, rows in sorted(served):
            for name, call in _variant_calls(model, rows):
                module = sys.modules[kernel.serving(**call).misc["module_name"]]
                offers[module.__name__] = module.prepare(**call)
    except Exception as e:  # raised here, it would leave the other ranks in the gather
        return f"{name}: prepare raised {e!r}", {}
    return None, offers


def _connect(model: Any, offers_by_rank: list[dict]) -> str | None:
    """Every kernel module's buffers connected to the other ranks' from their offers; what it raised, else None."""
    try:
        covered = _covered(model)
        device = covered[min(covered)].self_attn.o_proj.weight.device
        for name in offers_by_rank[0]:
            sys.modules[name].connect(device, TP_SIZE, [offers[name] for offers in offers_by_rank])
    except Exception as e:  # raised here, it would leave the other ranks in the gather
        return f"connect raised {e!r}"
    return None


def _launch_each_variant(model: Any, served: frozenset, kernel: Callable) -> tuple[str, str] | None:
    """Every (rows, bank rows, starting block) once, outside any capture, after every rank has compiled and
    connected. Collective; (the launch it stopped at, what it raised or declined there), else None."""
    from aklr.core.runtime.dispatch import FallbackReason

    name = "setup"
    try:
        for _, rows in sorted(served):
            for name, call in _variant_calls(model, rows):
                if isinstance(out := kernel(**call), FallbackReason):
                    return name, f"{name}: {out.value}"
    except Exception as e:
        return name, f"{name}: warm-up raised {e!r}"
    return None


class _Handover:
    """o_proj's apply: while armed it keeps o_proj's input, which the launch takes, and returns a stand-in."""

    def __init__(self, own: Any, stand_in: dict):
        self.own, self.stand_in, self.armed, self.core = own, stand_in, False, None

    def quant_method(self) -> Any:
        """A copy of o_proj's own quant method with this apply, of the same class still: SGLang's DCP decode reads
        the class (_dcp_project_before_merge) to project every head's partial before the exchange."""
        method = copy.copy(self.own)
        method.apply = self.apply
        return method

    def apply(self, layer: Any, x: Any, bias: Any = None) -> Any:
        if not self.armed:
            return self.own.apply(layer, x, bias=bias)
        self.core = x
        return self.stand_in[x.shape[0]]


class _Front(NamedTuple):
    """The DSA layers' front launch: its api, the routed rows it takes and each of those layers' own arguments."""

    kernel: Callable
    rows: set
    args: dict


class _Route:
    """The model's routed steps: ``rows`` while one runs, which the covered layers read."""

    def __init__(self, served: frozenset, kernel: Callable, bank: Any):
        self.served, self.kernel, self.bank, self.rows = served, kernel, bank, None


def _layer_forward(
    route: _Route,
    layer: Any,
    own: Callable,
    hand: _Handover,
    args: dict,
    front: _Front | None,
    front_args: dict | None,
    mla: mla_front_route.Front | None,
    mla_args: dict | None,
    kda: kda_front_route.Front | None,
    kda_args: dict | None,
) -> Callable:
    from aklr.plugins.sglang.monokernels.kimik3 import spec

    n_blocks, new_block = spec.variant(layer)

    def forward(positions, hidden_states, forward_batch, zero_allocator, capture_gathered=None):
        rows = route.rows
        if rows is None:
            return own(positions, hidden_states, forward_batch, zero_allocator, capture_gathered)
        import torch
        from sglang.srt.layers.layer_boundary.residual import batch as residual_batch

        from aklr.core.runtime.dispatch import FallbackReason

        core = None
        if front_args is not None and rows in front.rows:
            core = dsa_front_route.core(
                layer, front_args, front.kernel, hand, route.bank.require(), hidden_states, forward_batch,
                positions, zero_allocator, capture_gathered, rows, TP_SIZE,
            )  # fmt: skip
        elif mla_args is not None:
            core = mla_front_route.core(
                mla, mla_args, layer, hand, route.bank.require(), hidden_states, forward_batch,
                positions, zero_allocator, capture_gathered, rows, TP_SIZE,
            )  # fmt: skip
        elif kda_args is not None:
            core = kda_front_route.core(
                kda,
                kda_args,
                layer,
                route.bank.require(),
                hidden_states,
                forward_batch,
                capture_gathered,
                rows,
            )
        if core is None:
            # the stream entering the layer may still owe a sum (``hidden_states`` is then sglang's OwedOutput, not a
            # tensor): its boundary completes it before the attention reads. Shapes never come from ``hidden_states``
            x = layer.attn_boundary.prepare(hidden_states, forward_batch, capture_gathered=capture_gathered)
            hand.armed = True
            try:
                layer._run_self_attn(x, positions, forward_batch, zero_allocator)
            finally:
                hand.armed = False
            core, hand.core = hand.core, None
        bank, prefix = route.bank.require(), residual_batch.written_residual(forward_batch)
        if core is None or bank.num_valid_blocks != n_blocks or (prefix is None) != new_block:
            raise RuntimeError(
                f"Kimi-K3 post_attn: layer {layer.layer_idx}'s inputs are not as its launch takes them"
            )
        out = route.kernel(
            core=core.contiguous(),
            prefix=hand.stand_in[rows] if prefix is None else prefix,
            bank=bank.block_residual,
            n_blocks=n_blocks,
            new_block=new_block,
            tp_size=TP_SIZE,
            out=torch.empty(rows, hand.stand_in[rows].shape[-1], dtype=core.dtype, device=core.device),
            **args,
        )
        if isinstance(out, FallbackReason):
            raise RuntimeError(
                f"Kimi-K3 post_attn: layer {layer.layer_idx} fell back inside a step: {out.value}"
            )
        return residual_batch.set_written(out, forward_batch)

    return forward


def _wrap(
    model: Any,
    served: frozenset,
    kernel: Callable,
    front: _Front | None,
    mla: mla_front_route.Front | None,
    kda: kda_front_route.Front | None,
) -> None:
    import torch

    from aklr.plugins.sglang.monokernels.kimik3 import spec

    route = _Route(served, kernel, model.language_model.model.attn_bank)
    covered = _covered(model)
    device = covered[min(covered)].self_attn.o_proj.weight.device
    hidden = covered[min(covered)].self_attn.o_proj.weight.shape[0]
    stand_in = {rows: torch.zeros(rows, hidden, dtype=torch.bfloat16, device=device) for _, rows in served}
    for idx, layer in covered.items():
        hand = _Handover(layer.self_attn.o_proj.quant_method, stand_in)
        layer.self_attn.o_proj.quant_method = hand.quant_method()
        front_args = None if front is None else front.args.get(idx)
        mla_args = None if mla is None else mla.args.get(idx)
        kda_args = None if kda is None else kda.args.get(idx)
        layer.forward = _layer_forward(
            route,
            layer,
            layer.forward,
            hand,
            spec.layer_call_args(layer),
            front,
            front_args,
            mla,
            mla_args,
            kda,
            kda_args,
        )
    original = model.forward

    def forward(*args, **kwargs):
        # model forwards take (input_ids, positions, forward_batch, ...)
        route.rows = routed_rows(
            kwargs["forward_batch"] if "forward_batch" in kwargs else args[2], route.served
        )
        try:
            return original(*args, **kwargs)
        finally:
            route.rows = None

    model.forward = forward
    _LOGGER.warning(
        "aklr Kimi-K3 post_attn route: %d layers, step shapes (requests, rows) %s",
        len(covered),
        sorted(served),
    )


@sglang_route(
    "sglang.srt.model_executor.model_runner.ModelRunner.maybe_warmup_bf16_gemms",
    versions=("1.0.0",),
    around=True,
)
def install_after_load(orig, self):
    """Before the first method the runner calls on itself after ``load_model`` (one call, at the start), so after the
    model's load and before anything sizes the KV cache or captures a graph."""
    if WIDTHS.get(type(getattr(self, "model", None)).__name__) and (why := install(self)):
        _LOGGER.warning("aklr Kimi-K3 post_attn route not installed: %s", "; ".join(why[:4]))
    return orig(self)
