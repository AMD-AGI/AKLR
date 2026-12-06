# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3.1 on gfx950: the monokernel spec (RFC #43949).

A routed step is a speculative verify step (DSpark or DFLASH) of L draft tokens a
request (L = 5, 6 or 8). One request's step runs Kimi-K3's launches: K1 on the KDA
layers, the MLA projection front on the DSA layers and the layer launch (o_proj to
the MoE output) on every MoE layer. A step of R >= 2 requests runs
``wide.Wide.backbone``: one persistent launch a KDA layer, SGLang's routed experts
between launches, and SGLang's own path for layer 0, the DSA layers and each run's
exit.

The DSA layers keep SGLang's attention up to o_proj, so the indexer, the sparse MLA
and the decode context parallel (DCP) combine stay on SGLang's path. Under DCP the
attention hands o_proj the same TP-local 12-head core as without it.
"""

from __future__ import annotations

import functools  # aklr:

import msgspec
import torch

try:
    from sglang.kernels.plugin_kernels.amd.spec import Feature, Numerics
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.monokernels.spec import Feature, Numerics

from aklr.plugins.sglang.monokernels.kimi_k3 import spec as k3
from aklr.plugins.sglang.monokernels.kimi_k31 import (  # aklr: K2_MORE, k2_more, wait_deadline_s
    K2_MORE,
    k2_more,
    wait_deadline_s,
    wide,
)

SGLANG_READS = {
    "kernels/plugin_kernels/amd/spec.py|srt/monokernels/spec.py": (
        "Feature",
        "Numerics",
    ),
    "srt/models/kimi_k3.py": ("KimiK31ForConditionalGeneration", "_qkvgbfa_layer"),
    # aklr: the settings behind what _model_disable_reasons checks on the loaded model (without_flag_reasons)
    "srt/environ.py": ("SGLANG_K3_AR_FUSION", "SGLANG_ROCM_K3_FUSE_KDA_INPROJ"),
    "srt/server_args.py": ("moe_dense_tp_size",),
    "srt/runtime_context.py": ("get_parallel", "get_device"),  # aklr: (get_device)
}

# The decode context parallel sizes the launches were checked at.
DCP_SIZES = (1, 8)

NUMERICS = Numerics(
    k3.NUMERICS.kind,
    {
        **k3.NUMERICS.bounds,
        # Measured with the (since removed) entry check on the real model (DFLASH,
        # DCP8, rows 12 .. 288): a run's first launch's prefix after the MoE tail vs
        # SGLang's whole MoE on the same input, median 3.6e-3; and a run's exit stream
        # vs the gathered-prefix tail, median 3.2e-3. bf16 rounding in another order.
        "layer.mid.rel": 0.006,
        "run.stream.rel": 0.006,
    },
)


def _config_disable_reasons(cfg, hf_config) -> list[str]:
    reasons = k3._config_disable_reasons(cfg, hf_config)
    if not getattr(k3._text_config(hf_config), "dsa_config", None):
        reasons.append("no dsa_config: a Kimi-K3 checkpoint, served by kimi_k3")
    dcp = getattr(cfg, "dcp_size", 1) or 1
    if dcp not in DCP_SIZES:
        reasons.append(f"--dcp-size {dcp} is not one of {list(DCP_SIZES)}")
    if (getattr(cfg, "attn_cp_size", 1) or 1) > 1 or getattr(
        cfg, "enable_prefill_cp", False
    ):
        # CONTEXT_PARALLEL is accepted for DCP; attention CP reshapes the decode rows
        reasons.append("attention context parallel is on; only --dcp-size is accepted")
    tokens = getattr(cfg, "speculative_num_draft_tokens", None)
    if tokens not in wide.SUPPORTED_L:
        reasons.append(
            f"--speculative-num-draft-tokens {tokens} is not one of {list(wide.SUPPORTED_L)}"
        )
    return reasons


def _model_disable_reasons(model, hf_config, copies: dict) -> list[str]:
    """Kimi-K3's per-layer checks, and what the wide launch reads on top: every
    KDA layer's merged in_proj."""
    reasons = k3._model_disable_reasons(model, hf_config, copies)
    layers = k3._backbone(model).layers
    covered = [i for i, layer in enumerate(layers) if wide._is_covered(layer)]
    if not covered:
        reasons.append("no KDA layer with a latent MoE")
    unmerged = [
        i
        for i in covered
        if getattr(layers[i].self_attn, "_qkvgbfa_layer", None) is None
    ]
    if unmerged:
        reasons.append(f"layers {unmerged}: the KDA in_proj is not merged")
    return reasons


def without_flag_reasons(cfg, hf_config) -> list[str]:
    """aklr: for a server started without --enable-amd-monokernel (``monokernels/flag.py``), which must start
    whether it gets the monokernel or not: what ``_model_disable_reasons`` refuses for on the loaded model, told
    before the load from the setting that decides it, where ``SPEC.requires`` and ``_config_disable_reasons`` do
    not already (an a2a backend, the experts' layout and the shapes are theirs). The launches are vendored and
    built at start-up for any server these checks pass: no AKLR op serves them and no measurement decides them.
    What only the loaded model shows (a layer's weights in another dtype or shape than the config gives) is not
    here."""
    from sglang.srt.environ import envs

    reasons = []
    if getattr(cfg, "moe_dense_tp_size", None) is not None:
        reasons.append("--moe-dense-tp-size is set: mlp-sync padding is on")
    if envs.SGLANG_K3_AR_FUSION.get():
        reasons.append("SGLANG_K3_AR_FUSION is on: the fused attention all-reduce")
    if not envs.SGLANG_ROCM_K3_FUSE_KDA_INPROJ.get():
        reasons.append("SGLANG_ROCM_K3_FUSE_KDA_INPROJ is off: the KDA in_proj is not merged")
    text = getattr(hf_config, "text_config", None) or hf_config  # Kimi-K3's shapes are on the text config
    if not getattr(text, "mla_use_output_gate", False):
        reasons.append("the MLA output gate is off (mla_use_output_gate)")
    return reasons


def _narrow(rows: int) -> bool:
    """aklr: whether Kimi-K3's launches take a step of ``rows``: one request's (up to ``wide.NARROW``), and with
    no wide width the layer launch's two requests of five tokens (``k3.K2_ROWS``) as well."""
    return rows <= wide.NARROW or (k3.TWO_REQUESTS and rows <= k3.K2_ROWS and not _wide_on())


@functools.lru_cache(maxsize=None)
def _wide_on() -> bool:
    return bool(wide.wide_widths())


class _Built(k3._Built):
    """Kimi-K3's launches for the narrow widths, and the wide layer launch for the
    verify steps above them."""

    def __init__(self, narrow, wide_runner) -> None:
        self.__dict__.update(narrow.__dict__)
        self._wide = wide_runner
        self._shim = k3._LanguageModelShim(self)

    def _backbone(self, input_ids, forward_batch, input_embeds):
        if _narrow(self._plan.key.rows):  # aklr: (rows <= wide.NARROW)
            return super()._backbone(input_ids, forward_batch, input_embeds)
        try:
            return self._wide.backbone(self, input_ids, forward_batch, input_embeds)
        except BaseException as e:
            # surface it: the caller's handling must not hide a wide-path failure
            import traceback

            wide._say(
                f"wide backbone raised {type(e).__name__}: {e}\n{traceback.format_exc()[-2000:]}"
            )
            raise


def _dcp_reduce(model, ctx) -> None:
    """aklr: the DSA layers' DCP reduce as one launch in every step of the server, routed or not
    (``dcp_glue``): SGLang's is a pack, an NCCL all-to-all and a combine a layer."""
    from aklr.plugins.sglang.monokernels.kimi_k31 import dcp_glue

    # the MLA layers by the replica attribute they carry: SGLang gathers the replicas themselves after this build
    layers = [
        layer.self_attn
        for layer in k3._backbone(model).layers
        if hasattr(layer.self_attn, "w_vc_qrep") and getattr(layer.self_attn, "dcp_size", 1) > 1
    ]
    heads = {attn.num_local_heads * attn.dcp_size for attn in layers}
    if len(heads) == 1:
        dcp_glue.install(heads.pop(), ctx.deadline_s, layers)
    else:
        dcp_glue.say(f"SGLang's reduce kept: the MLA layers' head counts under DCP are {sorted(heads)}")


def _say(msg) -> None:
    """aklr: one line from rank 0 under the wide path's prefix, where this spec's other lines are."""
    import torch.distributed as dist

    if not dist.is_initialized() or dist.get_rank() == 0:
        print(f"[k31 wide] {msg}", flush=True)


def _waits(ctx):
    """aklr: ``ctx`` with the limit this line's waits take (``kimi_k31.wait_deadline_s``) in place of SGLang's:
    Kimi-K3's build hands it to its runner, ``_dcp_reduce`` to the DCP reduce's launch. The wide launch keeps
    its own (``wide.Wide``)."""
    from sglang.srt.runtime_context import get_device

    from aklr.plugins.sglang.monokernels.common import guard

    watchdog = get_device().watchdog_timeout
    seconds = wait_deadline_s(watchdog, guard.MAX_DEADLINE_TICKS // guard.CLOCK_HZ)
    _say(
        f"a wait of Kimi-K3's launches and of the DCP reduce lasts {seconds:g} s (--watchdog-timeout {watchdog}); "
        f"SGLang's own limit, {ctx.deadline_s:g} s, is the one its log line names"
    )
    return msgspec.structs.replace(ctx, deadline_s=seconds)


def _say_k2_opt(narrow) -> None:
    """aklr: one line on the option word the narrow steps' layer launches were built with, as Kimi-K3's build
    reads it back from their build keys (``k2_options``): Kimi-K3's with ``K2_MORE`` on, or the variable's."""
    from aklr.plugins.sglang.monokernels.kimi_k3.gfx950 import layer as k2

    words = narrow.k2_options()
    if not words:
        return
    if k3.K2_OPT is not None:
        said = "SGLANG_AMD_MONO_K3_K2_OPT"
    else:
        said = f"Kimi-K3's {k2.K2_OPT} and {', '.join(K2_MORE)}"
    _say(f"the narrow steps' layer launch: options {', '.join(map(str, words))} ({said})")


def _build(model, hf_config, ctx):
    """Kimi-K3's launches at the narrow widths, then the wide launches of every
    bucket, compiled by running each once (``warmup``) before graph capture."""
    from sglang.srt.runtime_context import get_parallel

    ctx = _waits(ctx)  # aklr:
    narrow_widths = tuple(w for w in ctx.widths if _narrow(w))  # aklr: (w <= wide.NARROW)
    # aklr: Kimi-K3's build with this spec's option bits for the layer launch on top of Kimi-K3's (k2_more)
    narrow = k3.SPEC.build(
        model, hf_config, msgspec.structs.replace(ctx, widths=narrow_widths), k2_more=k2_more
    )
    _say_k2_opt(narrow)  # aklr:
    _dcp_reduce(model, ctx)  # aklr:
    if not any(not _narrow(w) for w in ctx.widths):  # aklr: (w > wide.NARROW)
        return narrow

    def mem():
        return (
            torch.cuda.mem_get_info()[0],
            torch.cuda.memory_allocated(),
            torch.cuda.memory_reserved(),
        )

    def used(a, b):
        return "device {:.2f} / torch allocated {:.2f} / reserved {:.2f} GiB".format(
            *((x - y) / 2**30 for x, y in ((a[0], b[0]), (b[1], a[1]), (b[2], a[2])))
        )

    p = get_parallel()
    device = k3._backbone(model).layers[0].input_layernorm.weight.device
    m0 = mem()
    w = wide.Wide(model, p.tp_rank, p.tp_group.cpu_group, device, L=wide.tokens())
    m1 = mem()
    w.warmup()
    m2 = mem()
    torch.cuda.empty_cache()
    wide._say(
        f"memory: wide layers {used(m0, m1)}; warmup {used(m1, m2)}; after empty_cache {used(m0, mem())}"
    )
    return _Built(narrow, w)


SPEC = msgspec.structs.replace(
    k3.SPEC,
    name="kimi_k31_aklr",  # aklr: sgl-amd-mono's is kimi_k31_hip
    devices={
        "gfx950": msgspec.structs.replace(
            k3.SPEC.devices["gfx950"],
            # aklr: sorted, once each: Kimi-K3's widths now hold K2_ROWS, which is a wide width too
            widths=tuple(sorted({*k3.SPEC.devices["gfx950"].widths, *wide.wide_widths()})),
        )
    },
    # DCP (CONTEXT_PARALLEL) shards the DSA layers' KV, which run on SGLang's path
    # aklr: KV_OFFLOAD (--enable-hierarchical-cache, as InferenceX's recipe serves): the launches run verify steps,
    # whose KV and KDA state SGLang has on the device before the step
    features=k3.SPEC.features | {Feature.CONTEXT_PARALLEL, Feature.KV_OFFLOAD},
    requires=msgspec.structs.replace(
        k3.SPEC.requires,
        attention_backends=frozenset({"dsa"}),
        server_args={
            **k3.SPEC.requires.server_args,
            # DSpark's and DFLASH's target steps are uniform verify steps of L rows a request
            "speculative_algorithm": frozenset({"DSPARK", "DFLASH"}),
            # K1 and the wide KDA stage read and write the ReplaySSM ring
            "enable_linear_replayssm_spec": frozenset({True}),
        },
        hf_config={"model_type": "kimi_k31"},
    ),
    numerics=NUMERICS,
    model_disable_reasons=_model_disable_reasons,
    build=_build,
    config_disable_reasons=_config_disable_reasons,
)
