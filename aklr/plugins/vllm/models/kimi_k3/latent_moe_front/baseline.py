# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What is served for these outputs without the op: the three launches of ``KimiMoE.forward``'s stock path before
the experts (``models/kimi_k3/amd/linear.py``, ``ROCmLatentMoERunner._fused_forward``), each as that path makes the
call, in its order, with AKLR answering aiter's calls where it serves them today:

- the gate as a bf16 x bf16 -> float32 GEMM, as ``GateLinear.forward`` runs it on gfx950
  (``fp32_router_gemm_dispatch``): vLLM's own fp32 router kernel where it takes the rows (up to 32, and rows times
  experts up to 8192 for a bf16 gate: 9 rows of Kimi-K3's 896 experts); past them up to 32 rows aiter's GEMM with a
  float32 output, where AKLR's route sends vLLM's call (``plugins/vllm/layers/fused_moe_router.py``); torch.mm with
  a float32 output from 33 rows on;
- the latent down projection as aiter's 16-bit GEMM: vLLM's ``rocm_unquantized_gemm`` reaches it at every row
  count, through its skinny kernels' calls, which AKLR's routes hand to aiter's GEMM (``plugins/vllm/layers/utils``),
  or through ``tgemm.mm``;
- aiter's biased grouped top-k with one group (vLLM's router through ``rocm_aiter_ops.biased_grouped_topk``).

aiter asks its providers at each call. A served process has AKLR among them (the vLLM plugin enables it under
AKLR_AITER_PLUGIN=1, as the recipes set it); ``setup`` enables it for this process the same way, so that AKLR's
dispatcher answers each call from its committed schemas and their measurements as it does in a served step: AKLR's
kernel where one qualifies for the call, aiter's own where AKLR declines. The first call of a row count says in the
log which ran at each step: ``aklr latent-MoE front baseline, <rows> rows: gate <...>; down projection <...>; top-k
<...>``, a step either ``<provider> <kernel>`` or ``aiter's own (<aiter's reason>)``, the gate also ``vLLM's router
kernel`` or ``torch.mm``.

On the GPU a step this image cannot run as served (no aiter) raises ``NotImplementedError`` (bench:
``baseline_unbound``), and any other error of a step propagates: the timing never runs another path than the served
one. Rows on the CPU run torch's float32 steps, for the CPU tests only."""

import functools
import json
import logging

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = ["KimiK3LatentMoeFrontBaseline", "KimiK3LatentMoeFrontFp8Baseline"]

_LOGGER = logging.getLogger(__name__)
_SOURCE = "kimi_k3_latent_moe_front's baseline: AKLR as in a served process"
# the row counts whose line is in the log
_SAID: set[int] = set()


class KimiK3LatentMoeFrontBaseline(OpBaseline):
    enabled_here = False

    def setup(self) -> None:
        """AKLR among the providers aiter asks, as a served process has it; left as it is where it already is."""
        try:
            from aiter import plugin
        except ImportError:
            return  # an aiter without the plugin interface runs its own kernels, served or not
        from aklr.plugins.aiter.provider import NAME, enable

        if NAME not in plugin.status()["enabled"]:
            self.enabled_here = enable(_SOURCE)

    def teardown(self) -> None:
        if self.enabled_here:
            from aiter import plugin

            from aklr.plugins.aiter.provider import NAME

            others = [name for name in plugin.status()["enabled"] if name != NAME]
            plugin.configure(source=_SOURCE, enable=others)
            self.enabled_here = False

    def baseline(
        self,
        *,
        x,
        gate_weight,
        correction_bias,
        down_weight,
        topk_weights,
        topk_ids,
        routed_scaling_factor=1.0,
        logits=None,
        latent=None,
    ):
        """The gate's logits and the bf16 latent rows as new tensors, the top-k into the caller's tensors, by the
        served chain's steps (on the CPU, torch's)."""
        if not x.is_cuda:
            return _on_cpu(
                x, gate_weight, correction_bias, down_weight, topk_weights, topk_ids, routed_scaling_factor
            )
        try:
            from aiter.ops.topk import biased_grouped_topk
            from aiter.tuned_gemm import tgemm
        except ImportError as e:
            raise NotImplementedError("the latent-MoE front's served chain needs aiter") from e
        ran = {}
        logits, ran["gate"] = _gate_logits(x, gate_weight)
        latent, ran["down projection"] = tgemm.mm(x, down_weight, None), _aiters_choice()
        biased_grouped_topk(
            logits, correction_bias, topk_weights, topk_ids, 1, 1, True, float(routed_scaling_factor)
        )
        ran["top-k"] = _aiters_choice()
        if x.shape[0] not in _SAID:
            _SAID.add(x.shape[0])
            _LOGGER.warning(
                "aklr latent-MoE front baseline, %d rows: %s",
                x.shape[0],
                "; ".join(f"{step} {what}" for step, what in ran.items()),
            )
        return {"logits": logits, "topk_weights": topk_weights, "topk_ids": topk_ids, "latent": latent}


def _on_cpu(x, gate_weight, correction_bias, down_weight, topk_weights, topk_ids, routed_scaling_factor):
    """The three steps by torch in float32 on the CPU (a CPU's bf16 product may round as it adds), rounded once."""
    logits = torch.mm(x.float(), gate_weight.float().T)
    latent = torch.mm(x.float(), down_weight.float().T).to(x.dtype)
    scores = torch.sigmoid(logits)
    chosen = torch.topk(scores + correction_bias.float(), topk_ids.shape[1], dim=-1).indices
    picked = scores.gather(-1, chosen)
    total = picked.sum(-1, keepdim=True)
    scale = float(routed_scaling_factor)
    topk_weights.copy_(torch.where(total > 0, picked * (scale / total), torch.zeros_like(picked)))
    topk_ids.copy_(chosen)
    return {"logits": logits, "topk_weights": topk_weights, "topk_ids": topk_ids, "latent": latent}


def _gate_logits(x, gate_weight):
    """The gate's float32 logits by what a served step runs for these rows, and its name for the log: vLLM's
    ``rocm_fp32_router_gemm`` where vLLM's own check takes them; up to 32 rows aiter's GEMM, where AKLR's route
    sends the call vLLM's check declines; torch.mm past 32 rows, where vLLM does not ask the check."""
    if x.shape[0] > 32:
        return torch.mm(x, gate_weight.T, out_dtype=torch.float32), "torch.mm"
    try:
        from vllm.model_executor.layers.fused_moe.router.rocm_fp32_router_gemm import (
            can_use_rocm_fp32_router_gemm,
            rocm_fp32_router_gemm,
        )
    except ImportError:
        pass
    else:
        if can_use_rocm_fp32_router_gemm(x, gate_weight):
            return rocm_fp32_router_gemm(x, gate_weight), "vLLM's router kernel"
    from aiter.tuned_gemm import gemm_a16w16

    return gemm_a16w16(x, gate_weight, None, torch.float32), _aiters_choice()


def _aiters_choice() -> str:
    """What aiter ran for its last routed call in this thread, for the log: the provider and its kernel, or
    aiter's own with aiter's reason."""
    try:
        from aiter import plugin
    except ImportError:
        return "aiter's own (no plugin interface)"
    decision = plugin.last_decision()
    if decision is None:
        return "aiter's own (no provider asked)"
    if decision.provider is None:
        return f"aiter's own ({decision.reason})"
    return f"{decision.provider} {decision.kernel_id}"


# the down weight's codes times their row scales, rounded to bf16: made once, not timed
_DEQUANTIZED: dict = {}


class KimiK3LatentMoeFrontFp8Baseline(KimiK3LatentMoeFrontBaseline):
    """What serves these rows without the fp8 op: kimi_k3_latent_moe_front's committed bf16 kernel of these rows (the
    one vLLM's steps run today), built from its schema as the dispatcher builds it, on the down weight's codes times
    their row scales rounded to bf16 (vLLM's own weight holds no fp8). Rows no committed bf16 kernel takes have no
    served op to beat: ``NotImplementedError`` (bench: ``baseline_unbound``). On the CPU, the bf16 contract's CPU
    steps."""

    def baseline(self, *, x, down_weight, down_scale, **kwargs):
        key = (down_weight.data_ptr(), down_scale.data_ptr(), tuple(down_weight.shape), down_weight.device)
        if key not in _DEQUANTIZED:
            _DEQUANTIZED[key] = (down_weight.float() * down_scale.float()).to(torch.bfloat16)
        weight = _DEQUANTIZED[key]
        if not x.is_cuda:
            return super().baseline(x=x, down_weight=weight, **kwargs)
        runnable = _bf16_kernel(x.shape[0])
        if runnable is None:
            raise NotImplementedError(f"no committed bf16 latent-MoE front kernel takes {x.shape[0]} rows")
        call = dict(kwargs, x=x, down_weight=weight)
        n = x.shape[0]
        call.setdefault("routed_scaling_factor", 1.0)
        if call.get("logits") is None:
            call["logits"] = torch.empty(
                (n, call["gate_weight"].shape[0]), dtype=torch.float32, device=x.device
            )
        if call.get("latent") is None:
            call["latent"] = torch.empty((n, weight.shape[0]), dtype=x.dtype, device=x.device)
        runnable(**call)
        return {key_: call[key_] for key_ in ("logits", "topk_weights", "topk_ids", "latent")}


@functools.cache
def _bf16_kernel(rows: int):
    """The runnable of kimi_k3_latent_moe_front's committed bf16 schema with a workload of ``rows`` rows, or None."""
    from aklr.core.contract.locate import committed_schema_paths, op_dir
    from aklr.core.contract.registry import ContractRegistry
    from aklr.core.runtime.builder.registry import BuilderRegistry
    from aklr.plugins.vllm.models.kimi_k3.latent_moe_front.contract import KIMI_K3_LATENT_MOE_FRONT

    for path in committed_schema_paths(op_dir(KIMI_K3_LATENT_MOE_FRONT.op_package)):
        data = path.read_bytes()
        parsed = json.loads(data)
        if parsed["contract_id"] != KIMI_K3_LATENT_MOE_FRONT.contract_id:
            continue
        if any(w["axes"]["n_tokens"] == rows for w in parsed["workloads"]):
            schema = ContractRegistry.default().parse_schema(data, str(path))
            return BuilderRegistry.get_instance().build(schema)
    return None
