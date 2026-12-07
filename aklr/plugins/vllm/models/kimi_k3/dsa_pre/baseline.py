# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What a server of this checkout runs for a DSA layer's head without this op, launch for launch
(``KimiDecoderLayer.forward_attn_residual`` and ``KimiK3DSAMultiStreamMLAWrapper.forward`` of vLLM's
Kimi-K3.1-Pro image, 0.0.0+kk31.020490a, with AKLR's routes on): the attention side's attention residual, the
extended qkv_a projection, the prologue, and the output gate's projection.

The two projections are aiter's GEMM as the routes on vLLM's skinny GEMMs call it for a decode step's rows
(``gemm_a16w16``, ``aklr.plugins.vllm.layers.utils``). The other two are ops AKLR's routes already take there:
``kimi_k3_attn_res`` (``linear._apply_attn_res``) and ``kimi_k3_dsa_prologue`` (``akr_dsa.prologue_a``). Each is
asked as a server asks it, through a dispatcher set from its committed kernels under this process's AKLR
environment (``AKLR_MEASURED_DIR``'s measurements, the bar ``AKLR_MIN_SPEEDUP``, ``AKLR_DISABLE``), and runs the
kernel that serves the call: the stretch is four launches. A workload not measured yet counts as one that reaches
the bar (as a kernel committed beside this one is, before validation first measures it), so that the baseline does
not depend on which of the stretch's files were measured first; a measured one serves where it reached the bar.
Where the dispatcher declines, the server runs vLLM's own for that op and so does the baseline: vLLM's ``attn_res``
kernel (one launch), and for the prologue aiter's two RMS norms, ``concat_and_cache_mla`` and ``F.layer_norm``
(``kimi_k3_dsa_prologue``'s baseline, four launches). A line says once which of the two each op ran on."""

from __future__ import annotations

import logging

from aklr.core.contract.baseline import OpBaseline

__all__ = ["KimiK3DsaPreBaseline"]

_LOGGER = logging.getLogger(__name__)
# each of the stretch's two AKLR ops' dispatcher by (contract, device): made once, not in a timed call
_DISPATCHERS: dict = {}
_SAID: set = set()


def _as_measured(workload, min_speedup: float):
    """``workload`` as the baseline's dispatchers read it: a workload not measured yet as one that just reaches
    ``min_speedup``, a measured one as it is."""
    if workload.accuracy is not None or min_speedup <= 0:
        return workload
    return workload.model_copy(update={"accuracy": "passed", "speedup": min_speedup})


def _dispatcher(contract, device):
    """``contract``'s dispatcher on ``device`` as a server sets it at start (``DispatcherRegistry.init``): its
    committed kernels for this GPU and these toolchains, each workload as ``AKLR_MEASURED_DIR`` or its file
    measured it, served from ``AKLR_MIN_SPEEDUP`` on, a workload not measured yet as one that reaches it; closed
    where ``AKLR_DISABLE`` names the contract or AKLR. The baselines of kimi_k3_dsa_pre, kimi_k3_dsa_mid,
    kimi_k3_dsa_back and kimi_k3_fp4_indexer_decode ask their AKLR stretches of these."""
    key = (contract.contract_id, device)
    if key in _DISPATCHERS:
        return _DISPATCHERS[key]
    from aklr.core.contract.registry import ContractRegistry
    from aklr.core.platform import env
    from aklr.core.platform.device import DeviceTarget
    from aklr.core.platform.toolchain import unmet_requirement
    from aklr.core.runtime.builder import BuilderRegistry
    from aklr.core.runtime.dispatch import DispatchTable, FallbackReason, KernelDispatcher

    dispatcher = _DISPATCHERS[key] = KernelDispatcher(contract)
    if env.all_disabled() or contract.contract_id in env.disabled_contracts():
        dispatcher.close(FallbackReason.DISABLED)
        return dispatcher
    if device.type != "cuda":
        return dispatcher
    target = DeviceTarget.current(device)
    schemas, _ = ContractRegistry.default().read_schemas(
        contract.op_package, measured_dir=env.AKLR_MEASURED_DIR
    )
    served = [
        (
            schema,
            BuilderRegistry.get_instance().build(schema),
            [_as_measured(w, env.AKLR_MIN_SPEEDUP) for w in schema.workloads],
        )
        for _, schema in schemas
        if schema.contract_id == contract.contract_id
        and schema.kernel.sources
        and DeviceTarget.matches_target(target, schema.kernel.targets)
        and unmet_requirement(schema.kernel.requires) is None
    ]
    table = DispatchTable.from_schemas(contract, device, served, min_speedup=env.AKLR_MIN_SPEEDUP)
    if table.runnables:
        dispatcher.set_table(table)
    else:
        dispatcher.close(table.closed_reason)
    return dispatcher


def _served(contract, device, **given):
    """The outputs of ``contract``'s op on the call ``given`` as a server's dispatcher answers it, or its
    ``FallbackReason``; which of the two is said once a contract and answer."""
    from aklr.core.runtime.dispatch import FallbackReason

    dispatcher = _dispatcher(contract, device)
    call = {p.name: p.default for p in contract.api_params} | given
    result = dispatcher.dispatch(call)
    declined = isinstance(result, FallbackReason)
    said = (contract.contract_id, result if declined else None)
    if said not in _SAID:
        _SAID.add(said)
        _LOGGER.warning(
            "a Kimi-K3.1 DSA baseline runs %s %s",
            contract.contract_id,
            f"as vLLM's own launches (AKLR's dispatcher: {result.value})"
            if declined
            else f"on AKLR's kernel {dispatcher.serving(call).kernel_ref}",
        )
    return result


class KimiK3DsaPreBaseline(OpBaseline):
    def baseline(
        self,
        *,
        prefix,
        delta,
        bank,
        res_proj_weight,
        res_norm_weight,
        in_norm_weight,
        qkv_weight,
        gate_weight,
        q_norm_weight,
        kv_norm_weight,
        key_norm_weight,
        key_norm_bias,
        kv_cache,
        kv_slots,
        n_blocks=8,
        write_bank=False,
        storage="row_major",
        eps=1e-5,
        q_c=None,
        kv_c=None,
        index_key=None,
        index_weights=None,
        gate=None,
    ):
        """The server's q_c, kv_c, index key, head weights and gate; the prefix, a starting block's bank row and
        the cache's records are written in place."""
        try:
            from aiter.tuned_gemm import gemm_a16w16
        except ImportError as e:
            raise NotImplementedError("the DSA head's projections are aiter's GEMM") from e
        from aklr.core.runtime.dispatch import FallbackReason
        from aklr.plugins.vllm.models.kimi_k3.attn_res.contract import KIMI_K3_ATTN_RES
        from aklr.plugins.vllm.models.kimi_k3.dsa_prologue.contract import KIMI_K3_DSA_PROLOGUE

        x = _served(
            KIMI_K3_ATTN_RES,
            prefix.device,
            prefix=prefix,
            bank=bank,
            score_norm_weight=res_norm_weight,
            score_proj_weight=res_proj_weight,
            n_valid_rows=n_blocks,
            write_bank=write_bank,
            addend=delta,
            norm_weight=in_norm_weight,
            score_eps=eps,
            norm_eps=eps,
        )
        if isinstance(x, FallbackReason):
            from aklr.plugins.vllm.models.kimi_k3.attn_res._triton import attn_res

            x = attn_res(
                prefix,
                delta,
                bank,
                res_norm_weight,
                res_proj_weight,
                in_norm_weight,
                n_blocks,
                n_blocks if write_bank else -1,
                eps,
                eps,
            )
        qkv = gemm_a16w16(x, qkv_weight, None)
        prologue = dict(
            qkv=qkv,
            q_norm_weight=q_norm_weight,
            kv_norm_weight=kv_norm_weight,
            key_norm_weight=key_norm_weight,
            key_norm_bias=key_norm_bias,
            kv_cache=kv_cache,
            kv_slots=kv_slots,
            storage=storage,
            eps=eps,
        )
        head = _served(KIMI_K3_DSA_PROLOGUE, prefix.device, **prologue)
        if isinstance(head, FallbackReason):
            head = KIMI_K3_DSA_PROLOGUE.baseline.baseline(**prologue)
            head = tuple(head[name] for name in KIMI_K3_DSA_PROLOGUE.outputs)
        outputs = dict(zip(KIMI_K3_DSA_PROLOGUE.outputs, head))
        outputs["gate"] = gemm_a16w16(x, gate_weight, None)
        # a caller's buffers hold the result too (the bench passes none)
        for name, given in (
            ("q_c", q_c),
            ("kv_c", kv_c),
            ("index_key", index_key),
            ("index_weights", index_weights),
            ("gate", gate),
        ):
            if given is not None:
                given.copy_(outputs[name])
                outputs[name] = given
        return outputs
