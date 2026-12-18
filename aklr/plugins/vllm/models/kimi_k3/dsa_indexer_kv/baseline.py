# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM 0.35 runs for the indexer's key and head weights on ROCm, as served: ``ReplicatedLinear``'s unquantized
GEMM (``rocm_unquantized_gemm``) once for wk_index, once for wv_index. vLLM hands a step's rows to its skinny kernels
(``wvSplitK``, ``wvSplitKrc``), whose calls AKLR's routes give to aiter's 16-bit GEMM (``plugins/vllm/layers/utils``),
and aiter asks its providers at each call. A served process has AKLR among them (the vLLM plugin enables it under
AKLR_AITER_PLUGIN=1, as the recipes set it); ``setup`` enables it for this process the same way, as kimi_k3_mla_front's
baseline does.

On the GPU an image without aiter raises ``NotImplementedError`` (bench: ``baseline_unbound``). Rows on the CPU run
torch's GEMM, for the CPU tests only."""

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = ["KimiK3DsaIndexerKvBaseline"]

_SOURCE = "kimi_k3_dsa_indexer_kv's baseline: AKLR as in a served process"


def _gemm(x, weight):
    """x weight^T as the served step runs it: aiter's GEMM on the GPU."""
    if x.device.type != "cuda":
        return torch.nn.functional.linear(x, weight)
    try:
        from aiter.tuned_gemm import gemm_a16w16
    except ImportError as e:
        raise NotImplementedError("the served GEMM is aiter's 16-bit GEMM") from e
    return gemm_a16w16(x, weight, None)


class KimiK3DsaIndexerKvBaseline(OpBaseline):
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

    def baseline(self, *, x, wk, wv, k=None, v=None):
        return {"k": _gemm(x, wk), "v": _gemm(x, wv)}
