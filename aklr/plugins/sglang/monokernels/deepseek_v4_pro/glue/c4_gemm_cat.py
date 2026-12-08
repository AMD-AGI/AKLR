# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A C4 layer's three bf16 GEMMs on the attention input x (K 7168): the compressor's wkv_gate (N 2048), the
indexer compressor's (N 512) and the indexer's weights_proj (N 64), as one split-K FlyDSL launch over their
concatenated weight (``gfx950/c4_gemm_cat.py``). The first of the three to run makes the launch, the other two take
its outputs. FP32 accumulation in a fixed split order, one bf16 rounding: within 1 bf16 ulp of an fp32 reference
(SGLang's GEMMs sum in another order), checked at the first eager call. At build the three parameters become views
of the concatenation (held once), before any graph is captured."""

from __future__ import annotations

import torch

from aklr.plugins.sglang.monokernels.deepseek_v4_pro.glue import agreed, bf16_ulps, refused, route, routed

NAME = "c4_gemm_cat"

SGLANG_READS = {
    "srt/layers/attention/dsv4/indexer.py": (
        # what SGLang does with the weights GEMM's output
        "out, _ = self.weights_proj(x)\n        if not skip_scale:\n            out = out * self.weight_scale",
        # the three GEMMs read one x object (the launch is shared by identity)
        "weights = c4_indexer.compute_weights(x, skip_scale=True)",
    ),
}


def _k():
    from aklr.plugins.sglang.monokernels.deepseek_v4_pro.gfx950 import c4_gemm_cat

    return c4_gemm_cat


class Cat:
    """One C4 layer's concatenated weight and its last launch's outputs (role 0 the compressor, 1 the indexer
    compressor, 2 weights_proj)."""

    def __init__(self, compressor, indexer):
        k = _k()
        self.roles = {id(compressor): 0, id(indexer.compressor): 1, id(indexer): 2}
        params = (compressor.wkv_gate.weight, indexer.compressor.wkv_gate.weight, indexer.weights_proj.weight)
        self.wcat = torch.cat([p.data for p in params]).contiguous()
        start = 0
        for p, n in zip(params, (k.N_MAIN, k.N_IDX, k.N_W)):
            p.data = self.wcat[start : start + n]
            start += n
        self.last = None  # (x, outputs, roles not yet taken)

    def get(self, module, x: torch.Tensor):
        """``module``'s GEMM of x: from the launch another role made for the same x, or a new launch; None where
        the launch does not take x."""
        k = _k()
        role, last = self.roles[id(module)], self.last
        if last is not None and last[0] is x and role in last[2]:
            last[2].discard(role)
            if not last[2]:
                self.last = None
            return last[1][role]
        if not (x.is_contiguous() and x.dtype == torch.bfloat16 and 0 < x.shape[0] <= k.MAX_ROWS):
            return None
        if not agreed(NAME, lambda: self._why(x)):
            return None
        outs = k.c4_gemm_cat(x, self.wcat)
        self.last = (x, outs, {0, 1, 2} - {role})
        return outs[role]

    def _why(self, x: torch.Tensor) -> str | None:
        k = _k()
        excess = bf16_ulps(torch.cat(k.c4_gemm_cat(x, self.wcat), dim=1), x.float() @ self.wcat.float().T)
        return None if excess <= 1.0 else f"{excess:.2f} bf16 ulps from the fp32 reference"


def prepare(model) -> None:
    """The C4 layers' concatenations, at build."""
    k = _k()
    shapes = ((k.N_MAIN, k.K_CAT), (k.N_IDX, k.K_CAT), (k.N_W, k.K_CAT))
    for layer in model.model.layers:
        attn = layer.self_attn
        if attn.compress_ratio != 4 or "_aklr_c4cat" in attn.compressor.__dict__:
            continue
        indexer = attn.indexer
        weights = (
            attn.compressor.wkv_gate.weight,
            indexer.compressor.wkv_gate.weight,
            indexer.weights_proj.weight,
        )
        if any(tuple(w.shape) != s or w.dtype != torch.bfloat16 for w, s in zip(weights, shapes)):
            continue
        attn.compressor._aklr_c4cat = indexer.compressor._aklr_c4cat = indexer._aklr_c4cat = Cat(
            attn.compressor, indexer
        )


def _weights(orig, indexer, x, skip_scale=False):
    cat = indexer.__dict__.get("_aklr_c4cat")
    out = cat.get(indexer, x) if cat is not None and routed() and not refused(NAME) else None
    if out is None:
        return orig(indexer, x, skip_scale)
    return out if skip_scale else out * indexer.weight_scale


def install() -> None:
    from sglang.srt.layers.attention.dsv4.indexer import C4Indexer

    route(C4Indexer, "compute_weights", _weights)
