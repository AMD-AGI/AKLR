# SPDX-License-Identifier: Apache-2.0
#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# Adapted from sgl-amd-mono (https://github.com/sgl-project/sgl-amd-mono)
# Source: sgl_amd_mono/deepseek_v41/glue/inject.py at 48b650ef3
# Modified by Advanced Micro Devices, Inc. for the AKLR project.
# Modified for aklr/plugins/sglang/speculative/dsv41_glue: the store is AKLR's deepseek_v41_draft_inject (its
# contract and validation in place of the first call's check against SGLang's per-stage store), on a verify's
# committed rows only
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of AKLR (see LICENSE).
"""A verify's committed KV into every DSpark draft stage's SWA cache in one launch, its slots computed in the launch:
``deepseek_v41_draft_inject`` where AKLR serves the call, else SGLang's ``committed_swa_locations`` and per-stage
store. ``SGLANG_AMD_MONO_DSV41_INJECT=0`` keeps SGLang's."""

from __future__ import annotations

import logging
import sys
from typing import NamedTuple

import torch

from aklr.plugins.sglang.speculative.dsv41_glue import flag, route

_LOGGER = logging.getLogger(__name__)

ENV = "SGLANG_AMD_MONO_DSV41_INJECT"
DSPARK = "sglang.srt.models.deepseek_v4_dspark"
INJECTOR = "sglang.srt.speculative.dspark_components.dspark_kv_inject"

# by file under sglang/
SGLANG_READS = {
    "srt/models/deepseek_v4_dspark.py": (
        "DeepseekV4ForCausalLMDSpark",
        "write_target_hidden_kv(main_hidden)",
        "write_target_hidden_kv(swa_loc)",
        "write_target_hidden_kv(positions)",
        "write_target_hidden_kv(pool)",
        "project_target_hidden",
        "store_commit_kv(kvs)",
        "store_commit_kv(swa_loc)",
        "store_commit_kv(positions)",
        "store_commit_kv(pool)",
        "CommitKvProj",
        "is_unified_kv_triton",
        "stages",
    ),
    "srt/models/deepseek_v4.py": (
        "self_attn",
        "wkv",
        "kv_norm",
        "layer_id",
        "eps",
        "freqs_cis",
    ),
    "kernels/ops/speculative/dspark/dspark_draft_model.py": (
        "execute(main_x)",
        "execute(wkv_linears)",
        "execute(allow_strided_output)",
    ),
    "kernels/ops/speculative/dspark/commit_swa.py": ("committed_swa_locations",),
    "srt/mem_cache/deepseek_v4_memory_pool.py": (
        "uniform_fp8",
        "kv_layout",
        "swa_page_size",
        "get_swa_raw_buffer",
        "swa_req_ring_size",
        "full_to_swa_index_mapping",
    ),
    "srt/speculative/dspark_components/dspark_kv_inject.py": (
        "TargetHiddenKvInjector",
        "_inject_mla",
        "draft_model",
    ),
}


class _Committed(NamedTuple):
    """A verify's committed rows, ``committed_swa_locations``'s inputs."""

    cache_loc: torch.Tensor
    mapping: torch.Tensor
    commit: torch.Tensor
    width: int

    def slots(self):
        from sglang.kernels.ops.speculative.dspark.commit_swa import committed_swa_locations

        return committed_swa_locations(*self)


class _Stages:
    """The draft stages' tensors as the op takes them, or why it cannot (``why``)."""

    def __init__(self, model, pool):
        from aklr.plugins.sglang.monokernels.deepseek_v41.reference import DRAFT_STAGES

        attns = [s.self_attn for s in model.stages]
        self.wkv = [a.wkv for a in attns]
        self.layers = [a.layer_id for a in attns]
        self.eps = attns[0].eps
        self.weight = self.freqs = None
        self.why = None
        if len(attns) != DRAFT_STAGES:
            self.why = f"{len(attns)} stages"
        elif sys.modules[DSPARK].is_unified_kv_triton():
            self.why = "unified KV"
        elif pool.uniform_fp8 or pool.kv_layout.value != "v4":
            self.why = f"a {pool.kv_layout.value} pool"
        elif any(a.eps != self.eps for a in attns):
            self.why = "the stages' eps differ"
        elif any(a.kv_norm.weight.dtype != torch.bfloat16 or a.kv_norm.weight.numel() != 512 for a in attns):
            self.why = "kv_norm weights not [512] bf16"
        elif any(not torch.equal(a.freqs_cis, attns[0].freqs_cis) for a in attns):
            self.why = "the stages' rotary tables differ"
        else:
            self.weight = torch.stack([a.kv_norm.weight.data.reshape(512) for a in attns])
            self.freqs = torch.view_as_real(attns[0].freqs_cis).flatten(-2).contiguous()


def _stages(model, pool):
    st = model.__dict__.get("_mono_inject")
    if st is None:
        st = model.__dict__["_mono_inject"] = _Stages(model, pool)
        if st.why is not None:
            _LOGGER.info("DSV4.1 glue inject_store: %s, SGLang's store", st.why)
    return None if st.why is not None else st


def _stacked(kvs) -> torch.Tensor:
    """The stages' kv [rows, stages, 512]: a view where they are column blocks of one tensor, else a copy."""
    base, step = kvs[0], kvs[0].element_size()
    if all(
        kv.stride() == base.stride() and kv.data_ptr() == base.data_ptr() + s * 512 * step
        for s, kv in enumerate(kvs)
    ) and base.stride() == (len(kvs) * 512, 1):
        return base.as_strided((base.shape[0], len(kvs), 512), (len(kvs) * 512, 512, 1))
    return torch.stack([kv for kv in kvs], 1)


def _store(st, kvs, positions, pool, committed: _Committed) -> bool:
    """Whether AKLR serves the op's launch."""
    from aklr.plugins.sglang.monokernels.deepseek_v41 import api
    from aklr.plugins.sglang.monokernels.deepseek_v41.spec import _aligned_all, pages, unserved

    page = pool.swa_page_size
    caches = {
        f"swa_cache_{s}": pages("a draft stage's SWA cache", pool.get_swa_raw_buffer(layer), page)
        for s, layer in enumerate(st.layers)
    }
    kv = _stacked(kvs)
    # SGLang's per-step tensors, those not 16-byte aligned copied in one launch
    positions, cache_loc, commit = _aligned_all(
        [positions.long().contiguous(), committed.cache_loc, committed.commit]
    )
    call = {
        "kv": kv, "kv_norm_weight": st.weight, "freqs": st.freqs, "positions": positions, "cache_loc": cache_loc,
        "full_to_swa": committed.mapping, "commit_lens": commit, **caches, "rows_per_request": committed.width,
        "layout": "padded_pages", "eps": float(st.eps),
        "swa_slots": torch.empty(kv.shape[0], dtype=torch.int32, device=kv.device),
    }  # fmt: skip
    return not unserved("deepseek_v41_draft_inject", api.deepseek_v41_draft_inject(**call), call)


def _write_target_hidden_kv(orig, self, *, main_hidden, swa_loc, positions, pool, **kwargs):
    committed = swa_loc if isinstance(swa_loc, _Committed) else None
    st = None if kwargs or committed is None else _stages(self, pool)
    if st is not None:
        kvs = sys.modules[DSPARK].CommitKvProj.execute(
            main_x=self.project_target_hidden(main_hidden),
            wkv_linears=st.wkv,
            allow_strided_output=True,
        )
        if _store(st, kvs, positions, pool, committed):
            return None
        # SGLang's store on the projections already made (its HIP writer takes contiguous rows)
        self.store_commit_kv(
            kvs=[kv.contiguous() for kv in kvs], swa_loc=committed.slots(), positions=positions, pool=pool
        )
        return None
    if committed is not None:
        swa_loc = committed.slots()
    return orig(self, main_hidden=main_hidden, swa_loc=swa_loc, positions=positions, pool=pool, **kwargs)


def _inject_mla(orig, self, *args, **kwargs):
    """The committed rows' slots in the store's launch, where SGLang makes them with ``committed_swa_locations``."""
    pool, cache_loc = kwargs.get("pool"), kwargs.get("cache_loc")
    loc2d, commit = kwargs.get("cache_loc_2d"), kwargs.get("commit_lens")
    mapping = getattr(pool, "full_to_swa_index_mapping", None)
    if (
        args
        or kwargs.get("swa_loc") is not None
        or getattr(pool, "swa_req_ring_size", None) is not None
        or cache_loc is None
        or loc2d is None
        or commit is None
        or mapping is None
        or not cache_loc.is_cuda
        or not cache_loc.is_contiguous()
        or cache_loc.dtype != torch.int64
        or not commit.is_contiguous()
        or commit.dtype != torch.int32
        or mapping.dtype != torch.int64
        or not mapping.is_contiguous()
        or cache_loc.numel() != loc2d.numel()
    ):
        return orig(self, *args, **kwargs)
    with torch.inference_mode():
        self.draft_model.write_target_hidden_kv(
            main_hidden=kwargs["target_hidden"],
            swa_loc=_Committed(cache_loc, mapping, commit, loc2d.shape[1]),
            positions=kwargs["positions"],
            pool=pool,
        )


def install() -> None:
    if not flag(ENV) or torch.version.hip is None:
        return
    import importlib

    dspark = importlib.import_module(DSPARK).DeepseekV4ForCausalLMDSpark
    route(dspark, "write_target_hidden_kv", _write_target_hidden_kv)
    injector = importlib.import_module(INJECTOR).TargetHiddenKvInjector
    route(injector, "_inject_mla", _inject_mla)
