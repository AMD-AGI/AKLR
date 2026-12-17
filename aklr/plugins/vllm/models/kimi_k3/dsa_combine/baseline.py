# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM 0.35 runs for a Kimi-K3.1 DSA layer's decode combine and gate under DCP: its DCP manager's combine with the
value projection (``dcp_a2a_v_up_proj_lse_reduce`` on its DCP group: the empty shards' LSEs masked, from 8 rows every
head projected by W_UV and the values all-to-all, the merge), then the wrapper's ``* sigmoid(gate)``. vLLM's TP and
DCP groups are set up over torch.distributed's ranks at the first call where none are, without vLLM's custom all-reduce:
the combine's all-to-all is torch.distributed's, and aiter's custom all-reduce maps its IPC buffers over the default
store, which it takes only as a pure TCP store (a validation's process group's is not)."""

import torch
import torch.distributed as dist

from aklr.core.contract.baseline import DistOpBaseline
from aklr.plugins.vllm.models.kimi_k3.latent_moe.baseline import _short_rpc_base

__all__ = ["KimiK3DsaDcpCombineVupGateBaseline"]


def _vllm_dcp(tp_size, device):
    """vLLM's DCP group (TP and DCP over every rank), set up over torch.distributed's ranks if none is."""
    try:
        from vllm.config import VllmConfig, set_current_vllm_config
        from vllm.distributed import parallel_state as ps
    except ImportError as e:
        raise NotImplementedError("vLLM's DCP combine needs vLLM") from e
    if not ps.model_parallel_is_initialized():
        if not dist.is_initialized() or dist.get_world_size() != tp_size:
            raise NotImplementedError(f"vLLM's DCP combine needs a group of {tp_size} ranks")
        custom = ps._ENABLE_CUSTOM_ALL_REDUCE
        ps.set_custom_all_reduce(False)
        try:
            with set_current_vllm_config(VllmConfig()), _short_rpc_base():
                ps.init_distributed_environment(
                    world_size=tp_size, rank=dist.get_rank(), local_rank=device.index, backend="nccl"
                )
                ps.initialize_model_parallel(
                    tensor_model_parallel_size=tp_size, decode_context_model_parallel_size=tp_size
                )
        finally:
            ps.set_custom_all_reduce(custom)
    group = ps.get_dcp_group()
    if group.world_size != tp_size:
        raise NotImplementedError(f"vLLM's DCP group has {group.world_size} ranks, not {tp_size}")
    return group


class KimiK3DsaDcpCombineVupGateBaseline(DistOpBaseline):
    def baseline(self, *, part, lse, w_uv, gate, seq_lens, query_start_loc, tp_size=8, base_e=True, out=None):
        """vLLM's combine into this rank's [n_rows, gate_dim], then the gate."""
        from vllm.v1.attention.ops import dcp

        group = _vllm_dcp(tp_size, part.device)
        core = torch.empty_like(gate)
        dcp.dcp_a2a_v_up_proj_lse_reduce(part, lse, w_uv, core, cp_group=group, is_lse_base_on_e=bool(base_e),
                                         seq_lens=seq_lens, query_start_loc=query_start_loc)  # fmt: skip
        result = core * gate.sigmoid()
        return {"out": result if out is None else out.copy_(result)}
