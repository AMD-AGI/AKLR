# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
import math
import os
import statistics
import tempfile
from collections.abc import Callable
from contextlib import ExitStack
from types import SimpleNamespace
from typing import Any

import torch

from aklr.core.operator import Baseline, Performance
from aklr.core.operator.baseline import REPLAYS, WARMUP_CALLS

# the settings of the servers the operator is defined for, which vLLM reads from the environment
SETTINGS = {"VLLM_ROCM_USE_AITER": "1", "VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS": "1"}
MAX_TOKENS = 16384  # of a call: vLLM sizes the buffers of a layer by a server's max_num_batched_tokens
ROTATED_EXPERTS = 256  # a timing's calls route to this many experts in all, so none finds its weights cached


class _Glm53MoEBaseline(Baseline):
    """The forward of vLLM's DeepseekV2MoE, of a layer built as a GLM-5.3 server builds it on one of its
    GPUs, holding the weights given: aiter's grouped top-k and fused MoE, as vLLM calls them. A subclass
    is of one format of the experts' weights.
    """

    weights: str  # the format, as _vllm_moe names it

    def forward(
        self,
        hidden_states: torch.Tensor,
        already_sequence_parallel: bool,
        gate_weight: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
        held: dict[str, torch.Tensor],
        top_k: int,
        routed_scaling_factor: float,
    ) -> torch.Tensor:
        """vLLM's forward on the layer of these sizes. held is the experts' tensors by vLLM's names for
        them: w13_weight and w2_weight, and their scales.
        """
        # on use: AKLR also loads without vLLM
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.utils.system_utils import set_env_var

        # vLLM caches what it reads: restore the environment, then refresh the cache
        with ExitStack() as stack:
            stack.callback(rocm_aiter_ops.refresh_env_variables)
            for name, value in SETTINGS.items():
                stack.enter_context(set_env_var(name, value))
            rocm_aiter_ops.refresh_env_variables()
            layer, forward = _vllm_moe(
                self.weights,
                gate_weight.shape,
                held["w13_weight"].shape[0],
                held["w13_weight"].shape[1] // 2,
                top_k,
                routed_scaling_factor,
            )
            # the layer is one for every call of its sizes, the weights a call's own
            experts = layer.experts.routed_experts
            layer.gate.weight.data = gate_weight
            layer.gate.e_score_correction_bias.data = e_score_correction_bias
            for name, tensor in held.items():
                getattr(experts, name).data = tensor
            return forward(layer, hidden_states, already_sequence_parallel)

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As Baseline's, with two differences. The copies share the experts' weights, which are too large
        to copy. Each copy has the gate's rows rolled by top_k more than the one before, so a call routes
        to other experts than the calls before it, as a model's layers each read weights of their own.
        """
        top_k, experts = inputs["top_k"], inputs["gate_weight"].shape[0]
        copies = [
            inputs
            | {
                "hidden_states": inputs["hidden_states"].clone(),
                "gate_weight": inputs["gate_weight"].roll(turn * top_k, 0),
                "e_score_correction_bias": inputs["e_score_correction_bias"].roll(turn * top_k, 0),
            }
            for turn in range(math.ceil(min(ROTATED_EXPERTS, experts) / top_k))
        ]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for index in range(max(WARMUP_CALLS, len(copies))):
                fn(**copies[index % len(copies)])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            results = [fn(**copy) for copy in copies]  # kept: each call writes an output of its own
        del results
        graph.replay()
        events = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(REPLAYS)
        ]
        for start, end in events:
            start.record()
            graph.replay()
            end.record()
        torch.cuda.synchronize()
        ms = statistics.median(start.elapsed_time(end) for start, end in events) / len(copies)
        return Performance(ms=ms, metrics=self.metrics(inputs, ms))


class Glm53MoEFp8Baseline(_Glm53MoEBaseline):
    """Of fp8 weights, on a GPU whose fp8 is e4m3fnuz."""

    weights = "fp8"

    def run(
        self,
        hidden_states: torch.Tensor,
        already_sequence_parallel: bool,
        gate_weight: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
        w13_weight: torch.Tensor,
        w13_weight_scale_inv: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_weight_scale_inv: torch.Tensor,
        top_k: int,
        routed_scaling_factor: float,
    ) -> torch.Tensor:
        held = {
            "w13_weight": w13_weight,
            "w13_weight_scale_inv": w13_weight_scale_inv,
            "w2_weight": w2_weight,
            "w2_weight_scale_inv": w2_weight_scale_inv,
        }
        return self.forward(
            hidden_states,
            already_sequence_parallel,
            gate_weight,
            e_score_correction_bias,
            held,
            top_k,
            routed_scaling_factor,
        )


class Glm53MoEMxfp4Baseline(_Glm53MoEBaseline):
    """Of MXFP4 weights with MXFP4 inputs, on gfx950."""

    weights = "mxfp4"

    def run(
        self,
        hidden_states: torch.Tensor,
        already_sequence_parallel: bool,
        gate_weight: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
        w13_weight: torch.Tensor,
        w13_weight_scale: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_weight_scale: torch.Tensor,
        top_k: int,
        routed_scaling_factor: float,
    ) -> torch.Tensor:
        held = {
            "w13_weight": w13_weight,
            "w13_weight_scale": w13_weight_scale,
            "w2_weight": w2_weight,
            "w2_weight_scale": w2_weight_scale,
        }
        return self.forward(
            hidden_states,
            already_sequence_parallel,
            gate_weight,
            e_score_correction_bias,
            held,
            top_k,
            routed_scaling_factor,
        )


# what vLLM reads of a checkpoint's quantization_config, by the format of the experts' weights
_FP4 = {
    "dtype": "fp4",
    "qscheme": "per_group",
    "ch_axis": -1,
    "group_size": 32,
    "block_size": None,
    "symmetric": None,
    "round_method": "half_even",
    "scale_type": "float",
    "zero_point_type": "int32",
    "scale_format": "e8m0",
    "scale_calculation_mode": "even",
    "mx_element_dtype": None,
    "observer_cls": "PerBlockMXObserver",
    "is_scale_quant": False,
}
QUANTIZATION = {
    "fp8": {
        "quant_method": "fp8",
        "fmt": "e4m3",
        "activation_scheme": "dynamic",
        "weight_block_size": [128, 128],
    },
    "mxfp4": {
        "quant_method": "quark",
        "global_quant_config": {
            "input_tensors": _FP4 | {"is_dynamic": True},
            "output_tensors": None,
            "weight": _FP4 | {"is_dynamic": False},
            "bias": None,
            "target_device": None,
        },
        "exclude": ["model.layers.3.mlp.gate"],
        "layer_type_quant_config": {},
        "layer_quant_config": {},
        "export": {
            "kv_cache_group": [],
            "min_kv_scale": 0.0,
            "pack_method": "reorder",
            "weight_format": "real_quantized",
            "weight_merge_groups": None,
        },
    },
}


@functools.cache
def _vllm_moe(
    weights: str,
    gate_shape: torch.Size,
    slots: int,
    intermediate: int,
    top_k: int,
    routed_scaling_factor: float,
) -> tuple[Any, Any]:
    """A layer of vLLM's DeepseekV2MoE of these sizes, as a GLM-5.3 server builds it on one GPU, and a
    forward that runs vLLM's own code of the class on it, also where AKLR's plugin has vLLM build its
    subclass. weights is the experts' format, a key of QUANTIZATION.

    It is built under the caller's SETTINGS, and a config that is a default one but for the tokens of a call.
    vLLM asks which GPU of the model's the process is: where there is no group, one of a single GPU is set up.
    """
    # on use: AKLR also loads without vLLM
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config
    from vllm.model_executor.layers.quantization.quark.quark import QuarkConfig
    from vllm.model_executor.models.deepseek_v2 import DeepseekV2MoE
    from vllm.platforms import current_platform
    from vllm.v1.worker import workspace

    routed, hidden = gate_shape
    config = SimpleNamespace(  # what the layer reads of GLM-5.3's config.json
        hidden_size=hidden,
        hidden_act="silu",
        n_routed_experts=routed,
        n_shared_experts=slots - routed,
        num_experts_per_tok=top_k,
        moe_intermediate_size=intermediate,
        moe_router_dtype="float32",
        routed_scaling_factor=routed_scaling_factor,
        topk_method="noaux_tc",
        scoring_func="sigmoid",
        norm_topk_prob=True,
        n_group=1,
        topk_group=1,
    )
    quant = {"fp8": Fp8Config, "mxfp4": QuarkConfig}[weights].from_config(QUANTIZATION[weights])
    vllm_config = VllmConfig()
    vllm_config.scheduler_config.max_num_batched_tokens = MAX_TOKENS
    with set_current_vllm_config(vllm_config):
        try:
            parallel_state.get_tp_group()
        except AssertionError:  # vLLM's way of telling there is no group
            handle, store = tempfile.mkstemp()  # the group's store: a file, for one process
            os.close(handle)
            parallel_state.init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method=f"file://{store}",
                local_rank=0,
                backend=current_platform.dist_backend,
            )
            parallel_state.initialize_model_parallel(1, 1)
        default = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)  # as vLLM's loader sets it while it builds a model
        if weights == "mxfp4":  # the Quark experts ask a server's model config for these while they are built
            vllm_config.model_config = SimpleNamespace(
                hf_config=config, dtype=torch.bfloat16, quantization_config=None
            )
        try:
            layer = DeepseekV2MoE(
                config=config,
                parallel_config=vllm_config.parallel_config,
                quant_config=quant,
                prefix="model.layers.3.mlp",
            ).to(torch.get_default_device())
        finally:
            torch.set_default_dtype(default)
            vllm_config.model_config = None
        # what vLLM's loader has the experts do once the weights are in
        experts = layer.experts.routed_experts
        experts.w13_weight.data.zero_()
        experts.w2_weight.data.zero_()
        experts.quant_method.process_weights_after_loading(experts)
    try:
        workspace.current_workspace_manager()
    except AssertionError:  # vLLM's way of telling a worker's buffers are not set up
        workspace.init_workspace_manager(torch.get_default_device())

    def forward(layer: Any, hidden_states: torch.Tensor, already_sequence_parallel: bool) -> torch.Tensor:
        with set_current_vllm_config(vllm_config), set_forward_context(None, vllm_config):
            return DeepseekV2MoE.forward(layer, hidden_states, already_sequence_parallel)

    return layer, forward
