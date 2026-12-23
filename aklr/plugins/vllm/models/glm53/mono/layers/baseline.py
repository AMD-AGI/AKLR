# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import contextlib
import copy
import json
import math
import os
import statistics
import tempfile
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import DistBaseline
from aklr.core.operator.baseline import REPLAYS, ROTATING_BUFFER_MB, WARMUP_CALLS, Performance
from aklr.plugins.vllm.models.glm53.mono.layers.reference import (
    BLOCK,
    EPS,
    HELD,
    INDEX_DIM,
    INDEX_TOPK,
    KV_CACHE_DTYPE,
    ROPE_BASE,
    ROPE_DIM,
    ROUTED,
    ROUTED_SCALE,
)
from aklr.plugins.vllm.vllm_baseline import VllmBaseline

# The settings of the servers the operators are defined for. vLLM reads them from the environment.
SETTINGS = {"VLLM_ROCM_USE_AITER": "1", "VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS": "1"}
# What such a server is started with, which no tensor of a call tells. vLLM sizes a layer's buffers by
# them, and picks the indexer's top-k kernel by the longest context it may meet.
MAX_MODEL_LEN = 1048576  # GLM-5.3's max_position_embeddings
MAX_BATCHED_TOKENS = 16384  # vLLM's own choice on these GPUs
MAX_SEQS = 1024
# GLM-5.3 has 78 layers: the first 3 dense, an indexer in those and in every fourth from layer 6 on.
# One layer stands for each kind. None is layer 0: vLLM runs a model's first layer another way.
LAYERS = 78
DENSE_LAYERS = 3
DENSE_INDEX_LAYER, MOE_LAYER, MOE_INDEX_LAYER = 1, 3, 6
INDEX_HEADS = 32
# The tensors a step gives a layer besides the stream. A server derives the step's metadata from them.
STEP = ("positions", "slot_mapping", "block_table", "seq_lens", "topk_indices")
# The default device of a server's worker: what vLLM makes without naming a device is on the CPU.
HOST = torch.device("cpu")


@dataclass(frozen=True)
class _Built:
    """A layer of vLLM's, built for the calls of one kind and sizes."""

    layer: Any  # the DeepseekV32DecoderLayer
    config: Any  # the VllmConfig it is built under, a server's
    held: dict[str, tuple[Any, str]]  # each of HELD's names the layer has: its (module, attribute)
    nothing: dict[int, torch.Tensor]  # by rows: the zeros run hands the layer in place of an MLP output


class Glm53LayerBaseline(VllmBaseline, DistBaseline):
    """vLLM 0.35.0's own DeepseekV32DecoderLayer, run as a server of several ranks runs it in a decode
    step. The kind is read off the inputs: an indexer where there is an index cache, experts where there
    are theirs, else the dense MLP.

    The layer is built once for each kind and sizes (_built), as a server builds it: fp8 weights, an fp8 KV
    cache, the aiter backends, SETTINGS in the environment. Each call points the layer's parameters, rotary
    table and caches at the call's tensors. Nothing is copied.

    What to know before changing it (the reasons: ../README.md):
    - The operator's stream is whole, but a server's layer is given the layer before's MLP output not yet
      summed over the ranks. So every rank hands zeros for that output, and the layer's own MLP output is
      summed by one more fused_allreduce_rms_norm, as the next layer would.
    - A step's attention metadata is built by vLLM's own builders once for the step (_step), not at every
      call. A step's first call is therefore not one to time, and may not be inside a CUDA graph's capture.
    - The forward context names a full CUDA graph, as in a server. vLLM then picks the indexer's top-k
      kernel by MAX_MODEL_LEN.
    - A layer that selects writes its top-k into a tensor of the call's own, which the call returns.
    """

    # [model-eager]: vllm.models.deepseek_v32.amd.model.DeepseekV32Model
    compiled = False
    group: Any = None  # vLLM's GroupCoordinator of the ranks
    stream: torch.cuda.Stream | None = None  # the one every graph of this process is captured on
    undo: Any = None  # what teardown undoes, a contextlib.ExitStack
    layers: dict[tuple[Any, ...], _Built] = {}
    # By the id of a step's block table: the step's tensors (a weak reference and the version met), the
    # layer, and the metadata derived.
    steps: dict[int, tuple[list[tuple[Any, int]], _Built, dict[str, Any]]] = {}

    @classmethod
    def setup(cls) -> None:
        # on use: AKLR also loads without vLLM
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
        from vllm.distributed import parallel_state
        from vllm.v1.worker import workspace

        ranks, device = dist.get_world_size(), torch.cuda.current_device()
        cls.undo = contextlib.ExitStack()
        cls.undo.callback(rocm_aiter_ops.refresh_env_variables)
        cls.undo.callback(_set_environment, {name: os.environ.get(name) for name in SETTINGS})
        _set_environment(SETTINGS)
        rocm_aiter_ops.refresh_env_variables()  # vLLM read the settings when it was imported
        config = VllmConfig(parallel_config=ParallelConfig(tensor_parallel_size=ranks))
        with HOST, set_current_vllm_config(config):
            parallel_state.init_distributed_environment(ranks, dist.get_rank(), local_rank=device)
            cls.undo.callback(_leave_world)
            parallel_state.initialize_model_parallel(ranks)
            cls.undo.callback(parallel_state.destroy_model_parallel)
            cls.group = parallel_state.get_tp_group()
            workspace.init_workspace_manager(torch.device("cuda", device))
            cls.undo.callback(workspace.reset_workspace_manager)

    @classmethod
    def teardown(cls) -> None:
        from vllm.model_executor.layers import rotary_embedding

        # vLLM keeps every rotary module it makes. Ours hold a call's table, so they are dropped.
        made = rotary_embedding._ROPE_DICT
        tables = {id(built.layer.self_attn.rotary_emb) for built in cls.layers.values()}
        for key in [key for key, module in made.items() if id(module) in tables]:
            del made[key]
        cls.steps.clear()
        cls.layers.clear()
        cls.undo.close()
        cls.group = cls.undo = None

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As DistBaseline's, but the graph is captured as a server captures its own: inside its group's
        graph_capture, and every graph of the process on one stream. vLLM's wvSplitKrc keeps a workspace
        for each stream a graph is captured on. It has 8, and raises at the ninth.
        """
        from vllm.distributed.parallel_state import GraphCaptureContext

        size = sum(v.nbytes for v in inputs.values() if isinstance(v, torch.Tensor))
        copies = [copy.deepcopy(inputs) for _ in range(math.ceil(ROTATING_BUFFER_MB * 2**20 / size))]
        cls = type(self)
        if cls.stream is None:
            cls.stream = torch.cuda.Stream()
        stream = cls.stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for i in range(WARMUP_CALLS):
                fn(**copies[i % len(copies)])
        graph = torch.cuda.CUDAGraph()
        with (
            type(self).group.graph_capture(GraphCaptureContext(stream)),
            torch.cuda.graph(graph, stream=stream),
        ):
            results = [fn(**c) for c in copies]
        del results
        dist.barrier()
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

    def run(self, **c: Any) -> Any:
        from vllm.config import CUDAGraphMode, set_current_vllm_config
        from vllm.forward_context import set_forward_context
        from vllm.models.common.ops.fused_allreduce_rms_norm import fused_allreduce_rms_norm

        built = self._built(c)
        layer, attention = built.layer, built.layer.self_attn
        for name, (module, attribute) in built.held.items():
            held = getattr(module, attribute)
            if isinstance(held, torch.nn.Parameter):
                held.data = c[name]
            else:
                setattr(module, attribute, c[name])
        attention.bind_kv_cache(c["kv_cache"])
        rows = c["positions"].shape[0]
        handed = "topk_indices" in c
        if handed:
            attention.impl.topk_indices_buffer = c["topk_indices"]
        else:
            attention.indexer.k_cache.bind_kv_cache(c["index_k_cache"])
            top = torch.empty((rows, INDEX_TOPK), dtype=torch.int32, device=c["positions"].device)
            for holder in (attention, attention.indexer, attention.indexer_op):
                holder.topk_indices_buffer = top
        metadata = self._step(built, c)
        nothing = built.nothing.get(rows)
        if nothing is None:
            nothing = built.nothing[rows] = torch.zeros_like(c["hidden_states"])
        with (
            HOST,
            set_current_vllm_config(built.config),
            set_forward_context(
                metadata,
                built.config,
                num_tokens=rows,
                cudagraph_runtime_mode=CUDAGraphMode.FULL,
                slot_mapping=dict.fromkeys(metadata, c["slot_mapping"]),
            ),
        ):
            own, stream = layer(c["positions"], nothing, c["hidden_states"])
            # The sum the next layer would make. Its norm is not read, so any layer's weight will do.
            _, out = fused_allreduce_rms_norm(own, stream, layer.input_layernorm)
        return out if handed else (out, top)

    @classmethod
    def _built(cls, c: dict[str, Any]) -> _Built:
        """vLLM's layer for the call: of its kind and sizes, built at the first such call."""
        ranks = dist.get_world_size()
        indexes, has_experts = "index_k_cache" in c, "w13_weight" in c
        index = DENSE_INDEX_LAYER if not has_experts else MOE_INDEX_LAYER if indexes else MOE_LAYER
        hf_config = _hf_config(c, ranks)
        key = (index, c["kv_cache"].shape[1], json.dumps(hf_config, sort_keys=True))
        if key not in cls.layers:
            cls.layers[key] = _build(index, hf_config, ranks, c["kv_cache"].shape[1], set(c))
        return cls.layers[key]

    @classmethod
    def _step(cls, built: _Built, c: dict[str, Any]) -> dict[str, Any]:
        """The metadata of the layer's attention and, where it has one, of its indexer, by the names vLLM's
        forward context holds them by.

        Built by vLLM's own builders, as its model runner calls them for a decode step of a row a request.
        Each step has builders of its own: a builder's metadata is views of its buffers. Built once for a
        step's tensors, and kept while they live and are not written.
        """
        from vllm.config import set_current_vllm_config
        from vllm.v1.attention.backend import CommonAttentionMetadata

        tensors = [c[name] for name in STEP if name in c]
        table = c["block_table"]
        held = cls.steps.get(id(table))
        if held is not None and held[1] is built:
            met = zip(held[0], tensors, strict=True)
            if all(of() is tensor and version == tensor._version for (of, version), tensor in met):
                return held[2]
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "a step is met first inside a CUDA graph's capture: its metadata is derived outside a"
                " server's graphs, so it is to be called once before"
            )
        attention = built.layer.self_attn
        rows = c["positions"].shape[0]
        if "seq_lens" in c:
            seq_lens = c["seq_lens"]
        else:
            # A layer handed its keys has no seq_lens. vLLM reads as many of the keys as the metadata tells.
            # That is a row's position + 1, but for the rows a CUDA graph is captured with, at position 0.
            handed = (c["topk_indices"] >= 0).sum(dim=1)
            seq_lens = torch.maximum(c["positions"] + 1, handed).to(torch.int32)
        starts = torch.arange(rows + 1, dtype=torch.int32, device="cpu")
        common = CommonAttentionMetadata(
            query_start_loc=starts.to(table.device),
            query_start_loc_cpu=starts,
            seq_lens=seq_lens,
            seq_lens_cpu_upper_bound=seq_lens.cpu(),
            num_reqs=rows,
            num_actual_tokens=rows,
            max_query_len=1,
            max_seq_len=int(seq_lens.max()),
            block_table_tensor=table,
            slot_mapping=c["slot_mapping"],
        )
        caches: list[tuple[Any, str, dict[str, int]]] = [(attention, attention.layer_name, {})]
        if attention.indexer is not None:
            k_cache = attention.indexer.k_cache
            caches.append((k_cache, k_cache.prefix, {"block_table_width": table.shape[1]}))
        metadata = {}
        with HOST, set_current_vllm_config(built.config):
            for cache, name, more in caches:
                builder = cache.get_attn_backend().get_builder_cls()(
                    cache.get_kv_cache_config(built.config).spec, [name], built.config, table.device, **more
                )
                metadata[name] = builder.build(0, common)
        for key in [key for key, (its, _, _) in cls.steps.items() if any(of() is None for of, _ in its)]:
            del cls.steps[key]
        cls.steps[id(table)] = (
            [(weakref.ref(tensor), tensor._version) for tensor in tensors],
            built,
            metadata,
        )
        return metadata


def _hf_config(c: dict[str, Any], ranks: int) -> dict[str, Any]:
    """GLM-5.3's config.json, as far as vLLM reads it for a layer, at the sizes of the call's tensors. A
    size no tensor of the call tells is GLM-5.3's own.
    """
    heads, d_nope, kv_lora = c["w_uk_t"].shape
    config = {
        "architectures": ["GlmMoeDsaForCausalLM"],
        "model_type": "glm_moe_dsa",
        "dtype": "bfloat16",
        "num_hidden_layers": LAYERS,
        "max_position_embeddings": MAX_MODEL_LEN,
        "hidden_size": c["hidden_states"].shape[1],
        "hidden_act": "silu",
        "rms_norm_eps": EPS,
        "num_attention_heads": heads * ranks,
        "num_key_value_heads": heads * ranks,
        "q_lora_rank": c["q_a_norm_weight"].shape[0],
        "kv_lora_rank": kv_lora,
        "qk_nope_head_dim": d_nope,
        "qk_rope_head_dim": ROPE_DIM,
        "qk_head_dim": d_nope + ROPE_DIM,
        "head_dim": d_nope,
        "v_head_dim": c["w_uv"].shape[2],
        "rope_interleave": True,
        "rope_parameters": {"rope_theta": int(ROPE_BASE), "rope_type": "default"},
        "index_topk": INDEX_TOPK,
        "index_head_dim": INDEX_DIM,
        "index_n_heads": INDEX_HEADS,
        "indexer_rope_interleave": True,
        "index_topk_freq": 4,
        "index_skip_topk_offset": DENSE_LAYERS,
        "indexer_types": [
            "full" if n < DENSE_LAYERS or (n - DENSE_LAYERS) % 4 == 3 else "shared" for n in range(LAYERS)
        ],
        "first_k_dense_replace": DENSE_LAYERS,
        "moe_layer_freq": 1,
        "mlp_layer_types": ["dense"] * DENSE_LAYERS + ["sparse"] * (LAYERS - DENSE_LAYERS),
        "intermediate_size": 12288,
        "moe_intermediate_size": 2048,
        "n_routed_experts": 256,
        "n_shared_experts": 1,
        "num_experts_per_tok": ROUTED,
        "routed_scaling_factor": ROUTED_SCALE,
        "moe_router_dtype": "float32",
        "n_group": 1,
        "topk_group": 1,
        "topk_method": "noaux_tc",
        "scoring_func": "sigmoid",
        "norm_topk_prob": True,
        "quantization_config": {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "activation_scheme": "dynamic",
            "weight_block_size": [BLOCK, BLOCK],
        },
    }
    if "wk_weights_proj_weight" in c:
        config["index_head_dim"] = c["k_norm_weight"].shape[0]
        config["index_n_heads"] = c["wk_weights_proj_weight"].shape[0] - c["k_norm_weight"].shape[0]
    if "w13_weight" in c:
        config["n_routed_experts"] = c["router_weight"].shape[0]
        config["n_shared_experts"] = c["w13_weight"].shape[0] - c["router_weight"].shape[0]
        config["moe_intermediate_size"] = c["w2_weight"].shape[2] * ranks
    else:
        config["intermediate_size"] = c["down_weight"].shape[1] * ranks
    return config


def _build(index: int, hf_config: dict[str, Any], ranks: int, block_slots: int, names: set[str]) -> _Built:
    """Builds layer `index` of a model of hf_config as a server of `ranks` ranks builds it on this rank.

    It uses vLLM's own configs (the model's is read from a temporary config.json), builds the layer as
    vLLM's loader does, and runs vLLM's post-load processing on it. names are the call's inputs: the
    weights are a call's, given already processed. block_slots is the slots of a block of the KV cache.
    """
    from vllm.config import (
        CacheConfig,
        KernelConfig,
        ModelConfig,
        ParallelConfig,
        SchedulerConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.deepseek_v32.amd.model import DeepseekV32DecoderLayer
    from vllm.utils.torch_utils import set_default_torch_dtype

    device = torch.device("cuda", torch.cuda.current_device())
    with tempfile.TemporaryDirectory() as directory:
        (Path(directory) / "config.json").write_text(json.dumps(hf_config))
        model_config = ModelConfig(model=directory)
    config = VllmConfig(
        model_config=model_config,
        cache_config=CacheConfig(cache_dtype=KV_CACHE_DTYPE, block_size=block_slots),
        parallel_config=ParallelConfig(tensor_parallel_size=ranks),
        scheduler_config=SchedulerConfig(
            max_model_len=model_config.max_model_len,
            is_encoder_decoder=False,
            max_num_batched_tokens=MAX_BATCHED_TOKENS,
            max_num_seqs=MAX_SEQS,
        ),
        kernel_config=KernelConfig(linear_backend="aiter", moe_backend="aiter"),
    )
    # the buffer a server's layers share; a call puts its own in its place
    top = torch.empty((MAX_BATCHED_TOKENS, hf_config["index_topk"]), dtype=torch.int32, device=device)
    with HOST, set_current_vllm_config(config), set_default_torch_dtype(model_config.dtype):
        with device:
            layer = DeepseekV32DecoderLayer(config, f"model.layers.{index}", topk_indices_buffer=top)
        process_weights_after_loading(layer, model_config, device)
    held = {}
    for name in names & set(HELD):
        module, _, attribute = HELD[name].rpartition(".")
        held[name] = (layer.get_submodule(module), attribute)
    return _Built(layer=layer, config=config, held=held, nothing={})


def _set_environment(values: Mapping[str, str | None]) -> None:
    """Each name of values at its value in the environment, or out of it at None."""
    for name, value in values.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def _leave_world() -> None:
    """Undoes vLLM's init_distributed_environment, but keeps torch.distributed's own group, which
    destroy_distributed_environment would destroy.
    """
    from vllm.distributed import parallel_state

    parallel_state._WORLD.destroy()
    parallel_state._WORLD = None
    parallel_state._NODE_COUNT = None
