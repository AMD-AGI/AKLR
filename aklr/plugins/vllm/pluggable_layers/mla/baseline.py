# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import copy
import json
import os
import statistics
import tempfile
import weakref
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import Baseline
from aklr.core.operator.baseline import REPLAYS, Performance, _rotated_copies

# The tensors of a step a call gives the layer. Its attention metadata is derived from them.
STEP = ("positions", "slot_mapping", "block_table", "seq_lens")
# What a server is started with, which no tensor of a call tells.
MAX_MODEL_LEN = 8192
MAX_BATCHED_TOKENS = 8192
MAX_SEQS = 256
# The default device of a server's worker: what vLLM makes without naming a device is on the CPU.
HOST = torch.device("cpu")


@dataclass(frozen=True)
class _Built:
    """vLLM's DeepseekV2MLAAttention, built for the calls of one shape."""

    attention: Any  # the DeepseekV2MLAAttention; its mla_attn is the MultiHeadLatentAttentionWrapper
    config: Any  # the VllmConfig it is built under


class MultiHeadLatentAttentionBaseline(Baseline):
    """vLLM 0.35.0's MultiHeadLatentAttentionWrapper.forward, of the DeepseekV2MLAAttention (or
    Glm4MoeLiteMLAAttention) DeepSeek-V2-Lite and GLM-4.7-Flash build on one GPU, holding the call's
    weights, rotary table, scale, eps and KV cache, in a forward context whose decode metadata vLLM's own
    builder derives from the call's step. AITER is on, and the attention backend is the one
    vLLM then picks.

    - The layer is built once for each shape. vLLM derives W_UK_T and W_UV from kv_b_proj after loading.
      Each uncaptured call refreshes them before timing. Graph capture uses the warmed weights (_derived).
    - A step's metadata is built outside a call's timing, again after a write to its tensors (_metadata).
    - The layer's submodules are built as vLLM builds them, so AKLR's own replacements of its linear
      layers, norms and rotary embedding run their fallbacks where they have no kernel.
    """

    layers: dict[tuple[Any, ...], _Built] = {}
    # By the id of a kv_b_weight: a weak reference to it, its version when derived from (None for an
    # inference tensor), and the W_UK_T and W_UV derived from it.
    derived: dict[int, tuple[Any, int | None, torch.Tensor, torch.Tensor]] = {}
    # By the id of a step's block table: the step's tensors (weak references and versions, None for an
    # inference tensor) and metadata.
    steps: dict[int, tuple[list[tuple[Any, int | None]], _Built, Any]] = {}

    def run(self, **c: Any) -> torch.Tensor:
        # on use: AKLR also loads without vLLM
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.utils.system_utils import set_env_var

        # vLLM caches what it reads: restore the environment, then refresh the cache
        with ExitStack() as stack:
            stack.callback(rocm_aiter_ops.refresh_env_variables)
            stack.enter_context(set_env_var("VLLM_ROCM_USE_AITER", "1"))
            rocm_aiter_ops.refresh_env_variables()
            from vllm.config import set_current_vllm_config
            from vllm.forward_context import set_forward_context
            from vllm.model_executor.layers.mla import MultiHeadLatentAttentionWrapper

            built = self._built(c)
            wrapper = built.attention.mla_attn
            attention = wrapper.mla_attn
            a_proj = (
                wrapper.fused_qkv_a_proj if c["q_a_norm_weight"] is not None else wrapper.kv_a_proj_with_mqa
            )
            q_proj = wrapper.q_b_proj if c["q_a_norm_weight"] is not None else wrapper.q_proj
            a_proj.weight.data = c["a_weight"]
            q_proj.weight.data = c["q_weight"]
            if c["q_a_norm_weight"] is not None:
                wrapper.q_a_layernorm.weight.data = c["q_a_norm_weight"]
                wrapper.q_a_layernorm.variance_epsilon = c["eps"]
            wrapper.kv_a_layernorm.weight.data = c["kv_a_norm_weight"]
            wrapper.kv_a_layernorm.variance_epsilon = c["eps"]
            wrapper.kv_b_proj.weight.data = c["kv_b_weight"]
            wrapper.o_proj.weight.data = c["o_weight"]
            wrapper.rotary_emb.cos_sin_cache = c["cos_sin_cache"]
            attention.impl.scale = c["scale"]
            uk_t, uv = self._derived(attention, c["kv_b_weight"])
            attention.W_UK_T.data, attention.W_UV.data = uk_t, uv
            attention.bind_kv_cache(c["kv_cache"])
            metadata = self._metadata(built, c)
            rows = c["positions"].shape[0]
            with (
                HOST,
                set_current_vllm_config(built.config),
                set_forward_context(
                    {attention.layer_name: metadata},
                    built.config,
                    num_tokens=rows,
                    slot_mapping={attention.layer_name: c["slot_mapping"]},
                ),
            ):
                # vLLM's class's own function: where AKLR's plugin has vLLM build its subclass, not
                # AKLR's forward
                return MultiHeadLatentAttentionWrapper.forward(wrapper, c["positions"], c["hidden_states"])

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As Baseline's, but every copy is called once before the capture, which derives its weights and
        metadata outside the graph. A call rewrites the same cache entries with the same values.
        """
        size = sum(v.nbytes for v in inputs.values() if isinstance(v, torch.Tensor))
        copies = [copy.deepcopy(inputs) for _ in range(_rotated_copies(size))]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for c in copies:
                fn(**c)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            results = [fn(**c) for c in copies]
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

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: the weights, the cached entries the tokens attend, the step's entries,
        and the input and output rows.
        """
        weights = ("a_weight", "q_a_norm_weight", "q_weight", "kv_a_norm_weight", "kv_b_weight", "o_weight")
        moved = sum(inputs[name].nbytes for name in weights if inputs[name] is not None)
        entry = inputs["kv_cache"].shape[2] * inputs["kv_cache"].element_size()
        moved += (int(inputs["seq_lens"].sum()) + inputs["positions"].shape[0]) * entry
        moved += 2 * inputs["hidden_states"].nbytes
        return {"GB/s": moved / ms / 1e6}

    @classmethod
    def _built(cls, c: dict[str, Any]) -> _Built:
        """vLLM's layer for the call's shape, built at the first such call."""
        hf_config = _hf_config(c)
        key = (json.dumps(hf_config, sort_keys=True), c["kv_cache"].shape[1])
        if key not in cls.layers:
            cls.layers[key] = _build(hf_config, c["kv_cache"].shape[1], len(cls.layers))
        return cls.layers[key]

    @classmethod
    def _derived(cls, attention: Any, kv_b_weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """W_UK_T and W_UV as vLLM's process_weights_after_loading derives them from kv_b_weight, which
        the layer's kv_b_proj holds.

        Weight loaders can write through .data without incrementing the version counter. Refresh outside
        capture even for the same tensor. As with other graph inputs, keep weights fixed between the
        final warmup, capture and replay. Reject detectable changes at capture.
        """
        version = _version(kv_b_weight)
        if torch.cuda.is_current_stream_capturing():
            held = cls.derived.get(id(kv_b_weight))
            if held is None or held[0]() is not kv_b_weight or held[1] != version:
                raise RuntimeError("warm up the current kv_b_weight before graph capture")
            return held[2], held[3]
        attention.process_weights_after_loading()
        uk_t, uv = attention.W_UK_T.data.clone(), attention.W_UV.data.clone()
        for key in [key for key, (of, _, _, _) in cls.derived.items() if of() is None]:
            del cls.derived[key]
        cls.derived[id(kv_b_weight)] = (weakref.ref(kv_b_weight), version, uk_t, uv)
        return uk_t, uv

    @classmethod
    def _metadata(cls, built: _Built, c: dict[str, Any]) -> Any:
        """The layer's decode metadata, built by its backend's builder as vLLM's model runner builds it for
        a decode step of a token a request. Each step has a builder of its own: its metadata is views of
        the builder's buffers.

        Built again when a tensor's version counter has moved, and at each call
        outside a capture when a tensor is an inference tensor.
        """
        from vllm.config import set_current_vllm_config
        from vllm.v1.attention.backend import CommonAttentionMetadata

        tensors = [c[name] for name in STEP]
        versions = [_version(tensor) for tensor in tensors]
        capturing = torch.cuda.is_current_stream_capturing()
        held = cls.steps.get(id(c["block_table"]))
        reusable = None not in versions or capturing  # an inference tensor counts no writes
        if reusable and held is not None and held[1] is built:
            met = zip(held[0], tensors, strict=True)
            if all(of() is tensor for (of, _), tensor in met) and [v for _, v in held[0]] == versions:
                return held[2]
        if capturing:
            raise RuntimeError(
                "a step is met first, or written since its last call, inside a CUDA graph's capture:"
                " call the baseline with it once outside the capture first"
            )
        attention = built.attention.mla_attn.mla_attn
        rows = c["positions"].shape[0]
        table, seq_lens = c["block_table"], c["seq_lens"]
        starts = torch.arange(rows + 1, dtype=torch.int32)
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
        with HOST, set_current_vllm_config(built.config):
            builder = attention.get_attn_backend().get_builder_cls()(
                attention.get_kv_cache_config(built.config).spec,
                [attention.layer_name],
                built.config,
                table.device,
            )
            metadata = builder.build(0, common)
        for key in [key for key, (its, _, _) in cls.steps.items() if any(of() is None for of, _ in its)]:
            del cls.steps[key]
        cls.steps[id(table)] = (
            [(weakref.ref(tensor), version) for tensor, version in zip(tensors, versions, strict=True)],
            built,
            metadata,
        )
        return metadata


def _version(tensor: torch.Tensor) -> int | None:
    """The tensor's version counter, which an in-place write moves. None for an inference tensor, which
    has none.
    """
    return None if tensor.is_inference() else tensor._version


def _hf_config(c: dict[str, Any]) -> dict[str, Any]:
    """A config.json whose attention has the call's sizes, as far as vLLM reads it for
    DeepseekV2MLAAttention, of the model each rotary class comes from: DeepSeek-V2's, whose YaRN builds
    a DeepseekScalingRotaryEmbedding, and GLM-4.7-Flash's (glm4_moe_lite), whose default rope builds a
    RotaryEmbedding. DeepSeek-V2's config requires hidden_size to be a multiple of the heads, which
    GLM-4.7-Flash's 2048 and 20 are not.

    The positions are the call's table's: YaRN's table has original_max_position_embeddings times its
    factor, 4096 times 40 for DeepSeek-V2-Lite. The call's table replaces the one built.
    """
    heads = c["num_heads"]
    positions = c["cos_sin_cache"].shape[0]
    yarn_factor = 40
    if c["rotary_class"] == "DeepseekScalingRotaryEmbedding":
        model = {"architectures": ["DeepseekV2ForCausalLM"], "model_type": "deepseek_v2"}
        rope_parameters = {
            "rope_theta": 10000.0,
            "rope_type": "yarn",
            "factor": float(yarn_factor),
            "original_max_position_embeddings": positions // yarn_factor,
            "beta_fast": 32,
            "beta_slow": 1,
            "mscale": 0.707,
            "mscale_all_dim": 0.707,
        }
    else:
        model = {"architectures": ["Glm4MoeLiteForCausalLM"], "model_type": "glm4_moe_lite"}
        rope_parameters = {"rope_theta": 10000.0, "rope_type": "default"}
    q_norm = c["q_a_norm_weight"]
    return model | {
        "dtype": "bfloat16",
        "vocab_size": 1024,
        "num_hidden_layers": 1,
        "hidden_size": c["hidden_states"].shape[1],
        "intermediate_size": 1024,
        "moe_intermediate_size": 256,
        # the MLP's, which the attention does not read, but which DeepSeek-V2's config must name
        "n_routed_experts": 2,
        "n_shared_experts": 1,
        "num_experts_per_tok": 1,
        "first_k_dense_replace": 1,
        "num_attention_heads": heads,
        "num_key_value_heads": heads,
        "q_lora_rank": None if q_norm is None else q_norm.shape[0],
        "kv_lora_rank": c["kv_a_norm_weight"].shape[0],
        "qk_nope_head_dim": c["qk_nope_head_dim"],
        "qk_rope_head_dim": c["qk_rope_head_dim"],
        "v_head_dim": c["v_head_dim"],
        "rms_norm_eps": c["eps"],
        "max_position_embeddings": positions,
        "rope_parameters": rope_parameters,
    }


def _build(hf_config: dict[str, Any], block_slots: int, index: int) -> _Built:
    """vLLM's attention of hf_config, as a server of one GPU builds it, under its own prefix: vLLM keeps
    a layer by its prefix. GLM-4.7-Flash's is Glm4MoeLiteMLAAttention, DeepSeek-V2's DeepseekV2MLAAttention.
    Where there is no group, one of a single GPU is set up.
    """
    from vllm.config import (
        CacheConfig,
        ModelConfig,
        SchedulerConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.distributed import parallel_state
    from vllm.model_executor.models.deepseek_v2 import DeepseekV2MLAAttention
    from vllm.model_executor.models.glm4_moe_lite import Glm4MoeLiteMLAAttention
    from vllm.platforms import current_platform
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.worker import workspace

    device = torch.device("cuda", torch.cuda.current_device())
    with tempfile.TemporaryDirectory() as directory:
        (Path(directory) / "config.json").write_text(json.dumps(hf_config))
        model_config = ModelConfig(model=directory, max_model_len=MAX_MODEL_LEN)
    config = VllmConfig(
        model_config=model_config,
        cache_config=CacheConfig(block_size=block_slots),
        scheduler_config=SchedulerConfig(
            max_model_len=MAX_MODEL_LEN,
            is_encoder_decoder=False,
            max_num_batched_tokens=MAX_BATCHED_TOKENS,
            max_num_seqs=MAX_SEQS,
        ),
    )
    with HOST, set_current_vllm_config(config), set_default_torch_dtype(model_config.dtype):
        try:
            parallel_state.get_tp_group()
        except AssertionError:  # vLLM's way of telling there is no group
            handle, store = tempfile.mkstemp()  # the group's store: a file, for one process
            os.close(handle)
            parallel_state.init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method=f"file://{store}",
                local_rank=device.index,
                backend=current_platform.dist_backend,
            )
            parallel_state.initialize_model_parallel(1, 1)
        try:
            workspace.current_workspace_manager()
        except AssertionError:
            workspace.init_workspace_manager(device)
        text_config = model_config.hf_config
        layer_class = (
            Glm4MoeLiteMLAAttention if text_config.model_type == "glm4_moe_lite" else DeepseekV2MLAAttention
        )
        with device:
            attention = layer_class(
                vllm_config=config,
                config=text_config,
                hidden_size=text_config.hidden_size,
                num_heads=text_config.num_attention_heads,
                qk_nope_head_dim=text_config.qk_nope_head_dim,
                qk_rope_head_dim=text_config.qk_rope_head_dim,
                v_head_dim=text_config.v_head_dim,
                q_lora_rank=text_config.q_lora_rank,
                kv_lora_rank=text_config.kv_lora_rank,
                max_position_embeddings=text_config.max_position_embeddings,
                cache_config=config.cache_config,
                quant_config=None,
                prefix=f"aklr_baseline.layers.{index}.self_attn",
            )
    return _Built(attention=attention, config=config)
