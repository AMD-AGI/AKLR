# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's residual stream kept by rows on vLLM under TP8 with expert parallelism (CPU).

A small model written as vLLM 0.34.0 writes Muse Spark's (a gated attention with a row-parallel ``o_proj``, an MoE
between a replicated pooler and unpooler, norm-residual-norm boundaries, hidden states for a drafter) runs on eight
ranks at once, one thread a rank, with collectives that do what a TP group's do: an all-reduce or reduce-scatter
adds the eight ranks' tensors, an all-gather lays their rows side by side. The model's own forward on all the rows
is the reference; the route's forward must return the same on every rank.

The route checks itself against vLLM's stretches in vLLM's memory profile run (a forward without attention, at
start-up) and serves a row bucket only where every rank's check agreed. It keeps what it learned of a model on
the model: every test builds its own."""

import sys
import threading
import types
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.muse_spark import api

DECLARED = {declared.callee: declared.route for declared in hook.routes()}
FORWARD = DECLARED["vllm.models.muse_spark.amd.model.MuseSparkModel.forward"]
REDUCE = DECLARED[
    "vllm.model_executor.layers.fused_moe.runner.moe_runner.MoERunner._maybe_reduce_final_output"
]
TP, HIDDEN, POOLED, HEADS, HEAD, EXPERTS, LAYERS = 8, 32, 16, 2, 4, 16, 2
# the small model's stream is kept by rows from 16 rows; a step has at most 63 rows and vLLM's profile run 30
FIRST_ROWS, MAX_ROWS, PROFILE_ROWS = 16, 63, 30
NONE = {"reduce": 0, "scatter": 0, "rccl_scatter": 0, "gather": 0}
SWITCH, WEIGHTS_SWITCH = "AKLR_MUSE_ROW_STREAM", "AKLR_MUSE_ROW_WEIGHTS"
GIB = 1 << 30
WEIGHTS_RELOADING = DECLARED["vllm.v1.worker.gpu.model_runner.GPUModelRunner.reload_weights"]
WEIGHTS_REPLACED = DECLARED["vllm.v1.worker.gpu.model_runner.GPUModelRunner.reset_lora_state"]
WEIGHT_UPDATE_STARTED = DECLARED["vllm.v1.worker.gpu_worker.Worker._start_weight_update"]
WEIGHTS_ZEROED = DECLARED["vllm.v1.worker.gpu_worker.zero_weights"]
# the hidden states a drafter reads: the embeddings (every rank holds them whole) and the last layer's output
AUX = (0, LAYERS)
# gathers of a row-kept step: a layer's attention input, logits and pooled rows; the output; the last layer's state
GATHERS = 3 * LAYERS + 1 + 1
BF16, F32 = torch.bfloat16, torch.float32


class World:
    """Eight ranks in threads. ``exchange`` hands every rank the eight values of one collective call."""

    def __init__(self):
        self.local = threading.local()
        self.box = [None] * TP
        self.arrived = threading.Barrier(TP)
        self.taken = threading.Barrier(TP)
        self.calls = dict(NONE)
        self.reduce_cap_bytes = 1 << 40  # aiter's cap of an all-reduce and of a reduce-scatter
        self.cap_bytes = 1 << 40  # aiter's cap of an all-gather
        self.world_size = TP
        self.capturing = False
        self.attention = True  # False: vLLM's memory profile run, a forward without attention
        self.moe_layers = None  # the MoE layers' names where vLLM names them by their order in the forward
        self.reduced = False  # the MoE runner reduces its output itself
        self.spoil = None  # (rank, a collective's name): that rank gets a wrong result from it
        self.spoiled = lambda out: out.add_(1)  # what makes that result wrong
        self.without_aiter = None  # the rank whose TP communicator has no aiter collectives
        self.fused = True  # the attention applies QK-norm, RoPE and the KV insert itself
        self.pre_expert_norm = True  # the MoE normalizes the pooled rows
        self.expanded = True  # ... through the kernel that also expands them for the experts
        self.aux = AUX  # the layers whose hidden states a drafter reads
        self.exchanges = 0  # grouped sends and receives between every pair of ranks
        self.free_bytes = 100 * GIB  # device memory free on a rank
        self.kv_bytes = None  # the KV cache's size where the server fixes it (--kv-cache-memory-bytes)
        self.utilization = None  # --gpu-memory-utilization, where the server sets it
        self.disabled = False  # the TP communicator's grouped send and receive is not there
        self.one_product = (
            False  # o_proj rounds the ranks' sum once, as one product with the whole weight does
        )
        self.parameters = False  # the attention's weights are parameters, as a loaded model's
        self.wrong_rows = (
            None  # the rows a rank multiplies at which a GEMM by all the ranks' weights is wrong
        )
        self.models = {}

    @property
    def rank(self):
        return self.local.rank

    def exchange(self, value):
        self.box[self.rank] = value
        self.arrived.wait(timeout=60)
        values = list(self.box)
        self.taken.wait(timeout=60)
        return values

    def tally(self, name):
        if self.rank == 0:
            self.calls[name] += 1

    def run(self, fn):
        """``fn(rank)`` on every rank at once; their results, or the first error."""
        results, errors = [None] * TP, []

        def body(rank):
            self.local.rank = rank
            try:
                results[rank] = fn(rank)
            except BaseException as error:  # noqa: BLE001
                errors.append(error)
                self.arrived.abort()
                self.taken.abort()

        threads = [threading.Thread(target=body, args=(rank,)) for rank in range(TP)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=120)
        self.arrived.reset()
        self.taken.reset()
        if errors:
            raise next((e for e in errors if not isinstance(e, threading.BrokenBarrierError)), errors[0])
        return results


class TpGroup:
    """vLLM's TP group as the route reads it; its rank is the calling thread's."""

    cpu_group = "the TP group's CPU group"

    def __init__(self, world):
        self.world = world
        self.aiter_comm = SimpleNamespace(
            should_custom_ar=lambda x: x.nbytes <= world.reduce_cap_bytes,
            should_custom_rs=lambda x, dim: x.is_contiguous() and x.nbytes <= world.reduce_cap_bytes,
            custom_reduce_scatter=self.custom_reduce_scatter,
            should_custom_ag=lambda x: x.nbytes <= world.cap_bytes,
            custom_all_gather=self.all_gather,
            all_gather_unreg=self.all_gather,
        )

    @property
    def device_communicator(self):
        aiter_comm = None if self.world.rank == self.world.without_aiter else self.aiter_comm
        return SimpleNamespace(
            use_aiter_tp_all_gather=True,
            aiter_ar_comm=aiter_comm,
            pynccl_comm=SimpleNamespace(disabled=self.world.disabled),
            batch_isend_irecv=self.batch_isend_irecv,
        )

    @property
    def world_size(self):
        return self.world.world_size

    @property
    def rank_in_group(self):
        return self.world.rank

    def total(self, x):
        return sum(v.float() for v in self.world.exchange(x)).to(x.dtype)

    def spoiled(self, name, out):
        if self.world.spoil == (self.world.rank, name):
            out = self.world.spoiled(out)
        return out

    def all_reduce(self, x):
        self.world.tally("reduce")
        return self.total(x)

    def custom_reduce_scatter(self, x, out, dim=0):
        """aiter's: into ``out``, and it returns nothing."""
        assert x.nbytes <= self.world.reduce_cap_bytes
        out.copy_(self.reduce_scatter(x, dim, "scatter"))

    def reduce_scatter(self, x, dim=0, name="rccl_scatter"):
        """vLLM's own (RCCL), which the route never calls, and aiter's sum."""
        assert dim == 0 and x.shape[0] % TP == 0
        self.world.tally(name)
        per = x.shape[0] // TP
        return self.spoiled(
            "scatter", self.total(x)[self.world.rank * per : (self.world.rank + 1) * per].clone()
        )

    def all_gather(self, x, dim=0):
        self.world.tally("gather")
        return self.spoiled("gather", torch.cat(self.world.exchange(x), dim))

    def batch_isend_irecv(self, ops):
        """vLLM's grouped send and receive: every send of this rank reaches the peer's receive from it."""
        rank = self.world.rank
        sends = {op.group_peer: op.tensor for op in ops if op.op is torch.distributed.isend}
        receives = {op.group_peer: op.tensor for op in ops if op.op is torch.distributed.irecv}
        assert sorted(sends) == sorted(receives) == [peer for peer in range(TP) if peer != rank]
        assert all(t.is_contiguous() for t in (*sends.values(), *receives.values()))
        if rank == 0:
            self.world.exchanges += 1
        sent = self.world.exchange({peer: t.clone() for peer, t in sends.items()})
        for peer, into in receives.items():
            into.copy_(sent[peer][rank])
            if self.world.spoil == (rank, "exchange") and peer == (rank + 1) % TP:
                into.add_(1)


@dataclass
class MuseSparkResidualStream:
    stream: torch.Tensor
    branch: torch.Tensor
    post_norm: object
    connection: object


def rms(x):
    return x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-5)


class Norm:
    """A norm with a weight of its own: a row's output is made of that row only."""

    def __init__(self, seed, width=HIDDEN):
        self.weight = 1 + torch.randn(width, generator=torch.Generator().manual_seed(seed)) / 8
        self.has_weight = True
        self.variance_epsilon = 1e-5
        self.fused_gain_center = 0.0
        self.applies_weight_before_norm = False

    def __call__(self, x, out_dtype=None):
        return (rms(x) * self.weight).to(out_dtype or x.dtype)


def norm_then_gated_residual(x):
    return (x.connection.alpha * x.stream + x.connection.beta * x.post_norm(x.branch, out_dtype=F32)).to(F32)


def norm_residual_then_norm(x, pre_norm, *, out_dtype):
    stream = norm_then_gated_residual(x)
    return pre_norm(stream, out_dtype=out_dtype), stream


def rms_norm_gated(x, g, weight, bias, activation, eps):
    assert weight is None and bias is None and activation == "sigmoid"
    return (rms(x) * torch.sigmoid(g.float())).to(x.dtype)


def fused_rmsnorm_expand(x, weight, eps, gain_center, input_scale, repeats):
    # not what the norm alone gives: a step is vLLM's only where the route takes the branch vLLM takes
    return (rms(x) * weight * repeats).to(x.dtype)


def weight(shape, seed):
    return (torch.randn(shape, generator=torch.Generator().manual_seed(seed)) / shape[-1] ** 0.5).to(BF16)


def linear(x, w):
    # in fp64, so that a row's product does not depend on how many rows are multiplied with it
    return (x.double() @ w.double().T).to(BF16)


def gate(seed):
    return SimpleNamespace(
        alpha=torch.rand(HIDDEN, generator=torch.Generator().manual_seed(seed)),
        beta=torch.rand(HIDDEN, generator=torch.Generator().manual_seed(seed + 1)),
    )


class ReplicatedLinear:
    """vLLM's replicated pooler or unpooler: the whole projection of the rows it is given."""

    bias = None
    quant_method = "vLLM's torch linear method"

    def __init__(self, w):
        self.weight = w

    def __call__(self, x):
        return linear(x, self.weight), None


class UnquantizedLinearMethod:
    """vLLM's linear method of a layer that is not quantized: the GEMM of the rows by the layer's weight."""

    def __init__(self, world):
        self.world = world

    def apply(self, layer, x, bias):
        out = linear(x, layer.weight)
        if x.shape[0] == self.world.wrong_rows and not hasattr(layer, "quant_method"):
            out = out + 1  # a kernel that is wrong at these rows, and that only the wide GEMMs get
        return out


class QuantizedLinearMethod(UnquantizedLinearMethod):
    """A linear method whose layer's ``weight`` is not the matrix the rows are multiplied by."""


def attention_weight(w, world):
    return torch.nn.Parameter(w, requires_grad=False) if world.parameters else w


class MuseSparkQKVOGateParallelLinear:
    """vLLM's QKV projection with the output gate's columns: this rank's heads."""

    bias, gather_output = None, False

    def __init__(self, w, world):
        self.weight = attention_weight(w, world)
        self.quant_method = UnquantizedLinearMethod(world)

    def __call__(self, x):
        return self.quant_method.apply(self, x, None), None


class LinearWithLoRA:
    """vLLM's LoRA wrapper of a linear layer (``--enable-lora``): it holds the layer as ``base_layer``, shows
    its weight and bias, and has no ``quant_method``; its forward adds the request's adapter."""

    def __init__(self, base_layer):
        self.base_layer = base_layer

    @property
    def weight(self):
        return self.base_layer.weight

    @property
    def bias(self):
        return self.base_layer.bias

    def __call__(self, x):
        return self.base_layer(x)


class RowParallelLinear:
    """vLLM's ``o_proj``: this rank's partial, then the TP group's all-reduce."""

    input_is_parallel, reduce_results, tp_size, bias = True, True, TP, None

    def __init__(self, w, group):
        self.weight, self.group = attention_weight(w, group.world), group
        self.quant_method = UnquantizedLinearMethod(group.world)

    def __call__(self, x):
        if self.group.world.one_product:
            partials = self.group.world.exchange(x.double() @ self.weight.double().T)
            return sum(partials).to(BF16), None
        return self.group.all_reduce(self.quant_method.apply(self, x, None)), None


class MuseSparkAttention:
    """vLLM's attention as model.py writes it. A rank holds its own heads' QKV and ``o_proj``."""

    fuse_o_norm_gate = True
    num_heads, head_dim, rms_norm_eps = HEADS, HEAD, 1e-5

    def __init__(self, seed, own, group, fused):
        self.fused_qk_norm_rope_kv_insert = fused
        self.q_size = HEADS * HEAD
        self.qkv_proj = MuseSparkQKVOGateParallelLinear(
            weight((2 * self.q_size, HIDDEN), own + 1), group.world
        )
        self.pre_qkv_proj_norm = Norm(seed + 5)
        self.o_proj = RowParallelLinear(weight((HIDDEN, self.q_size), own + 2), group)

    def attn(self, q, k, v):
        # every row reads the rows up to it, as a causal attention does
        rows = torch.arange(1, q.shape[0] + 1, dtype=F32)[:, None]
        if self.fused_qk_norm_rope_kv_insert:
            # the keys and values are in the cache already: handing them over would write them twice
            assert k is None and v is None
            return (q.float().cumsum(0) / rows).to(BF16)
        return ((q.float() + 2 * k.float() + 3 * v.float()).cumsum(0) / rows).to(BF16)

    def _qk_norm_rope_kv_insert(self, qkv, positions):
        q, og = qkv.split([self.q_size, self.q_size], dim=-1)
        if self.fused_qk_norm_rope_kv_insert:
            return q, None, None, og
        return q, q.roll(1, -1), q.roll(2, -1), og

    def __call__(self, positions, hidden_states):
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v, og = self._qk_norm_rope_kv_insert(qkv, positions)
        if self.fused_qk_norm_rope_kv_insert:
            return self.back(self.attn(q, None, None), og)
        return self.back(self.attn(q, k, v), og)

    def back(self, attn_output, og):
        attn_output = attn_output.reshape(-1, self.num_heads, self.head_dim)
        og = og.reshape(-1, self.num_heads, self.head_dim)
        attn_output = rms_norm_gated(attn_output, og, None, None, "sigmoid", eps=self.rms_norm_eps)
        output, _ = self.o_proj(attn_output.view(-1, self.num_heads * self.head_dim))
        return output


class MuseMoERunner:
    """vLLM's Muse Spark MoE runner as the routes read it: a rank's experts compute the routes they own of every
    row, and the runner's final reduce (the route's callee) all-reduces the partials."""

    def __init__(self, seed, rank, group, reduced):
        self.moe_config = SimpleNamespace(
            is_sequence_parallel=False, skip_final_all_reduce=False, tp_size=1, ep_size=TP
        )
        self.experts, self.rank, self.group, self.reduced = (
            weight((POOLED, POOLED), seed),
            rank,
            group,
            reduced,
        )
        self.expert_map_manager = SimpleNamespace(max_num_batched_tokens=MAX_ROWS)

    @property
    def _fused_output_is_reduced(self):
        return self.reduced

    def __call__(self, hidden_states, router_logits):
        mine = (router_logits.topk(4, dim=-1).indices % TP == self.rank).sum(-1, keepdim=True)
        partial = (linear(hidden_states, self.experts).float() * mine).to(BF16)
        if self.reduced:
            partial = self.group.all_reduce(
                partial
            )  # reduced before the final reduce, which then has nothing to do
        left = REDUCE(self, partial, None, None)
        if not isinstance(left, FallbackReason):
            return left
        return partial if self.reduced else self.group.all_reduce(partial)


class MuseSparkMoE:
    """vLLM's MoE as model.py writes it: the router, the pooler and the unpooler are the same on every rank."""

    is_sequence_parallel = False
    ep_size, top_k = TP, 4

    def __init__(self, seed, own, rank, group, world):
        self.router = weight((EXPERTS, HIDDEN), seed + 4)
        self.pooler = ReplicatedLinear(weight((POOLED, HIDDEN), seed + 13))
        self.unpooler = ReplicatedLinear(weight((HIDDEN, POOLED), seed + 14))
        self.pre_expert_norm = Norm(seed + 15, POOLED) if world.pre_expert_norm else None
        self._experts_take_expanded_input = world.expanded
        self.experts = MuseMoERunner(own + 3, rank, group, world.reduced)

    def _router_logits(self, x):
        return (x.double() @ self.router.double().T).float()

    def _pool(self, x):
        norm, pooled = self.pre_expert_norm, self.pooler(x)[0]
        if norm is None:
            return pooled
        if self._experts_take_expanded_input:
            return fused_rmsnorm_expand(pooled, norm.weight, 1e-5, 0.0, False, self.top_k)
        return norm(pooled)

    def __call__(self, x):
        logits = self._router_logits(x)
        out, _ = self.unpooler(self.experts(hidden_states=self._pool(x), router_logits=logits))
        return out


class MuseSparkDecoderLayer:
    """vLLM's decoder layer as model.py writes it."""

    is_moe_layer = True
    hidden_size = HIDDEN
    residual_dtype, default_dtype = F32, BF16

    def __init__(self, index, rank, group, world):
        seed = 1000 * (index + 1)
        own = seed + 100 * (rank + 1)
        self.self_attn = MuseSparkAttention(seed, own, group, world.fused)
        self.feed_forward = MuseSparkMoE(seed, own, rank, group, world)
        self.post_attn_norm, self.add_attn, self.pre_ffn_norm = Norm(seed + 6), gate(seed + 7), Norm(seed + 9)
        self.post_ffn_norm, self.add_ffn = Norm(seed + 10), gate(seed + 11)

    def __call__(self, positions, x):
        if isinstance(x, torch.Tensor):
            stream = x
            attn_input = self.self_attn.pre_qkv_proj_norm(stream, out_dtype=BF16)
        else:
            attn_input, stream = norm_residual_then_norm(x, self.self_attn.pre_qkv_proj_norm, out_dtype=BF16)
        attn_out = self.self_attn(positions=positions, hidden_states=attn_input)
        ffn_in, stream = norm_residual_then_norm(
            MuseSparkResidualStream(stream, attn_out, self.post_attn_norm, self.add_attn),
            self.pre_ffn_norm,
            out_dtype=BF16,
        )
        return MuseSparkResidualStream(stream, self.feed_forward(ffn_in), self.post_ffn_norm, self.add_ffn)


class MuseSparkModel:
    """vLLM's text model as the route reads it, with vLLM's own forward (``reference``)."""

    mono = None
    fuse_across_layers = True
    residual_dtype, default_dtype = F32, BF16
    start_layer, end_layer = 0, LAYERS

    def __init__(self, rank, group, world):
        self.aux_hidden_state_layers = world.aux
        self.layers = [MuseSparkDecoderLayer(index, rank, group, world) for index in range(LAYERS)]
        self.norm = Norm(77)
        self.table = torch.randn(64, HIDDEN, generator=torch.Generator().manual_seed(5))

    def embed_input_ids(self, input_ids):
        return rms(self.table[input_ids])

    def modules(self):
        return [self]

    def _maybe_add_hidden_state(self, aux, index, hidden_states, residual):
        if index in self.aux_hidden_state_layers:
            aux.append(hidden_states)
        return aux

    def reference(self, input_ids, positions):
        x = self.embed_input_ids(input_ids).to(F32)
        aux = []
        self._maybe_add_hidden_state(aux, self.start_layer, x, None)
        for index, layer in enumerate(self.layers):
            x = layer(positions, x)
            if index + 1 in self.aux_hidden_state_layers:
                aux.append(norm_then_gated_residual(x))
        output, _ = norm_residual_then_norm(x, self.norm, out_dtype=BF16)
        return (output, aux) if aux else output


@pytest.fixture
def world(monkeypatch):
    """Eight ranks, with vLLM's functions, its TP group and aiter's GEMM as the route reaches them."""
    world = World()
    group = TpGroup(world)
    distributed = types.ModuleType("vllm.distributed")
    distributed.get_tp_group = lambda: group
    distributed.tensor_model_parallel_all_reduce = group.all_reduce
    model = types.ModuleType("vllm.models.muse_spark.amd.model")
    model.norm_residual_then_norm = norm_residual_then_norm
    model.norm_then_gated_residual = norm_then_gated_residual
    model.rms_norm_gated = rms_norm_gated
    model.fused_rmsnorm_expand = fused_rmsnorm_expand
    model.MuseSparkResidualStream = MuseSparkResidualStream
    forward_context = types.ModuleType("vllm.forward_context")
    forward_context.get_forward_context = lambda: SimpleNamespace(
        attn_metadata={"layers": "attention metadata"} if world.attention else None,
        all_moe_layers=world.moe_layers,
    )
    config = types.ModuleType("vllm.config")
    config.get_current_vllm_config_or_none = lambda: SimpleNamespace(
        cache_config=SimpleNamespace(
            kv_cache_memory_bytes=world.kv_bytes,
            gpu_memory_utilization=world.utilization,
            resolved_gpu_memory_utilization=world.utilization or 0.92,
        )
    )
    aiter, tuned_gemm = types.ModuleType("aiter"), types.ModuleType("aiter.tuned_gemm")
    aiter.__path__ = []
    tuned_gemm.gemm_a16w16 = lambda a, b, bias: linear(a, b)
    for name, module in (
        ("vllm", types.ModuleType("vllm")),
        ("vllm.distributed", distributed),
        ("vllm.config", config),
        ("vllm.forward_context", forward_context),
        ("vllm.models.muse_spark.amd.model", model),
        ("aiter", aiter),
        ("aiter.tuned_gemm", tuned_gemm),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: world.capturing)
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda device=None: (world.free_bytes, 2 * world.free_bytes)
    )
    # the ranks' verdicts over the TP group's CPU group
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: TP)
    monkeypatch.setattr(
        torch.distributed,
        "all_gather_object",
        lambda out, value, group=None: out.__setitem__(slice(None), world.exchange(value)),
    )
    monkeypatch.setitem(api.ROW_STREAM_ROWS, HIDDEN, FIRST_ROWS)
    # without the other ranks' attention weights, which have their own tests below
    monkeypatch.setenv(WEIGHTS_SWITCH, "0")
    env.reset_cache()
    # vLLM's own projection of the pooler and the unpooler, which the route of it saved
    monkeypatch.setattr(
        api, "original", lambda route: lambda method, layer, x, bias=None: linear(x, layer.weight)
    )

    def model(rank):
        if rank not in world.models:
            world.models[rank] = MuseSparkModel(rank, group, world)
        return world.models[rank]

    world.model = model
    # eight ranks in threads, each a few small products between two collectives: one thread a rank, and a rank
    # that a collective released does not wait long for the interpreter
    threads, interval = torch.get_num_threads(), sys.getswitchinterval()
    torch.set_num_threads(1)
    sys.setswitchinterval(1e-4)
    yield world
    torch.set_num_threads(threads)
    sys.setswitchinterval(interval)


def profile(world, n=PROFILE_ROWS):
    """vLLM's memory profile run on every rank: a forward of ``n`` rows without attention. The route checks its row
    buckets there and leaves the forward to vLLM."""
    ids, positions = torch.arange(n) % 61, torch.arange(n)
    world.attention = False
    out = world.run(lambda rank: FORWARD(world.model(rank), ids, positions, None, None))
    world.attention = True
    assert all(isinstance(o, FallbackReason) for o in out)
    checked = dict(world.calls)
    world.calls.update(NONE)
    return checked


def step(world, n, served=True, embeds=False):
    """One step of ``n`` rows on every rank: the route's result against vLLM's forward. The collectives the
    route's own forward made are left in ``world.calls``. ``embeds``: the step is given its rows' embeddings
    instead of their ids."""
    ids = torch.arange(n) % 61
    positions = torch.arange(n)
    theirs = world.run(lambda rank: world.model(rank).reference(ids, positions))
    world.calls.update(NONE)
    world.exchanges = 0

    def forward(rank):
        model = world.model(rank)
        if embeds:
            return FORWARD(model, None, positions, None, model.embed_input_ids(ids))
        return FORWARD(model, ids, positions, None, None)

    ours = world.run(forward)
    for rank in range(TP):
        if not served:
            assert isinstance(ours[rank], FallbackReason)
        elif world.aux:
            assert torch.equal(theirs[rank][0], theirs[0][0])
            assert torch.equal(ours[rank][0], theirs[rank][0])
            assert len(ours[rank][1]) == len(theirs[rank][1]) == len(world.aux)
            for a, b in zip(ours[rank][1], theirs[rank][1]):
                assert a.dtype == b.dtype and torch.equal(a, b)
        else:
            # without hidden states for a drafter the step is its output alone
            assert torch.equal(theirs[rank], theirs[0])
            assert torch.equal(ours[rank], theirs[rank])
    return ours


@pytest.mark.parametrize("n", [16, 31, 32, 48, 21, 37, 63])
def test_the_stream_kept_by_rows_is_vllms_forward_on_every_rank(world, n):
    """Rows that divide by the ranks and rows that do not: the last rank's rows are zero-padded."""
    profile(world)
    step(world, n)
    # by rows: two reduce-scatters a layer and no all-reduce; all-gathers of the attention's input, the logits and
    # the pooled rows of each layer, of the output and of the hidden state after the last layer
    assert world.calls == {"reduce": 0, "scatter": 2 * LAYERS, "rccl_scatter": 0, "gather": GATHERS}


@pytest.mark.parametrize(("n", "scatters"), [(32, 2 + 1), (63, 4 + 2)])
def test_a_partial_past_aiters_cap_is_scattered_in_the_fewest_blocks_of_its_columns_aiter_takes(
    world, n, scatters
):
    """aiter's reduce-scatter takes the MoE's partial of 32 rows (16 columns) at most. The attention's (32 columns)
    is two reduce-scatters of 16 columns, as at 8192 rows, where vLLM all-reduces it through RCCL; at 63 rows
    (64 with the padding) the attention's is four and the MoE's two. RCCL's reduce-scatter is not called."""
    world.reduce_cap_bytes = 32 * POOLED * 2
    checked = profile(world)
    # the check's reference for a partial past the cap is the float32 sum, all-reduced
    assert checked["reduce"] == 4 * 2 * LAYERS
    assert checked["rccl_scatter"] == 0
    step(world, n)
    assert world.calls == {"reduce": 0, "scatter": scatters * LAYERS, "rccl_scatter": 0, "gather": GATHERS}


def test_a_bucket_whose_partials_aiter_takes_in_no_split_is_vllms_forward(world):
    """aiter's reduce-scatter takes 32 rows of 8 columns at most, and a block is 8 columns or more: the 16 to 31
    rows are kept by rows; a partial of 63 rows (64 with the padding) has no split, and the 32 to 63 rows stay on
    vLLM's forward, 32 rows too. The ranks agree on that before the bucket's first collective."""
    world.reduce_cap_bytes = 32 * 8 * 2
    profile(world)
    step(world, 31)
    assert world.calls == {"reduce": 0, "scatter": (4 + 2) * LAYERS, "rccl_scatter": 0, "gather": GATHERS}
    step(world, 32, served=False)
    assert world.calls == NONE


@pytest.mark.parametrize("case", ["no_reduce_scatter", "one_rank_without_aiter"])
def test_where_a_rank_cannot_keep_rows_no_rank_enters_a_collective_of_the_check(world, case):
    """aiter's reduce-scatter takes nothing (RCCL's is not used in its place), or one rank's TP communicator has
    no aiter collectives: that rank says so first, and every rank leaves the bucket to vLLM's forward."""
    if case == "no_reduce_scatter":
        world.reduce_cap_bytes = 0
    else:
        world.without_aiter = 5
    assert profile(world) == NONE
    step(world, 32, served=False)
    assert world.calls == NONE


@pytest.mark.parametrize("wrapped", ["pooler", "unpooler", "qkv_proj", "o_proj"])
def test_a_model_with_a_lora_wrapped_projection_is_vllms_forward(world, wrapped):
    """``--enable-lora`` with the projection among the target modules: vLLM serves it with the wrapper's forward,
    which adds the adapter; the row-kept layer would multiply by the base weight alone."""

    def wrap(rank):
        for layer in world.model(rank).layers:
            holder = layer.self_attn if wrapped in ("qkv_proj", "o_proj") else layer.feed_forward
            setattr(holder, wrapped, LinearWithLoRA(getattr(holder, wrapped)))

    world.run(wrap)
    assert profile(world) == NONE
    step(world, 32, served=False)
    assert world.calls == NONE


@pytest.mark.parametrize(
    "case", ["attention_takes_qkv", "no_pre_expert_norm", "norm_without_expand", "embeddings", "no_drafter"]
)
def test_the_other_branches_of_vllms_layer_are_kept_by_rows_as_vllm_runs_them(world, case):
    """An attention that is handed the keys and values (no fused QK-norm, RoPE and KV insert): it gets
    ``(q, k, v)`` in that order. An MoE without a pre-expert norm, and one whose norm is not the expanding kernel.
    A step given its rows' embeddings. A model no drafter reads hidden states of, whose step is its output alone."""
    world.fused = case != "attention_takes_qkv"
    world.pre_expert_norm = case != "no_pre_expert_norm"
    world.expanded = case != "norm_without_expand"
    world.aux = () if case == "no_drafter" else AUX
    profile(world)
    step(world, 37, embeds=case == "embeddings")
    assert world.calls == {
        "reduce": 0,
        "scatter": 2 * LAYERS,
        "rccl_scatter": 0,
        "gather": GATHERS - (case == "no_drafter"),
    }


def test_the_profile_run_checks_every_row_bucket_up_to_the_most_rows_a_step_has(world):
    """Steps of at most 63 rows: the buckets of 16 to 31 and of 32 to 63 rows, each at its first row count and at
    13 rows more, every stretch both ways (vLLM's two all-reduces a layer beside the row-kept collectives)."""
    checked = profile(world)
    assert checked["reduce"] == 4 * 2 * LAYERS
    assert checked["scatter"] > 0 and checked["gather"] > 0
    assert profile(world) == NONE  # once a model
    step(world, 16)
    step(world, 63)
    step(world, 64, served=False)  # more rows than a step has
    assert world.calls == NONE


def test_where_vllm_names_the_moe_layers_by_their_order_the_check_does_not_run(world):
    """The check passes over the layers several times; vLLM's fast MoE cold start counts the MoE calls of a
    forward to name the layers."""
    world.moe_layers = ["layers.0.feed_forward.experts"]
    assert profile(world) == NONE
    step(world, 32, served=False)


def test_without_the_profile_run_no_step_is_kept_by_rows(world):
    step(world, 32, served=False)
    assert world.calls == NONE


@pytest.mark.parametrize("name", ["scatter", "gather"])
def test_where_one_ranks_rows_differ_from_vllms_the_buckets_stay_on_vllms_forward_on_every_rank(world, name):
    world.spoil = (3, name)
    profile(world)
    world.spoil = None
    for n in (16, 32):
        step(world, n, served=False)
        assert world.calls == NONE


@pytest.mark.parametrize(
    "case",
    ["below", "switch", "capture", "tp4", "another_model", "monokernel", "pipeline", "sequence_parallel",
     "another_hidden_size", "intermediate"],
)  # fmt: skip
def test_what_is_not_the_served_step_is_vllms_forward(world, monkeypatch, case):
    n, intermediate = 32, None
    if case == "switch":
        monkeypatch.setenv(SWITCH, "0")
        env.reset_cache()
    elif case == "tp4":
        world.world_size = 4
    elif case == "another_hidden_size":
        monkeypatch.delitem(api.ROW_STREAM_ROWS, HIDDEN)
    elif case == "intermediate":
        intermediate = object()
    ids, positions = torch.arange(PROFILE_ROWS) % 61, torch.arange(PROFILE_ROWS)

    def change(rank):
        # what vLLM decides before its first forward
        model = world.model(rank)
        if case == "monokernel":
            model.mono = object()
        elif case == "pipeline":
            model.fuse_across_layers = False
        elif case == "sequence_parallel":
            model.layers[1].feed_forward.is_sequence_parallel = True

    def call(rank):
        model = world.model(rank)
        if case == "another_model":
            model = SimpleNamespace(layers=model.layers, mono=None, fuse_across_layers=True)
        return FORWARD(model, ids, positions, intermediate, None)

    world.run(change)
    world.attention = False
    assert all(isinstance(out, FallbackReason) for out in world.run(call))  # the profile run
    world.attention = True
    world.calls.update(NONE)
    if case == "below":
        n = FIRST_ROWS - 1
    elif case == "capture":
        world.capturing = True
    ids, positions = torch.arange(n) % 61, torch.arange(n)
    assert all(isinstance(out, FallbackReason) for out in world.run(call))
    assert world.calls == NONE


def test_the_switch_takes_only_its_documented_values(world, monkeypatch):
    monkeypatch.setenv(SWITCH, "on")
    env.reset_cache()
    with pytest.raises(ValueError, match=SWITCH):
        world.run(lambda rank: FORWARD(world.model(rank), torch.arange(32), torch.arange(32), None, None))


def test_a_runner_that_reduced_its_output_itself_is_taken_as_the_sum(world):
    """A runner whose output is already the ranks' sum (reduced before its final reduce): the layer takes this
    rank's rows of it instead of a reduce-scatter."""
    world.reduced = True
    profile(world)
    step(world, 32)
    assert world.calls["scatter"] == LAYERS  # the attention's only
    assert world.calls["reduce"] == LAYERS  # the runner's own


def test_rows_past_aiters_all_gather_cap_go_through_vllms_all_gather(world):
    world.cap_bytes = 0
    profile(world)
    step(world, 32)


def test_outside_a_row_kept_layer_the_runners_final_reduce_is_vllms(world):
    """The runner's reduce is left out only while a row-kept layer's experts run on that runner: vLLM's own
    forward all-reduces."""
    profile(world)
    ids, positions = torch.arange(32) % 61, torch.arange(32)
    world.run(lambda rank: world.model(rank).reference(ids, positions))
    assert world.calls == {**NONE, "reduce": 2 * LAYERS}


def verifying(world, monkeypatch):
    """AKLR_MUSE_ROW_STREAM=verify from here on, with vLLM's forward as the route of it saved it."""
    monkeypatch.setenv(SWITCH, "verify")
    env.reset_cache()
    projection = api.original(None)
    monkeypatch.setattr(
        api,
        "original",
        lambda route: (
            (lambda model, ids, positions, *rest: model.reference(ids, positions))
            if route is FORWARD
            else projection
        ),
    )


def verify_lines(caplog):
    return [r.getMessage() for r in caplog.records if "row stream verify" in r.getMessage()]


@pytest.mark.parametrize("drafter", [True, False], ids=["drafter", "no_drafter"])
def test_under_verify_a_served_step_returns_vllms_forward_and_says_how_far_the_rows_are(
    world, monkeypatch, caplog, drafter
):
    """AKLR_MUSE_ROW_STREAM=verify, for validating a change: the step is computed by rows and by vLLM's forward,
    returns vLLM's, and logs the distance; with hidden states for a drafter, theirs too."""
    world.aux = AUX if drafter else ()
    profile(world)
    verifying(world, monkeypatch)
    ids, positions = torch.arange(32) % 61, torch.arange(32)
    theirs = world.run(lambda rank: world.model(rank).reference(ids, positions))
    world.calls.update(NONE)
    with caplog.at_level("WARNING"):
        ours = world.run(lambda rank: FORWARD(world.model(rank), ids, positions, None, None))
    for rank in range(TP):
        if drafter:
            assert torch.equal(ours[rank][0], theirs[rank][0])
            assert all(torch.equal(a, b) for a, b in zip(ours[rank][1], theirs[rank][1], strict=True))
        else:
            assert torch.equal(ours[rank], theirs[rank])
    # both forms ran: the row-kept collectives and vLLM's two all-reduces a layer
    assert world.calls == {
        "reduce": 2 * LAYERS,
        "scatter": 2 * LAYERS,
        "rccl_scatter": 0,
        "gather": GATHERS - (not drafter),
    }
    lines = verify_lines(caplog)
    assert len(lines) == TP
    assert all("32 rows; output rel. L2 0.000e+00, rows outside the bound 0/32" in line for line in lines)
    if drafter:
        # of each hidden state for the drafter every eighth row is compared
        assert all("drafter rel. L2 0.000e+00, rows outside the bound 0/4, rel. L2" in line for line in lines)
    else:
        assert all(line.endswith("hidden states for the drafter none") for line in lines)


def test_under_verify_a_model_logs_its_first_served_steps_only(world, monkeypatch, caplog):
    profile(world)
    verifying(world, monkeypatch)
    ids, positions = torch.arange(16) % 61, torch.arange(16)
    with caplog.at_level("WARNING"):
        for _ in range(18):
            world.run(lambda rank: FORWARD(world.model(rank), ids, positions, None, None))
    assert len(verify_lines(caplog)) == 16 * TP


@pytest.mark.parametrize(
    ("spoiled", "said"),
    [
        (lambda out: out.zero_(), "output rel. L2 1.000e+00, rows outside the bound 32/32;"),
        (
            lambda out: out.fill_(float("inf")),
            "output rel. L2 0.000e+00, rows outside the bound 32/32 (32 with values that are not finite);",
        ),
    ],
    ids=["zeros", "not_finite"],
)
def test_under_verify_the_distance_of_values_whose_squares_overflow_float32_is_still_a_distance(
    world, monkeypatch, caplog, spoiled, said
):
    """An output of 2e19 on every row (finite in bf16; its square is past float32): a rank whose row-kept output
    is all zeros, or not finite, is told so, not "nan" and no row outside the bound."""

    def scale(rank):
        world.model(rank).norm.weight *= 2e19

    world.run(scale)
    profile(world)
    verifying(world, monkeypatch)
    ids, positions = torch.arange(32) % 61, torch.arange(32)
    world.spoil, world.spoiled = (3, "gather"), lambda out: spoiled(out) if out.abs().max() > 1e18 else out
    with caplog.at_level("WARNING"):
        world.run(lambda rank: FORWARD(world.model(rank), ids, positions, None, None))
    lines = verify_lines(caplog)
    assert sum(said in line for line in lines) == 1
    assert sum("output rel. L2 0.000e+00, rows outside the bound 0/32;" in line for line in lines) == TP - 1


@pytest.mark.parametrize(
    "spoiled", [lambda out: out.zero_(), lambda out: out.neg_()], ids=["zeros", "negated"]
)
def test_the_check_tells_wrong_rows_from_vllms_where_the_squares_of_vllms_overflow_float32(world, spoiled):
    """A layer's input norm of 2e19 on every row (finite in bf16; a row's mean square is past float32): one rank
    gathers zeros, or the rows negated, in their place, and no bucket is kept by rows."""

    def scale(rank):
        world.model(rank).layers[0].self_attn.pre_qkv_proj_norm.weight *= 2e19

    world.run(scale)
    world.spoil, world.spoiled = (3, "gather"), lambda out: spoiled(out) if out.abs().max() > 1e18 else out
    profile(world)
    world.spoil = None
    ids, positions = torch.arange(32) % 61, torch.arange(32)
    out = world.run(lambda rank: FORWARD(world.model(rank), ids, positions, None, None))
    assert all(isinstance(o, FallbackReason) for o in out)
    assert world.calls == NONE


@pytest.fixture
def weights(world, monkeypatch):
    """As a server starts: every rank holds every rank's QKV and ``o_proj`` weights."""
    monkeypatch.delenv(WEIGHTS_SWITCH)
    env.reset_cache()
    monkeypatch.setitem(api.ROW_WEIGHTS_ROWS, HIDDEN, FIRST_ROWS)
    return world


def profile_without_weights(world):
    """The profile run of a server started with AKLR_MUSE_ROW_WEIGHTS=0."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(WEIGHTS_SWITCH, "0")
        env.reset_cache()
        checked = profile(world)
    env.reset_cache()
    return checked


def whole_step(world, n, **how):
    """A step against vLLM's forward with ``o_proj`` as one product: the ranks' partials summed, then rounded
    (vLLM rounds each rank's partial first; the start-up check allows for those roundings)."""
    world.one_product = True
    try:
        return step(world, n, **how)
    finally:
        world.one_product = False


# with the weights: no all-gather of a layer's attention input, and no reduce-scatter of its partial
WITH_WEIGHTS = {"reduce": 0, "scatter": LAYERS, "rccl_scatter": 0, "gather": GATHERS - LAYERS}
WITHOUT_WEIGHTS = {"reduce": 0, "scatter": 2 * LAYERS, "rccl_scatter": 0, "gather": GATHERS}


@pytest.mark.parametrize("n", [16, 37, 63])
def test_with_every_ranks_weights_the_attention_exchanges_only_what_each_rank_needs(weights, n):
    """A rank projects its rows for every rank's heads and multiplies its rows of every rank's gated output by
    the whole ``o_proj``: two all-to-alls a layer in place of the all-gather of the attention's input and the
    reduce-scatter of its partial."""
    profile(weights)
    whole_step(weights, n)
    assert weights.exchanges == 2 * LAYERS
    assert weights.calls == WITH_WEIGHTS


def test_with_the_weights_an_attention_that_takes_the_keys_and_values_gets_them_in_order(weights):
    """No fused QK-norm, RoPE and KV insert: the attention is handed ``(q, k, v)``, made of the exchanged QKV."""
    weights.fused = False
    profile(weights)
    whole_step(weights, 37)
    assert weights.exchanges == 2 * LAYERS
    assert weights.calls == WITH_WEIGHTS


def test_below_the_rows_the_weights_are_for_the_attention_keeps_its_all_gather_and_reduce_scatter(
    weights, monkeypatch
):
    """The exchanges are for the steps of ROW_WEIGHTS_ROWS' rows or more, inside a row bucket here (32 to 63 rows,
    from 40): a step below keeps the stream by rows as without the weights, and the start-up check runs the
    stretches with the weights from that row count only."""
    profile(weights)
    everywhere = weights.exchanges
    weights.models.clear()
    weights.exchanges = 0
    monkeypatch.setitem(api.ROW_WEIGHTS_ROWS, HIDDEN, 40)
    profile(weights)
    assert 0 < weights.exchanges < everywhere
    for n, with_weights in ((16, False), (39, False), (40, True), (63, True)):
        (whole_step if with_weights else step)(weights, n)
        assert weights.exchanges == (2 * LAYERS if with_weights else 0)
        assert weights.calls == (WITH_WEIGHTS if with_weights else WITHOUT_WEIGHTS)


def test_where_no_step_has_the_rows_the_weights_are_for_they_are_not_gathered(weights, monkeypatch):
    """A model without an entry in ROW_WEIGHTS_ROWS, or one whose steps never have that many rows: no copies, no
    exchange, the stream kept by rows as without the weights."""
    without = profile_without_weights(weights)
    for rows in (MAX_ROWS + 1, None):
        weights.models.clear()
        if rows is None:
            monkeypatch.delitem(api.ROW_WEIGHTS_ROWS, HIDDEN)
        else:
            monkeypatch.setitem(api.ROW_WEIGHTS_ROWS, HIDDEN, rows)
        assert profile(weights) == without
        step(weights, 63)
        assert weights.exchanges == 0
        weights.calls.update(NONE)


def test_the_weights_are_gathered_once_in_the_profile_run(weights):
    """Each layer's QKV weights (the ranks' rows one after the other) and ``o_proj`` weights (the ranks' columns
    side by side), beside the checks of every bucket; the plain row-kept check runs as without them."""
    with_weights = profile(weights)
    assert profile(weights) == NONE
    weights.models.clear()
    weights.exchanges = 0
    without = profile_without_weights(weights)
    assert weights.exchanges == 0
    assert with_weights["gather"] == without["gather"] + 2 * LAYERS
    assert with_weights["scatter"] == without["scatter"]


def test_a_bucket_is_checked_with_the_weights_up_to_the_most_rows_a_rank_multiplies(weights, caplog):
    """The GEMMs by all the ranks' weights get a kernel by the rows a rank multiplies. One that is wrong at 8 rows
    a rank only, which of the 32 to 63 rows is the last row count's alone (64 with the padding): the bucket keeps
    the attention's all-gather and reduce-scatter, and the 16 to 31 rows, where no rank multiplies 8 rows,
    exchange with the weights."""
    weights.wrong_rows = 8
    with caplog.at_level("WARNING"):
        profile(weights)
    weights.wrong_rows = None
    assert any("at 63 rows" in r.getMessage() for r in caplog.records)
    step(weights, 32)
    assert weights.exchanges == 0
    assert weights.calls == WITHOUT_WEIGHTS
    whole_step(weights, 31)
    assert weights.exchanges == 2 * LAYERS


@pytest.mark.parametrize(
    "spoiled",
    ["exchange", "memory", "low_utilization", "kv_cache", "bias", "quant_method", "no_send_and_receive"],
)
def test_where_the_weights_cannot_be_used_the_attention_keeps_its_all_gather_and_reduce_scatter(
    weights, spoiled
):
    """A rank whose exchange brings another rank's block wrong, a rank without the memory for the copies, a
    server whose ``--gpu-memory-utilization`` leaves the KV cache less than three times the copies though the
    device has the memory free (the device's total is twice its free memory here), a server that fixed its KV
    cache at most of the free memory, a projection that is more than a weight, one whose linear method is not
    vLLM's unquantized one (its weight is not the matrix), a TP communicator without the grouped send and
    receive: every rank keeps the stream by rows as without the weights, and that is vLLM's forward bit for bit."""
    if spoiled == "exchange":
        weights.spoil = (5, "exchange")
    elif spoiled == "memory":
        weights.free_bytes = 1 << 10
    elif spoiled == "low_utilization":
        weights.utilization = 0.5 + 1e-9
    elif spoiled == "kv_cache":
        weights.kv_bytes = weights.free_bytes - (1 << 10)
    elif spoiled == "no_send_and_receive":
        weights.disabled = True
    elif spoiled == "quant_method":
        weights.run(
            lambda rank: setattr(
                weights.model(rank).layers[1].self_attn.o_proj, "quant_method", QuantizedLinearMethod(weights)
            )
        )
    else:
        weights.run(
            lambda rank: setattr(weights.model(rank).layers[1].self_attn.qkv_proj, "bias", torch.ones(1))
        )
    profile(weights)
    weights.spoil = None
    step(weights, 32)
    assert weights.exchanges == 0
    assert weights.calls == WITHOUT_WEIGHTS


@pytest.mark.parametrize("event", ["reload_started", "reload", "weight_transfer", "zeroed"])
def test_when_vllm_replaces_the_weights_in_place_the_copies_are_dropped(weights, caplog, event):
    """vLLM's reload and weight transfer write a parameter's memory in place through ``.data``: the tensor, its
    memory and its version stay what they were. vLLM tells every worker (the start of a reload, the reset after a
    reload or a finished transfer, the start of a transfer, the zeroing of the weights), the copies are dropped there on every rank, and
    the next step keeps the stream by rows on the model's own weights: vLLM's forward with the new weights, bit
    for bit."""
    weights.parameters = True
    profile(weights)
    whole_step(weights, 32)
    assert weights.exchanges == 2 * LAYERS

    def replaced(rank):
        model = weights.model(rank)
        # vLLM's model, which holds the text model, and its runner and worker as the routes read them
        whole = SimpleNamespace(modules=lambda: ["vLLM's model", *model.modules()])
        runner = SimpleNamespace(get_model=lambda: whole)
        if event == "reload_started":
            told = WEIGHTS_RELOADING(runner, None, None, True)
        elif event == "reload":
            told = WEIGHTS_REPLACED(runner)
        elif event == "weight_transfer":
            told = WEIGHT_UPDATE_STARTED(SimpleNamespace(model_runner=runner), False)
        else:
            told = WEIGHTS_ZEROED(whole)
        for layer in model.layers:
            for proj in (layer.self_attn.qkv_proj, layer.self_attn.o_proj):
                # as vLLM's loaders write: not counted in the parameter's version
                proj.weight.data.copy_(proj.weight.data * 2)
        return told

    with caplog.at_level("WARNING"):
        # vLLM's own function runs after the route
        assert all(isinstance(told, FallbackReason) for told in weights.run(replaced))
        for _ in range(2):
            step(weights, 32)
            assert weights.exchanges == 0
            assert weights.calls == WITHOUT_WEIGHTS
    assert sum("weights are being replaced" in r.getMessage() for r in caplog.records) == TP


def test_a_weight_transfer_into_the_draft_model_keeps_the_copies(weights):
    profile(weights)
    assert all(
        isinstance(told, FallbackReason)
        for told in weights.run(lambda rank: WEIGHT_UPDATE_STARTED("vLLM's worker", True))
    )
    whole_step(weights, 32)
    assert weights.exchanges == 2 * LAYERS


@pytest.mark.parametrize("change", ["in_place", "new_tensor", "new_memory"])
def test_once_a_weight_of_the_model_shows_a_change_the_copies_are_dropped(weights, caplog, change):
    """The second guard, for a change vLLM did not announce: after an in-place write that counts a version, a
    new tensor bound to the layer, or new memory under the weight, the next step finds it, drops the copies on
    every rank and keeps the stream by rows on the model's own weights: vLLM's forward with the new weights, bit
    for bit."""
    profile(weights)
    whole_step(weights, 32)
    assert weights.exchanges == 2 * LAYERS

    def changed(rank):
        proj = weights.model(rank).layers[1].self_attn.o_proj
        if change == "in_place":
            proj.weight.mul_(2)
        elif change == "new_tensor":
            proj.weight = proj.weight * 2
        else:
            shape = tuple(proj.weight.shape)
            proj.weight.set_(proj.weight.clone().mul_(2).untyped_storage(), 0, shape)

    weights.run(changed)
    with caplog.at_level("WARNING"):
        for _ in range(2):
            step(weights, 32)
            assert weights.exchanges == 0
            assert weights.calls == WITHOUT_WEIGHTS
    assert sum("weights changed since start-up" in r.getMessage() for r in caplog.records) == TP


def test_the_weights_switch_takes_only_its_documented_values(weights, monkeypatch):
    monkeypatch.setenv(WEIGHTS_SWITCH, "yes")
    env.reset_cache()
    with pytest.raises(ValueError, match=WEIGHTS_SWITCH):
        profile(weights)
