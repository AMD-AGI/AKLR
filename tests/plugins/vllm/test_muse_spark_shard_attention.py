# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's attention on a token-sharded step of vLLM 0.35.0 with every rank's projection weights (CPU).

A small attention written as vLLM 0.35.0 writes Muse Spark's (a fused QKV + O-gate projection of the rank's heads, a
row-parallel ``o_proj`` whose partials the step reduce-scatters, ``TokenShard``) runs on eight ranks at once, one
thread a rank, with collectives that do what a TP group's do. Two references: vLLM's own token-sharded forward
(all-gather, the rank's projections, reduce-scatter of bf16 partials), which the route's is within bf16 roundings
of, and the same attention with the whole weights in one process, which it equals."""

import logging
import sys
import threading
import types
from types import SimpleNamespace

import pytest
import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.muse_spark import api

DECLARED = {declared.callee: declared.route for declared in hook.routes()}
ATTENTION = DECLARED["vllm.models.muse_spark.amd.model.MuseSparkAttention.forward"]
LOADED = DECLARED["vllm.models.muse_spark.amd.model.MuseSparkForCausalLM.process_weights_after_loading"]
WEIGHTS_RELOADING = DECLARED["vllm.v1.worker.gpu.model_runner.GPUModelRunner.reload_weights"]
WEIGHT_UPDATE_STARTED = DECLARED["vllm.v1.worker.gpu_worker.Worker._start_weight_update"]
WEIGHTS_ZEROED = DECLARED["vllm.v1.worker.gpu_worker.zero_weights"]
SWITCH = "muse_spark_shard_attention@1.0"
TP, HIDDEN, HEADS, KV_HEADS, HEAD, LAYERS = 8, 32, 2, 1, 4, 2
Q, KV = HEADS * HEAD, KV_HEADS * HEAD
# the small model's steps run with every rank's weights from 16 rows; a step has at most 63
FIRST_ROWS, MAX_ROWS = 16, 63
# the row counts the weights are checked at: the first, one the ranks do not divide, the quarters up to the most
CHECKED_ROWS = [16, 27, 29, 39, 51, 63]
GIB = 1 << 30
BF16, F32 = torch.bfloat16, torch.float32
NONE = {"gather": 0, "reduce_scatter": 0, "reduce": 0, "exchange": 0}


class World:
    """Eight ranks in threads. ``exchange`` hands every rank the eight values of one collective call."""

    def __init__(self):
        self.local = threading.local()
        self.box = [None] * TP
        self.arrived = threading.Barrier(TP)
        self.taken = threading.Barrier(TP)
        self.calls = dict(NONE)
        self.world_size = TP
        self.free_bytes = 100 * GIB  # device memory free on a rank
        self.short = None  # the rank whose device has little memory free
        self.kv_bytes = None  # the KV cache's size where the server fixes it (--kv-cache-memory-bytes)
        self.max_rows = MAX_ROWS  # max_num_batched_tokens
        self.fused = True  # the attention applies QK-norm, RoPE and the KV insert itself
        self.spoil = None  # (rank, a collective's name): that rank gets a wrong result from it
        self.wrong_rows = None  # the rows a rank multiplies at which a GEMM by every rank's weights is wrong
        self.emptied = []  # torch.cuda.empty_cache calls
        self.hooked = []  # vLLM's own post-load hook: (rank, the collectives made before it)
        self.sharded = []  # the row counts of the token shards rank 0 made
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

    @property
    def world_size(self):
        return self.world.world_size

    @property
    def rank_in_group(self):
        return self.world.rank

    def spoiled(self, name, out):
        return out + 1 if self.world.spoil == (self.world.rank, name) else out

    def all_reduce(self, x):
        self.world.tally("reduce")
        return sum(v.double() for v in self.world.exchange(x)).to(x.dtype)

    def reduce_scatter(self, x):
        """RCCL's, as vLLM's step calls it: the ranks' sum, each rank its rows of it."""
        self.world.tally("reduce_scatter")
        per = x.shape[0] // TP
        total = sum(v.double() for v in self.world.exchange(x)).to(x.dtype)
        return total[self.world.rank * per : (self.world.rank + 1) * per].clone()

    def all_gather(self, x, dim=0):
        self.world.tally("gather")
        return self.spoiled("gather", torch.cat(self.world.exchange(x), dim))

    def all_to_all(self, recv, send):
        """torch.distributed's ``all_to_all_single``: the i-th equal part of a rank's ``send`` along dim 0 reaches
        rank i, whose ``recv`` holds the ranks' parts in rank order."""
        assert send.is_contiguous() and recv.shape == send.shape and send.shape[0] % TP == 0
        self.world.tally("exchange")
        per, rank = send.shape[0] // TP, self.world.rank
        for peer, sent in enumerate(self.world.exchange(send.clone())):
            recv[peer * per : (peer + 1) * per] = sent[rank * per : (rank + 1) * per]
        if self.world.spoil == (rank, "exchange"):
            recv[:per] += 1


class TokenShard:
    """vLLM 0.35.0's: the current rank's rows of a token-sharded residual stream."""

    group = None

    def __init__(self, num_tokens):
        self.world = self.group.world_size
        self.num_tokens = num_tokens
        self.rows = -(-num_tokens // self.world)
        self.start = self.group.rank_in_group * self.rows
        if self.group.rank_in_group == 0:
            self.group.world.sharded.append(num_tokens)

    def local(self, x):
        part = x[self.start : self.start + self.rows]
        if part.shape[0] < self.rows:
            part = torch.cat([part, part.new_zeros((self.rows - part.shape[0], *part.shape[1:]))])
        return part

    def gather(self, x):
        return self.group.all_gather(x.contiguous(), 0)[: self.num_tokens]

    def reduce_scatter(self, x):
        pad = self.rows * self.world - x.shape[0]
        if pad:
            x = torch.cat([x, x.new_zeros((pad, *x.shape[1:]))])
        return self.group.reduce_scatter(x.contiguous())


class UlyssesShard(TokenShard):
    """A token-sharded step that runs vLLM's own Ulysses attention."""


def a2a_tokens_to_heads(ys, cols, shard, head_dim=None):
    """vLLM's ``ulysses_sp.a2a_tokens_to_heads`` with plain payloads: [rows, W * cols] -> [n, cols]."""
    assert head_dim is None and ys.shape == (shard.rows, shard.world * cols)
    send = ys.view(shard.rows, shard.world, cols).transpose(0, 1).contiguous()
    recv = torch.empty_like(send)
    TokenShard.group.all_to_all(recv, send)
    return recv.view(shard.rows * shard.world, cols)[: shard.num_tokens]


def a2a_heads_to_tokens(y, shard, head_dim=None):
    """vLLM's ``ulysses_sp.a2a_heads_to_tokens`` with plain payloads: [n, cols] -> [rows, W * cols]."""
    assert head_dim is None and y.shape[0] == shard.num_tokens
    cols = y.shape[1]
    pad = shard.rows * shard.world - y.shape[0]
    send = torch.cat([y, y.new_zeros((pad, cols))]).contiguous() if pad else y.contiguous()
    recv = torch.empty_like(send)
    TokenShard.group.all_to_all(recv, send)
    return recv.view(shard.world, shard.rows, cols).transpose(0, 1).reshape(shard.rows, -1)


def rms(x):
    return x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-5)


def rms_norm_gated(x, g, weight, bias, activation, eps):
    """vLLM's gated RMS norm, which writes its result over ``x`` (its output is its input's memory)."""
    assert weight is None and bias is None and activation == "sigmoid" and x.shape == g.shape and x.dim() == 3
    assert x.is_contiguous()
    return x.copy_((rms(x) * torch.sigmoid(g.float())).to(x.dtype))


def weight(shape, seed):
    made = torch.randn(shape, generator=torch.Generator().manual_seed(seed)) / shape[-1] ** 0.5
    return torch.nn.Parameter(made.to(BF16), requires_grad=False)


def linear(x, w):
    # in fp64, so that a row's product does not depend on how many rows are multiplied with it
    return (x.double() @ w.double().T).to(BF16)


class UnquantizedLinearMethod:
    """vLLM's linear method of a layer that is not quantized: the GEMM of the rows by the layer's weight."""

    def __init__(self, world):
        self.world = world

    def apply(self, layer, x, bias):
        assert bias is None
        out = linear(x, layer.weight)
        if x.shape[0] == self.world.wrong_rows and not hasattr(layer, "quant_method"):
            out = out + 1  # a kernel that is wrong at these rows, and that only the wide GEMMs get
        return out


class QuantizedLinearMethod(UnquantizedLinearMethod):
    """A linear method whose layer's ``weight`` is not the matrix the rows are multiplied by."""


class MuseSparkQKVOGateParallelLinear:
    """vLLM's fused projection of this rank's heads: [q | k | v | o-gate] rows."""

    bias, tp_size = None, TP

    def __init__(self, w, world):
        self.weight = w
        self.quant_method = UnquantizedLinearMethod(world)

    def __call__(self, x):
        return self.quant_method.apply(self, x, None), None


class RowParallelLinear:
    """vLLM's ``o_proj`` under a token-sharded stream: this rank's partial, which the step reduce-scatters."""

    input_is_parallel, reduce_results, tp_size, bias = True, False, TP, None

    def __init__(self, w, world):
        self.weight = w
        self.quant_method = UnquantizedLinearMethod(world)

    def __call__(self, x):
        return self.quant_method.apply(self, x, None), None


class LinearWithLoRA:
    """vLLM's LoRA wrapper of a linear layer: it holds the layer as ``base_layer`` and shows its weight."""

    bias, tp_size = None, TP

    def __init__(self, base_layer):
        self.base_layer = base_layer
        self.weight = base_layer.weight

    def __call__(self, x):
        return self.base_layer(x)


def split_and_insert(attn, qkv, positions):
    """What vLLM's ``_qk_norm_rope_kv_insert`` hands back: the rows' Q, K, V and O-gate, the keys and values
    written to the cache where the attention's fused kernel does that."""
    assert qkv.shape[0] == positions.shape[0]
    split = attn.q_size + 2 * attn.kv_size
    q, k, v = qkv[:, :split].split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
    # an Ulysses step passes [q | k | v] rows without the o-gate
    og = qkv[:, split:] if qkv.shape[1] > split else None
    if attn.fused_qk_norm_rope_kv_insert:
        attn.cache = (k.clone(), v.clone())
    return q, k, v, og


class MuseSparkAttention:
    """vLLM 0.35.0's attention as model.py writes it. A rank holds its own heads' projections."""

    fuse_o_norm_gate = True
    num_heads, head_dim, rms_norm_eps = HEADS, HEAD, 1e-5
    q_size, kv_size = Q, KV

    def __init__(self, layer, rank, world):
        self.fused_qk_norm_rope_kv_insert = world.fused
        seed = 1000 * layer + 10 * rank
        self.qkv_proj = MuseSparkQKVOGateParallelLinear(weight((2 * Q + 2 * KV, HIDDEN), seed + 1), world)
        self.o_proj = RowParallelLinear(weight((HIDDEN, Q), seed + 2), world)
        self.cache = None  # the keys and values the fused kernel wrote

    def attn(self, q, k, v):
        # every row reads the rows up to it, as a causal attention does
        rows = torch.arange(1, q.shape[0] + 1, dtype=F32)[:, None]
        if self.fused_qk_norm_rope_kv_insert:
            # the keys and values are in the cache already: handing them over would write them twice
            assert k is None and v is None
            k, v = self.cache
        return ((q.float() + 2 * k.float().repeat(1, 2) + 3 * v.float().repeat(1, 2)).cumsum(0) / rows).to(
            BF16
        )

    def _qk_norm_rope_kv_insert(self, qkv, positions):
        return split_and_insert(self, qkv, positions)

    def forward(self, positions, hidden_states, shard=None):
        if isinstance(shard, UlyssesShard):
            return "vLLM's Ulysses attention"
        if shard is not None:
            hidden_states = shard.gather(hidden_states)
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v, og = self._qk_norm_rope_kv_insert(qkv, positions)
        if self.fused_qk_norm_rope_kv_insert:
            attn_output = self.attn(q, None, None)
        else:
            attn_output = self.attn(q, k, v)
        return self.back(attn_output, og, shard)

    def back(self, attn_output, og, shard=None):
        attn_output = attn_output.reshape(-1, self.num_heads, self.head_dim)
        og = og.reshape(-1, self.num_heads, self.head_dim)
        attn_output = rms_norm_gated(attn_output, og, None, None, "sigmoid", eps=self.rms_norm_eps)
        output, _ = self.o_proj(attn_output.view(-1, self.num_heads * self.head_dim))
        return shard.reduce_scatter(output)


class MuseSparkModel:
    """vLLM's text model as the route reads it."""

    mono, ulysses_prefill = None, False
    token_shard_min_tokens = 8
    start_layer, end_layer = 0, LAYERS

    def __init__(self, rank, world):
        self.layers = [
            SimpleNamespace(self_attn=MuseSparkAttention(index, rank, world)) for index in range(LAYERS)
        ]


@pytest.fixture
def world(monkeypatch):
    """Eight ranks, with vLLM's functions and its TP group as the route reaches them."""
    world = World()
    group = TpGroup(world)
    monkeypatch.setattr(TokenShard, "group", group)
    distributed = types.ModuleType("vllm.distributed")
    distributed.get_tp_group = lambda: group
    distributed.tensor_model_parallel_all_reduce = group.all_reduce
    model = types.ModuleType("vllm.models.muse_spark.amd.model")
    model.TokenShard, model.UlyssesShard = TokenShard, UlyssesShard
    model.MuseSparkModel, model.MuseSparkAttention = MuseSparkModel, MuseSparkAttention
    model.rms_norm_gated = rms_norm_gated
    usp = types.ModuleType("vllm.models.muse_spark.amd.ulysses_sp")
    usp.a2a_tokens_to_heads, usp.a2a_heads_to_tokens = a2a_tokens_to_heads, a2a_heads_to_tokens
    config = types.ModuleType("vllm.config")
    config.get_current_vllm_config_or_none = lambda: SimpleNamespace(
        cache_config=SimpleNamespace(
            kv_cache_memory_bytes=world.kv_bytes,
            gpu_memory_utilization=None,
            resolved_gpu_memory_utilization=0.92,
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=world.max_rows),
    )
    for name, module in (
        ("vllm", types.ModuleType("vllm")),
        ("vllm.distributed", distributed),
        ("vllm.config", config),
        ("vllm.models.muse_spark.amd.model", model),
        ("vllm.models.muse_spark.amd.ulysses_sp", usp),
    ):
        monkeypatch.setitem(sys.modules, name, module)

    def free(device=None):
        return (world.free_bytes if world.rank != world.short else 1 << 20, 2 * world.free_bytes)

    monkeypatch.setattr(torch.cuda, "mem_get_info", free)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: world.emptied.append(world.rank))
    # the ranks' verdicts over the TP group's CPU group
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: TP)
    monkeypatch.setattr(
        torch.distributed,
        "all_gather_object",
        lambda out, value, group=None: out.__setitem__(slice(None), world.exchange(value)),
    )
    monkeypatch.setitem(api.SHARD_ATTENTION_ROWS, HIDDEN, FIRST_ROWS)
    # vLLM's own post-load hook, which the route runs first
    monkeypatch.setattr(
        api, "original", {LOADED: lambda causal_lm: world.hooked.append((world.rank, dict(world.calls)))}.get
    )
    monkeypatch.delenv("AKLR_DISABLE", raising=False)
    env.reset_cache()

    def model_of(rank):
        if rank not in world.models:
            world.models[rank] = MuseSparkModel(rank, world)
        return world.models[rank]

    world.model = model_of
    # eight ranks in threads, each a few small products between two collectives: one thread a rank, and a rank
    # that a collective released does not wait long for the interpreter
    threads, interval = torch.get_num_threads(), sys.getswitchinterval()
    torch.set_num_threads(1)
    sys.setswitchinterval(1e-4)
    yield world
    torch.set_num_threads(threads)
    sys.setswitchinterval(interval)
    env.reset_cache()


def loaded(world):
    """Muse Spark's post-load hook on every rank, as vLLM runs it at the end of a load or a weight update: the
    collectives it made and the row counts it made token shards of."""
    world.calls.update(NONE)
    world.sharded.clear()
    assert world.run(lambda rank: LOADED(SimpleNamespace(model=world.model(rank)))) == [None] * TP
    made, sharded = dict(world.calls), list(world.sharded)
    world.calls.update(NONE)
    return made, sharded


def close(ours, theirs):
    """Whether ``ours`` is ``theirs`` within bf16 roundings: 2**-7 of each value plus 2**-5 of its row's rms."""
    a, b = ours.double(), theirs.double()
    return bool(
        ((a - b).abs() <= 2.0**-7 * b.abs() + 2.0**-5 * b.square().mean(-1, keepdim=True).sqrt()).all()
    )


# what loading the small model makes: a layer's fused projection and o_proj gathered; then, a layer and a row
# count, the two all-to-alls and the float32 sum of vLLM's o_proj partials
GATHERED_AND_CHECKED = {
    "gather": 2 * LAYERS,
    "reduce_scatter": 0,
    "reduce": len(CHECKED_ROWS) * LAYERS,
    "exchange": 2 * len(CHECKED_ROWS) * LAYERS,
}


def rows_of(n, layer):
    """A layer's attention input on all the rows, the same on every rank."""
    return torch.randn(n, HIDDEN, generator=torch.Generator().manual_seed(7 + layer)).to(BF16)


def whole(world, n, layer):
    """The attention of ``layer`` with the whole weights in one process: every rank's rows of its output."""
    x, positions = rows_of(n, layer), torch.arange(n)
    gated = []
    for rank in range(TP):
        attn = world.model(rank).layers[layer].self_attn
        cache = attn.cache
        q, k, v, og = split_and_insert(attn, linear(x, attn.qkv_proj.weight), positions)
        out = attn.attn(q, None, None) if attn.fused_qk_norm_rope_kv_insert else attn.attn(q, k, v)
        attn.cache = cache
        shape = (-1, HEADS, HEAD)
        gated.append(
            rms_norm_gated(out.reshape(shape), og.reshape(shape), None, None, "sigmoid", 1e-5).reshape(n, Q)
        )
    o = torch.cat([world.model(rank).layers[layer].self_attn.o_proj.weight for rank in range(TP)], dim=1)
    full = linear(torch.cat(gated, dim=1), o)
    per = -(-n // TP)
    padded = torch.cat([full, full.new_zeros((per * TP - n, HIDDEN))])
    return [padded[rank * per : (rank + 1) * per] for rank in range(TP)]


def step(world, n, layer=0, shard=TokenShard):
    """The attention of ``layer`` on a token-sharded step of ``n`` rows on every rank: the route's result and
    vLLM's own. The collectives the route's made are left in ``world.calls``."""
    x, positions = rows_of(n, layer), torch.arange(n)

    def vllms(rank):
        made = shard(n)
        return world.model(rank).layers[layer].self_attn.forward(positions, made.local(x), made)

    theirs = world.run(vllms)
    world.calls.update(NONE)

    def routed(rank):
        made = shard(n)
        return ATTENTION(world.model(rank).layers[layer].self_attn, positions, made.local(x), made)

    return world.run(routed), theirs


def vllms(world, n=32, layer=0):
    """Whether the routed attention of a token-sharded step hands the step back to vLLM on every rank, with no
    collective of its own."""
    ours, _ = step(world, n, layer)
    declined = [isinstance(out, FallbackReason) for out in ours]
    assert all(declined) or not any(declined), "the ranks decide alike"
    return declined[0] and world.calls == NONE


def said(caplog, *parts):
    """How many of the route's warnings hold every one of ``parts``."""
    return sum(all(part in record.message for part in parts) for record in caplog.records)


@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.parametrize("n", [16, 21, 32, 37, 63])
def test_with_every_ranks_weights_a_step_is_vllms_attention_on_the_ranks_rows(world, n, fused):
    """Rows that divide by the ranks and rows that do not (the last rank's rows end in zero padding); an attention
    whose fused kernel writes the keys and values and one that is handed them."""
    world.fused = fused
    loaded(world)
    for layer in range(LAYERS):
        ours, theirs = step(world, n, layer)
        # two all-to-alls in place of vLLM's all-gather and reduce-scatter
        assert world.calls == {**NONE, "exchange": 2}
        for rank, exact in enumerate(whole(world, n, layer)):
            assert ours[rank].dtype == BF16 and torch.equal(ours[rank], exact)
            assert close(ours[rank], theirs[rank])


def test_the_keys_and_values_a_rank_writes_are_its_own_heads_of_every_row(world):
    loaded(world)
    step(world, 37)
    written = [world.model(rank).layers[0].self_attn.cache for rank in range(TP)]
    x = rows_of(37, 0)
    for rank, (k, v) in enumerate(written):
        qkv = linear(x, world.model(rank).layers[0].self_attn.qkv_proj.weight)
        assert torch.equal(k, qkv[:, Q : Q + KV]) and torch.equal(v, qkv[:, Q + KV : Q + 2 * KV])


def test_a_step_of_fewer_rows_is_vllms(world):
    loaded(world)
    ours, _ = step(world, FIRST_ROWS - 1)
    assert ours == [FallbackReason.NO_WORKLOAD] * TP
    assert world.calls == NONE


def test_vllms_own_ulysses_step_is_left_to_it(world):
    loaded(world)
    ours, theirs = step(world, 32, shard=UlyssesShard)
    assert theirs == ["vLLM's Ulysses attention"] * TP
    assert ours == [FallbackReason.OUT_OF_CONTRACT] * TP
    assert world.calls == NONE


def test_the_weights_are_gathered_after_vllms_post_load_hook_and_checked_up_to_the_most_rows_of_a_step(
    world, caplog
):
    with caplog.at_level(logging.WARNING, logger="aklr"):
        made, sharded = loaded(world)
    # vLLM's own hook first, on every rank, before any collective
    assert sorted(world.hooked) == [(rank, NONE) for rank in range(TP)]
    assert made == GATHERED_AND_CHECKED and sharded == CHECKED_ROWS
    # the gathers' and the check's memory goes back to the device before vLLM sizes the KV cache
    assert sorted(world.emptied) == list(range(TP))
    assert said(caplog, "are held for the attention of token-sharded steps of 16 to 63 rows") == TP
    assert not vllms(world, FIRST_ROWS) and not vllms(world, MAX_ROWS, layer=1)


@pytest.mark.parametrize("case", ["short on one rank", "the KV cache's size is fixed"])
def test_where_the_weights_are_more_than_a_third_of_the_kv_budget_no_rank_takes_them(world, caplog, case):
    needed = TP * LAYERS * ((2 * Q + 2 * KV) * HIDDEN + HIDDEN * Q) * 2
    if case == "short on one rank":
        world.short = 5
    else:
        # the free memory less the fixed size leaves less than three times the weights
        world.kv_bytes = world.free_bytes - 3 * needed + 1
    with caplog.at_level(logging.WARNING, logger="aklr"):
        made, _ = loaded(world)
    assert made == NONE and said(caplog, "are not taken") == TP
    assert said(caplog, "vLLM's memory budget leaves for the KV cache") == (1 if world.short else TP)
    assert vllms(world)


def test_weights_of_exactly_a_third_of_the_kv_budget_are_taken(world):
    needed = TP * LAYERS * ((2 * Q + 2 * KV) * HIDDEN + HIDDEN * Q) * 2
    world.kv_bytes = world.free_bytes - 3 * needed
    made, _ = loaded(world)
    assert made == GATHERED_AND_CHECKED and not vllms(world)


@pytest.mark.parametrize("spoil", [(3, "gather"), (6, "exchange")])
def test_where_one_ranks_check_differs_the_weights_are_dropped_on_every_rank(world, caplog, spoil):
    """A rank that gathered wrong weights, or whose all-to-all hands it wrong rows: every rank runs the whole check
    (the others wait for its rows in each collective) and none keeps the weights."""
    world.spoil = spoil
    with caplog.at_level(logging.WARNING, logger="aklr"):
        made, sharded = loaded(world)
    assert made == GATHERED_AND_CHECKED and sharded == CHECKED_ROWS
    assert said(caplog, "differs from vLLM's") == TP
    # at least the spoiled rank names what differed on it
    assert said(caplog, "differs from vLLM's", "on another rank") < TP
    world.spoil = None
    assert vllms(world)
    # and a later weight update gathers nothing
    made, _ = loaded(world)
    assert made == NONE and vllms(world)


def test_a_gemm_that_is_wrong_at_the_rows_a_rank_multiplies_drops_the_weights(world):
    """The wide GEMMs are shapes vLLM does not call: the check runs them at the row counts a rank multiplies up to
    the most rows of a step."""
    world.wrong_rows = -(-MAX_ROWS // TP)
    loaded(world)
    world.wrong_rows = None
    assert vllms(world)


def off_ulysses(world, rank, monkeypatch):
    world.model(rank).ulysses_prefill = True


def off_mono(world, rank, monkeypatch):
    world.model(rank).mono = "vLLM's monokernel"


def off_stream(world, rank, monkeypatch):
    world.model(rank).token_shard_min_tokens = 0


def off_lora(world, rank, monkeypatch):
    attn = world.model(rank).layers[1].self_attn
    attn.o_proj = LinearWithLoRA(attn.o_proj)


def off_quantized(world, rank, monkeypatch):
    attn = world.model(rank).layers[0].self_attn
    attn.qkv_proj.quant_method = QuantizedLinearMethod(world)


def off_reduced(world, rank, monkeypatch):
    world.model(rank).layers[0].self_attn.o_proj.reduce_results = True


def off_ungated(world, rank, monkeypatch):
    world.model(rank).layers[1].self_attn.fuse_o_norm_gate = False


def off_rows(world, rank, monkeypatch):
    world.max_rows = FIRST_ROWS - 1


def off_hidden_size(world, rank, monkeypatch):
    monkeypatch.delitem(api.SHARD_ATTENTION_ROWS, HIDDEN, raising=False)


def off_another_model(world, rank, monkeypatch):
    world.models[rank] = SimpleNamespace(layers=world.model(rank).layers)


@pytest.mark.parametrize(
    ("off", "why"),
    [
        (off_ulysses, "vLLM's Ulysses prefill is on"),
        (off_mono, "vLLM's monokernel is attached"),
        (off_stream, "the model's steps are not token-sharded"),
        (off_lora, "layer 1's attention is not the gated one with plain projections"),
        (off_quantized, "layer 0's attention is not the gated one with plain projections"),
        (off_reduced, "layer 0's attention is not the gated one with plain projections"),
        (off_ungated, "layer 1's attention is not the gated one with plain projections"),
        (off_rows, f"a step has at most {FIRST_ROWS - 1} rows"),
        (off_hidden_size, f"no row count is set for a hidden size of {HIDDEN}"),
        (off_another_model, "the model is not vLLM's MuseSparkModel"),
    ],
)
def test_a_model_the_route_is_not_written_for_gathers_nothing(world, monkeypatch, caplog, off, why):
    for rank in range(TP):
        off(world, rank, monkeypatch)
    with caplog.at_level(logging.WARNING, logger="aklr"):
        made, sharded = loaded(world)
    assert made == NONE and not sharded and not world.emptied
    # every rank says once why its token-sharded attention stays vLLM's
    assert said(caplog, "are not taken", why) == TP
    assert vllms(world)


def test_a_rank_that_could_take_the_weights_says_that_another_could_not(world, monkeypatch, caplog):
    off_reduced(world, 3, monkeypatch)
    with caplog.at_level(logging.WARNING, logger="aklr"):
        made, _ = loaded(world)
    assert made == NONE and said(caplog, "are not taken") == TP
    assert said(caplog, "on another rank not") == TP - 1
    assert vllms(world)


def test_the_switch_turns_the_route_off(world, monkeypatch, caplog):
    monkeypatch.setenv("AKLR_DISABLE", SWITCH)
    env.reset_cache()
    with caplog.at_level(logging.WARNING, logger="aklr"):
        made, _ = loaded(world)
    assert made == NONE and not caplog.records
    assert vllms(world)


def test_one_rank_alone_gathers_nothing(world):
    world.world_size = 1
    world.local.rank = 0
    assert LOADED(SimpleNamespace(model=MuseSparkModel(0, world))) is None
    assert world.hooked == [(0, NONE)] and world.calls == NONE and not world.emptied


def reloaded(world):
    """vLLM writes new weights into the parameters in place, on every rank, then runs the post-load hook again."""
    for rank in range(TP):
        for index, layer in enumerate(world.model(rank).layers):
            attn = layer.self_attn
            attn.qkv_proj.weight.copy_(weight(attn.qkv_proj.weight.shape, 5000 + 1000 * index + 10 * rank))
            attn.o_proj.weight.copy_(weight(attn.o_proj.weight.shape, 6000 + 1000 * index + 10 * rank))
    return loaded(world)


def test_a_weight_update_gathers_the_new_weights_and_checks_them_again(world):
    loaded(world)
    before, _ = step(world, 37)
    made, sharded = reloaded(world)
    assert made == GATHERED_AND_CHECKED and sharded == CHECKED_ROWS
    ours, theirs = step(world, 37)
    for rank, exact in enumerate(whole(world, 37, 0)):
        assert torch.equal(ours[rank], exact) and not torch.equal(ours[rank], before[rank])
        assert close(ours[rank], theirs[rank])


def worker_model(world, rank):
    """The model vLLM's worker runs on a rank as the routes at a weight update's start read it: its modules."""
    return SimpleNamespace(modules=lambda: [layer.self_attn for layer in world.model(rank).layers])


def update_started(world, how, is_draft=False):
    """The start of a weight update on every rank: a reload, a weight transfer or a reset, each vLLM's own after
    the route."""
    for rank in range(TP):
        model = worker_model(world, rank)
        runner = SimpleNamespace(get_model=lambda model=model: model)
        if how == "reload":
            answer = WEIGHTS_RELOADING(runner)
        elif how == "transfer":
            answer = WEIGHT_UPDATE_STARTED(SimpleNamespace(model_runner=runner), is_draft)
        else:
            answer = WEIGHTS_ZEROED(model)
        assert answer is FallbackReason.OUT_OF_CONTRACT


@pytest.mark.parametrize("how", ["reload", "transfer", "reset"])
def test_from_a_weight_updates_start_to_its_post_load_hook_the_steps_are_vllms(world, how):
    """vLLM writes the new weights into the parameters in place: the layers' own weights stay the tensors and the
    memory the held ones were gathered from, so a step with the held ones would run on the old weights. The steps
    are vLLM's until the hook has refilled them."""
    loaded(world)
    assert not vllms(world)
    update_started(world, how)
    assert vllms(world)
    made, _ = reloaded(world)
    assert made == GATHERED_AND_CHECKED
    ours, _ = step(world, 37)
    for rank, exact in enumerate(whole(world, 37, 0)):
        assert torch.equal(ours[rank], exact)


def test_a_weight_transfer_into_the_draft_model_leaves_the_steps_with_the_held_weights(world):
    loaded(world)
    update_started(world, "transfer", is_draft=True)
    assert not vllms(world)


def test_a_step_that_is_not_token_sharded_is_vllms(world):
    loaded(world)
    attn = world.model(0).layers[0].self_attn
    assert ATTENTION(attn, torch.arange(8), rows_of(8, 0)) is FallbackReason.OUT_OF_CONTRACT
    assert world.calls == NONE


def test_a_weight_update_into_a_model_that_no_longer_fits_drops_the_weights_on_every_rank(world, caplog):
    loaded(world)
    attn = world.model(2).layers[1].self_attn
    attn.o_proj = LinearWithLoRA(attn.o_proj)
    with caplog.at_level(logging.WARNING, logger="aklr"):
        made, _ = loaded(world)
    assert made == NONE and said(caplog, "are dropped") == TP
    assert vllms(world, layer=0)
    # and nothing is gathered again: the memory is the KV cache's by now
    attn.o_proj = attn.o_proj.base_layer
    made, _ = loaded(world)
    assert made == NONE and vllms(world)


@pytest.mark.parametrize("projection", ["qkv_proj", "o_proj"])
def test_a_lora_wrapper_installed_after_the_load_gives_the_steps_back_to_vllm(world, caplog, projection):
    """vLLM installs its LoRA wrappers after the load, so after the post-load hook has gathered the weights; a
    wrapper shows its base layer's weight, and the held weights would drop its adapter."""
    loaded(world)
    for rank in range(TP):
        attn = world.model(rank).layers[0].self_attn
        setattr(attn, projection, LinearWithLoRA(getattr(attn, projection)))
    with caplog.at_level(logging.WARNING, logger="aklr"):
        assert vllms(world)
        assert said(caplog, "were replaced") == TP
    # the other layer's are still its own
    ours, _ = step(world, 32, layer=1)
    for rank, exact in enumerate(whole(world, 32, 1)):
        assert torch.equal(ours[rank], exact)


def test_a_model_that_took_no_weights_at_load_takes_none_later(world):
    world.short = 0
    loaded(world)
    world.short = None
    made, _ = loaded(world)
    assert made == NONE and vllms(world)


@pytest.mark.parametrize("projection", ["qkv_proj", "o_proj"])
def test_once_a_layers_weight_is_another_tensor_its_held_weights_are_dropped(world, caplog, projection):
    """What reaches the weights without vLLM's post-load hook and shows: a parameter that was replaced."""
    loaded(world)
    own = []
    for rank in range(TP):
        proj = getattr(world.model(rank).layers[0].self_attn, projection)
        own.append(proj.weight)
        proj.weight = torch.nn.Parameter(proj.weight.detach().clone(), requires_grad=False)
    with caplog.at_level(logging.WARNING, logger="aklr"):
        assert vllms(world)
        assert said(caplog, "were replaced") == TP
        # for good: with the layer's own parameter back, its steps stay vLLM's, and nothing more is said
        for rank in range(TP):
            getattr(world.model(rank).layers[0].self_attn, projection).weight = own[rank]
        assert vllms(world)
        assert said(caplog, "were replaced") == TP
    # the other layer's are still its own
    ours, _ = step(world, 32, layer=1)
    for rank, exact in enumerate(whole(world, 32, 1)):
        assert torch.equal(ours[rank], exact)
