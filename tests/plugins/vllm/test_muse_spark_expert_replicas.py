# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's routed experts with the next rank's beside each rank's own (CPU).

Eight ranks run at once, one thread a rank, with collectives that do what a TP group's do. The post-load hook's
route gathers the replicas, which the experts' kernels read beside a layer's ``w13_weight``; the experts' route then
calls the experts' ops, here stand-ins that keep what they were called with, with the replicas where every rank's
dispatcher serves the call and without them on every rank where one's does not."""

import ast
import functools
import gc
import inspect
import itertools
import json
import logging
import random
import sys
import threading
import types
import weakref
from types import SimpleNamespace

import pytest
import torch

from aklr.core.contract.locate import committed_schema_paths, op_dir
from aklr.core.platform import env
from aklr.core.runtime.dispatch import DispatcherRegistry, DispatchTable, FallbackReason
from aklr.plugins import vllm as plugin
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.muse_spark import api
from tests.op_case import OpCase

DECLARED = {declared.callee: declared.route for declared in hook.routes()}
LOADED = DECLARED["vllm.models.muse_spark.amd.model.MuseSparkForCausalLM.process_weights_after_loading"]
DEFER_NORM = DECLARED["vllm.models.muse_spark.amd.model.fused_rmsnorm_expand"]
EXPERTS_APPLY = DECLARED["vllm.models.muse_spark.amd.muse_moe_runner.MuseSparkAiterExperts.apply"]
FINALIZE_IMPL = DECLARED[
    "vllm.models.muse_spark.amd.muse_moe_runner.MuseSparkAiterExperts.finalize_weight_and_reduce_impl"
]
SWITCH = "muse_spark_expert_replicas@1.0"
# the package of the kernel the stand-in ops' dispatchers serve with
KERNEL = "tests_muse_spark_experts_kernel"
# the experts' ops whose committed kernels read the next rank's experts beside a layer's w13_weight
BLOCK, EXPERTS_OP, OWNED = "muse_spark_moe_block@1.0", "muse_spark_moe@1.0", "muse_spark_moe_owned@1.0"
# a kernel's source as those name what they read there, and one that reads nothing beside the weights
READS = 'REPLICAS = "_aklr_expert_replicas"\n\n\ndef run(**call): ...\n'
PLAIN = "def run(**call): ...\n"
# eight ranks of two experts each; layer 0's experts are BF16, layers 1 and 2's MXFP4
TP, OWN, LAYERS, HIDDEN, TOPK = 8, 2, 3, 4, 2
EXPERTS = TP * OWN
# a rank's MXFP4 experts with their scales: 128 bytes a layer
HELD_BYTES = 2 * 128
# the row counts of the steps: one of muse_spark_moe's, another of its, and the owned-routes op's
ROWS, OTHER_ROWS, OWNED_ROWS = 4, 5, 6
# what an op is handed as a layer's w13_weight; the calls of a row count's first step with muse_spark_moe: the
# step's own, then the two of its check
WITH, ALONE = "with the next rank's", "alone"
FIRST_STEP = [WITH, WITH, ALONE]
GIB = 1 << 30
BF16 = torch.bfloat16
# what a rank's step returns where the routes left the layer's norm and experts to vLLM
VLLMS = "vLLM's norm and experts"
# the routes remember a layer by its norm weight's id: every weight made here stays alive, so that no id comes back
WEIGHTS = []


def owned(layer, rank):
    """The experts a rank owns: layer 1's by twos (rank r: 2r and 2r + 1), layer 2's by eights (r and r + 8)."""
    return [OWN * rank, OWN * rank + 1] if layer < 2 else [rank, rank + TP]


# each expert's (owner's rank) * 2 + (its slot among its owner's)
PLANS = {
    1: list(range(EXPERTS)),
    2: [0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15],
}


class World:
    """Eight ranks in threads. ``exchange`` hands every rank the eight values of one collective call."""

    def __init__(self):
        self.local = threading.local()
        self.local.rank = 0  # the test's own thread: the one rank of a group of one
        self.box = [None] * TP
        self.arrived = threading.Barrier(TP)
        self.taken = threading.Barrier(TP)
        self.world_size = TP
        self.free_bytes = 100 * GIB  # device memory free on a rank
        self.short = None  # the rank whose device has little memory free
        self.kv_bytes = None  # the KV cache's size where the server fixes it (--kv-cache-memory-bytes)
        self.spoil = None  # the rank whose gathered weights come back wrong
        self.broken = False  # whether a gather of weights raises, on every rank
        # the ops each rank's dispatcher serves with a kernel that reads the replicas; None: what the process's
        # own dispatchers say
        self.reading = [(BLOCK, EXPERTS_OP, OWNED)] * TP
        self.capturing = False  # whether the step is being captured into a graph
        self.made = [0] * TP  # the collective calls each rank made
        self.emptied = []  # torch.cuda.empty_cache calls
        self.hooked = []  # vLLM's own post-load hook: (rank, the collectives made before it)
        self.models, self.runners, self.norms = {}, {}, {}

    @property
    def rank(self):
        return self.local.rank

    @property
    def collectives(self):
        """The collective calls a rank made so far: every rank makes the same ones."""
        return self.made[0]

    def exchange(self, value):
        self.made[self.rank] += 1
        self.box[self.rank] = value
        self.arrived.wait(timeout=20)
        values = list(self.box)
        self.taken.wait(timeout=20)
        return values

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
            thread.join(timeout=60)
        self.arrived.reset()
        self.taken.reset()
        if errors:
            raise next((e for e in errors if not isinstance(e, threading.BrokenBarrierError)), errors[0])
        return results

    def model(self, rank):
        if rank not in self.models:
            self.models[rank] = MuseSparkModel(rank)
        return self.models[rank]

    def experts(self, rank, layer):
        return self.model(rank).layers[layer].feed_forward.experts.routed_experts

    def replicas(self, rank, layer):
        """What the experts' kernels find beside the layer's ``w13_weight`` on a rank."""
        return api.expert_replicas(self.experts(rank, layer).w13_weight)

    def held(self):
        """Whether the ranks hold the next rank's MXFP4 experts: every rank in every layer, or none anywhere."""
        found = [self.replicas(rank, layer) is not None for rank in range(TP) for layer in (1, 2)]
        assert all(found) or not any(found), "the ranks hold them alike"
        return found[0]


class TpGroup:
    """vLLM's TP group as the routes read it; its rank is the calling thread's."""

    cpu_group = "the TP group's CPU group"

    def __init__(self, world):
        self.world = world

    @property
    def world_size(self):
        return self.world.world_size

    @property
    def rank_in_group(self):
        return self.world.rank

    def all_gather(self, x, dim=0):
        if self.world.broken and x.dtype == torch.uint8:
            raise OSError("the gather broke")
        out = torch.cat(self.world.exchange(x), dim)
        # weights are gathered as bytes
        return out + 1 if self.world.spoil == self.world.rank and x.dtype == torch.uint8 else out


def routed_experts(layer, rank):
    """A layer's routed experts on a rank as vLLM holds them under expert parallelism: the rank's own experts'
    weights and scales (each rank's its own values) and aiter's mask of them, whose last entry no rank owns."""
    made = torch.Generator().manual_seed(1000 * layer + rank)

    def some(*shape):
        return torch.randint(0, 256, shape, dtype=torch.uint8, generator=made)

    mask = torch.zeros(EXPERTS + 1, dtype=torch.int32)
    mask[owned(layer, rank)] = 1
    return SimpleNamespace(
        use_ep=True,
        expert_mask=mask,
        w13_weight=some(OWN, 16, 2),
        w2_weight=some(OWN, 4, 4),
        quant_method=SimpleNamespace(
            moe_quant_config=SimpleNamespace(
                use_mxfp4_w4a4=layer > 0,
                w1_scale=some(OWN, 8),
                w2_scale=some(OWN, 8),
                w1_bias=None,
                w2_bias=None,
            )
        ),
    )


class MuseSparkModel:
    """vLLM's text model as the routes read it (no token-sharded steps: the attention's route behind the same
    post-load hook takes nothing)."""

    start_layer, end_layer = 0, LAYERS
    token_shard_min_tokens = 0

    def __init__(self, rank):
        self.layers = [
            SimpleNamespace(
                feed_forward=SimpleNamespace(
                    experts=SimpleNamespace(routed_experts=routed_experts(layer, rank))
                )
            )
            for layer in range(LAYERS)
        ]


class Runner:
    """vLLM's MuseSparkAiterExperts of an expert-parallel MoE as the experts' route and the reducer's read it;
    ``parked_mask``: the mask parked beside the op's routes, which vLLM's finalize takes as its expert map."""

    _route_output = _route_expert_map = None

    def __init__(self, quant_config):
        self.quant_config = quant_config
        self.moe_config = SimpleNamespace(
            hidden_dim_unpadded=HIDDEN,
            intermediate_size_per_partition=8,
            intermediate_size_per_partition_unpadded=8,
            intermediate_pad=None,
            moe_parallel_config=SimpleNamespace(tp_size=1),
        )
        self.parked = self.parked_mask = None

    def _park_route_output(self, output, expert_map=None):
        self.parked = self._route_output = output
        self.parked_mask = self._route_expert_map = expert_map

    def _take_route_expert_map(self):
        expert_map, self._route_expert_map = self._route_expert_map, None
        return expert_map


class Op:
    """One of the experts' ops as the route sees it. Its dispatcher serves a call but for ``declines`` (a rank
    and a row count: the reason); ``refuses`` are the calls it declines once launched, whatever its dispatcher said.
    ``calls``: a rank's row count, the ``w13_weight`` it was handed, its rows and its routes' experts.

    Its kernel computes a rank's routes to the experts of its mask. Where the replicas are beside ``w13_weight``
    and the kernel shares a step's experts out, it computes the routes ``writes`` gives the rank (each expert's
    rank, or the ranks that compute it). A computed route's values are its expert's id + 1 (``blank``: zeros, as of
    a warm-up's rows); on the ranks of ``wrong`` another value for the next rank's experts, as from a replica that
    is not its owner's weights. muse_spark_moe writes them, and zeros for every other route; the owned-routes op
    writes them into its route buffer, leaves the other routes as they are, and returns its routes' slots: 0 for
    a computed route, else -1. ``shuffled``: its schemas are for shuffled weights (the layout fact ``is_shuffled``
    on ``w13_weight``, which the committed ones detect), and its dispatcher declines any other."""

    def __init__(
        self, world, declines=None, refuses=None, writes=None, wrong=(), shuffled=False, blank=False
    ):
        self.world, self.declines, self.refuses, self.writes = world, declines or {}, refuses or {}, writes
        self.wrong, self.shuffled, self.blank, self.calls = wrong, shuffled, blank, []

    def fallback_reason(self, rows, weight, topk_ids, expert_map, w13, *args, **kwargs):
        if self.shuffled and not getattr(w13, "is_shuffled", False):
            return FallbackReason.NO_WORKLOAD
        return self.declines.get((self.world.rank, rows.shape[0]))

    def serving(self, *args, **kwargs):
        reason = self.fallback_reason(*args, **kwargs)
        return SimpleNamespace(misc={"module_name": f"{KERNEL}.kernel"}) if reason is None else reason

    def __call__(self, rows, weight, topk_ids, expert_map, w13, *args, **kwargs):
        rank = self.world.rank
        point = (rank, rows.shape[0])
        self.calls.append((*point, w13, rows, topk_ids))
        reason = self.fallback_reason(rows, weight, topk_ids, expert_map, w13) or self.refuses.get(point)
        if reason is not None:
            return reason
        ids = topk_ids.reshape(-1).long()
        own = expert_map != 0
        computes = own
        if self.writes is not None and api.expert_replicas(w13) is not None:
            by_rank = [rank in ((by,) if isinstance(by, int) else by) for by in self.writes]
            computes = torch.tensor([*by_rank, False])
        routes = computes[ids]
        values = torch.zeros_like(ids) if self.blank else ids + 1
        if rank in self.wrong:
            values = torch.where(own[ids], values, values + 100)
        if "out" not in kwargs:
            routed = args[-1].view(ids.numel(), -1)
            routed[routes] = values[routes, None].to(routed.dtype).expand(-1, routed.shape[-1])
            return torch.where(routes, 0, -1).to(torch.int32)
        out = kwargs["out"]
        out.view(ids.numel(), -1).copy_(torch.where(routes, values, 0)[:, None].expand(-1, out.shape[-1]))
        return out


def shared_out(**moves):
    """Which rank computes each of layer 1's experts where the kernel shares a step's experts out: its owner, but
    for ``moves`` (``e2=0``: expert 2 by rank 0; a tuple of ranks, or none, for a share-out that is wrong)."""
    writes = [rank for rank in range(TP) for _ in range(OWN)]
    for expert, by in moves.items():
        writes[int(expert[1:])] = by
    return writes


@pytest.fixture
def world(monkeypatch):
    """Eight ranks, with vLLM's functions and its TP group as the routes reach them."""
    world = World()
    group = TpGroup(world)
    distributed = types.ModuleType("vllm.distributed")
    distributed.get_tp_group = lambda: group
    model = types.ModuleType("vllm.models.muse_spark.amd.model")
    model.MuseSparkModel = MuseSparkModel
    config = types.ModuleType("vllm.config")
    config.get_current_vllm_config_or_none = lambda: SimpleNamespace(
        cache_config=SimpleNamespace(
            kv_cache_memory_bytes=world.kv_bytes,
            gpu_memory_utilization=None,
            resolved_gpu_memory_utilization=0.92,
        ),
    )
    for name, module in (
        ("vllm", types.ModuleType("vllm")),
        ("vllm.distributed", distributed),
        ("vllm.config", config),
        ("vllm.models.muse_spark.amd.model", model),
    ):
        monkeypatch.setitem(sys.modules, name, module)

    def free(device=None):
        return (world.free_bytes if world.rank != world.short else 1 << 20, 2 * world.free_bytes)

    monkeypatch.setattr(torch.cuda, "mem_get_info", free)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: world.emptied.append(world.rank))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: world.capturing)
    # the ranks' verdicts over the TP group's CPU group
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: TP)
    monkeypatch.setattr(
        torch.distributed,
        "all_gather_object",
        lambda out, value, group=None: out.__setitem__(slice(None), world.exchange(value)),
    )
    # what the routes replaced: vLLM's own post-load hook, which the route runs first, its norm and its experts
    monkeypatch.setattr(
        api,
        "original",
        {
            LOADED: lambda causal_lm: world.hooked.append((world.rank, world.made[world.rank])),
            DEFER_NORM: lambda rows, *rest: rows,
            EXPERTS_APPLY: lambda runner, *rest: VLLMS,
            FINALIZE_IMPL: lambda runner: SimpleNamespace(),
        }.get,
    )
    monkeypatch.setattr(hook, "vllm_version", lambda: "0.35.0")
    # the plugin's step watches: the replicas' own is put among them at a load that holds them
    monkeypatch.setattr(plugin, "AFTER_STEP", [])
    dispatchers = api.expert_replica_ops
    monkeypatch.setattr(
        api,
        "expert_replica_ops",
        lambda: dispatchers() if world.reading is None else world.reading[world.rank],
    )
    # the owned-routes op's committed schemas serve steps of OWNED_ROWS rows; the MoE tail's, none here
    monkeypatch.setattr(api.moe_owned, "committed_rows", lambda: frozenset({OWNED_ROWS}))
    monkeypatch.setattr(api.moe_tail, "committed_rows", lambda: frozenset())
    monkeypatch.delenv("AKLR_DISABLE", raising=False)
    env.reset_cache()
    api.forget()
    # eight ranks in threads, each a few small copies between two collectives: one thread a rank, and a rank that
    # a collective released does not wait long for the interpreter
    threads, interval = torch.get_num_threads(), sys.getswitchinterval()
    torch.set_num_threads(1)
    sys.setswitchinterval(1e-4)
    yield world
    torch.set_num_threads(threads)
    sys.setswitchinterval(interval)
    env.reset_cache()
    api.forget()


def loaded(world):
    """Muse Spark's post-load hook on every rank, as vLLM runs it at the end of a load or a weight update."""
    assert world.run(lambda rank: LOADED(SimpleNamespace(model=world.model(rank)))) == [None] * TP


def step(world, rows, layer=1, topk_ids=None, eps=1e-6):
    """The MoE of ``layer`` on a step of ``rows`` rows on every rank: the pooled rows through the norm's route, then
    the experts' route. On each rank None where an op's routes were parked, VLLMS where the step was left to vLLM."""
    if topk_ids is None:
        topk_ids = (torch.arange(rows * TOPK, dtype=torch.int32) % EXPERTS).view(rows, TOPK)

    def routed(rank):
        experts = world.experts(rank, layer)
        if (rank, layer) not in world.runners:
            world.norms[rank, layer] = torch.ones(HIDDEN, dtype=BF16)
            WEIGHTS.append(world.norms[rank, layer])
            world.runners[rank, layer] = Runner(experts.quant_method.moe_quant_config)
        pooled = torch.zeros(rows, HIDDEN, dtype=BF16)
        if DEFER_NORM(pooled, world.norms[rank, layer], eps, 1.0, False, TOPK) is not pooled:
            return VLLMS  # the norm's route left the rows to vLLM's norm: its experts follow
        return EXPERTS_APPLY(
            world.runners[rank, layer],
            torch.empty(rows, TOPK, HIDDEN, dtype=BF16),
            pooled,
            experts.w13_weight,
            experts.w2_weight,
            torch.ones(rows, TOPK),
            topk_ids,
            SimpleNamespace(name="SILU"),
            EXPERTS + 1,
            experts.expert_mask,
            None,
            None,
            object(),
            object(),
            None,
            False,
        )

    return world.run(routed)


def handed(world, op, rows, layer=1):
    """What ``op`` was handed as ``w13_weight`` at its calls of ``rows`` rows, call after call, the same on every
    rank: WITH for the layer's own tensor with the replicas beside it, ALONE for the weights without them."""
    calls = {rank: [] for rank in range(TP)}
    for rank, n, w13, *_ in op.calls:
        if n == rows:
            assert w13.data_ptr() == world.experts(rank, layer).w13_weight.data_ptr()
            calls[rank].append(WITH if api.expert_replicas(w13) is not None else ALONE)
    assert all(of_rank == calls[0] for of_rank in calls.values()), "the ranks are handed them alike"
    return calls[0]


def step_checks():
    """The checks the vLLM plugin runs before a step's output leaves the worker: what its step watches hand it."""
    return [check for check in (watch() for watch in plugin.AFTER_STEP) if check is not None]


def said(caplog, *parts, level=logging.WARNING):
    """How many records of ``level`` or above hold every one of ``parts``."""
    return sum(
        record.levelno >= level and all(part in record.getMessage() for part in parts)
        for record in caplog.records
    )


class Flag:
    """A comparison of two of a kernel's values: what its ``select`` picks by."""

    def __init__(self, on):
        self.on = bool(on)

    def select(self, a, b):
        return a if self.on else b

    def __bool__(self):
        return self.on


class Value(int):
    """A kernel's int32 value as a plain int: its arithmetic answers Values, its comparison a Flag."""

    def __add__(self, other):
        return Value(int(self) + int(other))

    def __sub__(self, other):
        return Value(int(self) - int(other))

    def __floordiv__(self, other):
        return Value(int(self) // int(other))

    def __mod__(self, other):
        return Value(int(self) % int(other))

    def __rshift__(self, other):
        return Value(int(self) >> int(other))

    def __and__(self, other):
        return Value(int(self) & int(other))

    def __lt__(self, other):
        return Flag(int(self) < int(other))


def share_out_rules():
    """The rule by which the ranks share a step's routed experts out, as each committed schema file of the
    experts' ops has it, by file name: the block's ``layout.share`` (plain ints) and the kernels' ``_flows``, whose
    arithmetic on the kernels' values runs here on ints. Each takes the ranks' counts and answers, for every rank
    j, how many of rank j + 1's it computes. With them, the block's layout module."""
    rules, layout = {}, None
    for contract_id in (BLOCK, EXPERTS_OP, OWNED):
        for path in committed_schema_paths(op_dir(OpCase.of(contract_id).contract.op_package)):
            sources = {
                source["path"]: source["content"]
                for source in json.loads(path.read_text(encoding="utf-8"))["kernel"]["sources"]
            }
            if "def share(" in sources.get("layout.py", ""):
                layout = types.ModuleType("muse_spark_moe_block_layout")
                exec(sources["layout.py"], layout.__dict__)  # noqa: S102
                rules[f"{path.name} layout.share"] = layout.share
            flows = next(
                (
                    node
                    for node in ast.parse(sources["kernel.py"]).body
                    if isinstance(node, ast.FunctionDef) and node.name == "_flows"
                ),
                None,
            )
            if flows is None:
                continue
            scope = {
                "fx": SimpleNamespace(Int32=Value),
                "TP": TP,
                "_select": lambda flag, a, b: a if flag else b,
            }
            exec(ast.get_source_segment(sources["kernel.py"], flows), scope)  # noqa: S102
            kernel = scope["_flows"]
            if len(inspect.signature(kernel).parameters) == 2:
                # the block's: its second operand says whether the ranks hold replicas
                rules[f"{path.name} _flows off"] = lambda counts, kernel=kernel: [
                    int(flow) for flow in kernel([Value(c) for c in counts], Value(0))
                ]
                kernel = functools.partial(kernel, shared=Value(1))
            rules[f"{path.name} _flows"] = lambda counts, kernel=kernel: [
                int(flow) for flow in kernel([Value(c) for c in counts])
            ]
    return rules, layout


def test_the_kernels_share_a_steps_experts_out_by_one_rule():
    """Rank j computes ``flows[j]`` of rank j + 1's routed experts beside what is left of its own. Every copy of
    the rule in the committed kernels answers the same flows; a flow is within the next rank's count; no rank
    computes more experts than a rank owns (the kernels' tables and grids are sized for that), nor more than the
    busiest rank had; and every routed expert is still some rank's. On the ranks' counts at their extremes and
    drawn at random; the prefill kernel applies the rule to route counts, of any size."""
    rules, layout = share_out_rules()
    off = {name: rule for name, rule in rules.items() if name.endswith(" off")}
    on = {name: rule for name, rule in rules.items() if name not in off}
    assert len(on) == 5 and len(off) == 1 and (layout.TP, layout.LOCAL) == (TP, 32)
    share = layout.share
    # worked by hand: a ramp, every expert of one rank, and three experts of one rank (the remainder's targets
    # are the first ranks')
    assert share([32, 28, 24, 20, 16, 12, 8, 4]) == [18, 8, 2, 0, 2, 8, 4, 32]
    assert share([8, 0, 0, 0, 0, 0, 0, 0]) == [0, 0, 0, 0, 0, 0, 0, 7]
    assert share([3, 0, 0, 0, 0, 0, 0, 0]) == [0, 0, 0, 0, 0, 0, 0, 2]
    drawn = random.Random(0)
    extremes = itertools.product((0, 1, layout.LOCAL), repeat=TP)
    for counts in itertools.chain(
        extremes, ([drawn.randint(0, layout.LOCAL) for _ in range(TP)] for _ in range(1500))
    ):
        counts = list(counts)
        flows = share(counts)
        assert all(rule(counts) == flows for rule in on.values()), counts
        assert all(rule(counts) == [0] * TP for rule in off.values()) and share(counts, False) == [0] * TP
        assert all(0 <= flows[j] <= counts[(j + 1) % TP] for j in range(TP)), counts
        computes = [counts[j] - flows[j - 1] + flows[j] for j in range(TP)]
        assert all(0 <= n <= layout.LOCAL for n in computes) and sum(computes) == sum(counts), counts
        assert max(computes) <= max(counts), counts
    for _ in range(300):
        routes = [drawn.choice((0, drawn.randint(0, 8 * 8192))) for _ in range(TP)]
        assert all(rule(routes) == share(routes) for rule in on.values()), routes


def test_after_a_load_every_rank_holds_the_next_ranks_experts(world):
    """vLLM's own hook runs first. Then, in each MXFP4 layer, a rank has the weights and scales of the next rank
    of the ring as its own copy, its rank, and the plan of the layer's experts, the same on every rank."""
    loaded(world)
    assert sorted(world.hooked) == [(rank, 0) for rank in range(TP)]
    for layer in (1, 2):
        for rank in range(TP):
            held, theirs = world.replicas(rank, layer), world.experts((rank + 1) % TP, layer)
            quant = theirs.quant_method.moe_quant_config
            assert held.rank == rank and held.plan.tolist() == PLANS[layer]
            for copy, source in (
                (held.w1, theirs.w13_weight),
                (held.w1_scale, quant.w1_scale),
                (held.w2, theirs.w2_weight),
                (held.w2_scale, quant.w2_scale),
            ):
                assert torch.equal(copy, source) and copy.data_ptr() != source.data_ptr()
    # the BF16 experts stay their rank's
    assert all(world.replicas(rank, 0) is None for rank in range(TP))
    # the gathers' blocks go back to the device before vLLM sizes the KV cache
    assert sorted(world.emptied) == list(range(TP))


def test_the_switch_leaves_the_experts_with_their_ranks(world, monkeypatch):
    monkeypatch.setenv("AKLR_DISABLE", SWITCH)
    env.reset_cache()
    loaded(world)
    assert not world.held()


def test_one_rank_alone_holds_nothing(world):
    world.world_size = 1
    assert LOADED(SimpleNamespace(model=world.model(0))) is None
    assert world.replicas(0, 1) is None and world.collectives == 0


@pytest.fixture
def served(builder_registry):
    """``served(contract_id, source)``: the op's dispatcher of this process serves the op's small Point with a
    kernel of that source, as after a start-up that found the schema measured; closed again after the test."""
    opened = []

    def serve(contract_id, source):
        case = OpCase.of(contract_id)
        # a kernel a contract: the builders keep one module a source
        schema = case.schema(f"# {contract_id}\n{source}")
        table = DispatchTable.from_schemas(
            case.contract,
            torch.device("cpu"),
            [(schema, builder_registry.build(schema), schema.workloads)],
            min_speedup=0.0,
        )
        dispatcher = DispatcherRegistry.default().dispatcher(case.contract)
        dispatcher.set_table(table)
        opened.append(dispatcher)

    yield serve
    for dispatcher in opened:
        dispatcher.close(FallbackReason.NO_SCHEMA)


def test_the_ops_that_read_the_replicas_are_those_a_kernel_with_their_code_serves(served):
    """An op whose dispatcher is closed (its schema files not measured, the op disabled) reads nothing, nor does
    one served by a kernel without the replicas' code (``muse_spark_moe``'s other schema files)."""
    assert api.expert_replica_ops() == ()
    served(EXPERTS_OP, PLAIN)
    assert api.expert_replica_ops() == ()
    served(OWNED, READS)
    assert api.expert_replica_ops() == (OWNED,)
    served(BLOCK, READS)
    assert api.expert_replica_ops() == (BLOCK, OWNED)


def test_nothing_is_held_where_no_kernel_reads_the_replicas(world, caplog):
    """The experts' ops as this process's dispatchers have them: closed, as on a build whose replica kernels are
    not measured yet. Every step of the experts is vLLM's, and the memory stays the KV cache's."""
    world.reading = None
    with caplog.at_level(logging.WARNING):
        loaded(world)
    assert not world.held()
    assert said(caplog, "the next rank's experts stay with it", "no kernel that reads them") == TP
    assert step(world, ROWS) == [VLLMS] * TP and step(world, OWNED_ROWS) == [VLLMS] * TP


def test_a_kernel_that_reads_the_replicas_on_every_rank_has_them_held(world, served, caplog):
    """One op is enough, and the ranks say which."""
    world.reading = None
    served(OWNED, READS)
    with caplog.at_level(logging.WARNING):
        loaded(world)
    assert world.held()
    assert said(caplog, "held beside this rank's own in 2 layers", f"read by the kernels of {OWNED}") == TP


@pytest.mark.parametrize(
    ("reading", "why"),
    [
        ({3: ()}, "no kernel that reads them"),
        ({rank: (BLOCK,) if rank % 2 else (OWNED,) for rank in range(TP)}, "no op is served on every rank"),
    ],
    ids=["one_rank_without", "no_op_on_every_rank"],
)
def test_an_op_that_reads_the_replicas_is_one_every_rank_serves(world, caplog, reading, why):
    """A kernel that shares a step's experts out counts on every rank doing so: where one rank's dispatcher has no
    such kernel, or the ranks' have them for different ops, no rank holds anything."""
    world.reading = [reading.get(rank, (BLOCK, EXPERTS_OP, OWNED)) for rank in range(TP)]
    with caplog.at_level(logging.WARNING):
        loaded(world)
    assert not world.held()
    assert said(caplog, "the next rank's experts stay with it") == TP and said(caplog, why) >= 1
    assert len(set(world.made)) == 1


def test_ranks_that_find_other_layers_hold_nothing(world, caplog):
    """One rank's model has a layer of MXFP4 experts less: the ranks would gather different layers. They exchange
    what they found before any gather, and every rank makes the same collectives."""
    world.experts(2, 2).quant_method.moe_quant_config.use_mxfp4_w4a4 = False
    with caplog.at_level(logging.WARNING):
        loaded(world)
    assert all(world.replicas(rank, 1) is None for rank in range(TP))
    assert said(caplog, "the next rank's experts stay with it", "other layers") == TP
    assert len(set(world.made)) == 1


@pytest.mark.parametrize(
    ("budget", "is_held"),
    [(3 * HELD_BYTES, True), (3 * HELD_BYTES - 1, False)],
    ids=["a_third_of_the_budget", "more_than_a_third"],
)
def test_the_replicas_take_at_most_a_third_of_what_is_left_for_the_kv_cache(world, budget, is_held):
    world.kv_bytes = world.free_bytes - budget
    loaded(world)
    assert world.held() == is_held


def test_a_rank_short_of_memory_keeps_every_rank_without(world, caplog):
    world.short = 5
    with caplog.at_level(logging.WARNING):
        loaded(world)
    assert not world.held()
    assert said(caplog, "the next rank's experts stay with it") == TP


def no_expert_parallelism(world, rank):
    for layer in range(LAYERS):
        world.experts(rank, layer).use_ep = False


def another_model(world, rank):
    world.models[rank] = SimpleNamespace(layers=world.model(rank).layers, start_layer=0, end_layer=LAYERS)


def no_mxfp4_experts(world, rank):
    for layer in range(LAYERS):
        world.experts(rank, layer).quant_method.moe_quant_config.use_mxfp4_w4a4 = False


def experts_without_scales(world, rank):
    world.experts(rank, 2).quant_method.moe_quant_config.w2_scale = None


def weights_off_the_alignment(world, rank):
    """Layer 1's weights one byte into a buffer: a dispatcher would decline them by their address."""
    experts = world.experts(rank, 1)
    weights = experts.w13_weight
    experts.w13_weight = torch.cat([weights.new_zeros(1), weights.flatten()])[1:].view(weights.shape)


def weights_that_are_not_contiguous(world, rank):
    """Layer 1's weights as a view with other strides: the replicas are gathered as the tensors' values in order,
    and the kernels read them by address."""
    experts = world.experts(rank, 1)
    experts.w13_weight = experts.w13_weight.transpose(1, 2).contiguous().transpose(1, 2)


@pytest.mark.parametrize(
    "change",
    [
        no_expert_parallelism,
        another_model,
        no_mxfp4_experts,
        experts_without_scales,
        weights_off_the_alignment,
        weights_that_are_not_contiguous,
    ],
)
def test_a_model_the_replicas_are_not_written_for_is_left_as_it_is(world, caplog, change):
    """Experts without expert parallelism, a model that is not vLLM's Muse Spark, experts that are not MXFP4 or
    lack a tensor, weights the kernels could not read beside their replicas: nothing is held, and nothing is said
    above debug level."""
    for rank in range(TP):
        change(world, rank)
    with caplog.at_level(logging.DEBUG):
        loaded(world)
    assert all(api.expert_replicas(world.experts(rank, 1).w13_weight) is None for rank in range(TP))
    assert said(caplog, "next rank's experts") == 0
    assert said(caplog, "the next rank's experts stay with it", level=logging.DEBUG) == TP


def test_one_rank_whose_model_the_replicas_are_not_written_for_keeps_every_rank_without(world, caplog):
    """The other ranks, which could hold them, say so."""
    weights_that_are_not_contiguous(world, 5)
    with caplog.at_level(logging.WARNING):
        loaded(world)
    assert not world.held()
    assert said(caplog, "this rank could hold them, another not") == TP - 1


@pytest.mark.parametrize(
    "masks",
    [{3: [6, 7, 4]}, {3: [6], 4: [8, 9, 7]}],
    ids=["an_expert_of_two_ranks", "a_rank_with_an_expert_less"],
)
def test_masks_that_do_not_split_the_experts_keep_every_rank_without(world, caplog, masks):
    """Two ranks' masks own the same expert, and no plan says whose weights compute it; or every expert is one
    rank's and a rank owns fewer than its weights hold."""
    for rank, experts in masks.items():
        mask = world.experts(rank, 1).expert_mask
        mask.zero_()
        mask[experts] = 1
    with caplog.at_level(logging.WARNING):
        loaded(world)
    assert not world.held()
    assert said(caplog, "do not split the experts evenly") == TP


def test_a_replica_that_is_not_its_owners_weights_is_dropped_on_every_rank(world, caplog):
    world.spoil = 6
    with caplog.at_level(logging.WARNING):
        loaded(world)
    assert not world.held()
    assert said(caplog, "a replica is not its owner's weights") == TP


@pytest.mark.parametrize(
    ("scale_bytes", "moved"),
    [(8, OWN * 16 * 2), (7, OWN * 7)],
    ids=["the_weights_by_a_word", "scales_of_no_whole_words_by_a_byte"],
)
def test_a_replica_with_its_owners_values_in_other_places_is_dropped(
    world, monkeypatch, caplog, scale_bytes, moved
):
    """Rank 6's gather of a tensor comes back with every rank's values moved along by one (an int32 word of the
    weights; a byte of scales whose bytes are no whole words): the same values, so the same plain sum, in other
    places. Its replica is not the next rank's weights, and the ranks hold nothing."""
    for rank in range(TP):
        quant = world.experts(rank, 1).quant_method.moe_quant_config
        quant.w2_scale = quant.w2_scale[:, :scale_bytes].contiguous()
    gather = TpGroup.all_gather

    def moved_along(self, x, dim=0):
        out = gather(self, x, dim)
        if self.world.rank == 6 and x.dtype == torch.uint8 and x.numel() == moved:
            out = out.view(TP, -1).roll(4 if moved % 4 == 0 else 1, dims=1).reshape(-1)
        return out

    monkeypatch.setattr(TpGroup, "all_gather", moved_along)
    with caplog.at_level(logging.WARNING):
        loaded(world)
    assert not world.held()
    assert said(caplog, "a replica is not its owner's weights") == TP


def test_scales_of_no_whole_words_are_held_as_any_other(world):
    for rank in range(TP):
        quant = world.experts(rank, 1).quant_method.moe_quant_config
        quant.w2_scale = quant.w2_scale[:, :7].contiguous()
    loaded(world)
    assert world.held()
    assert torch.equal(
        world.replicas(2, 1).w2_scale, world.experts(3, 1).quant_method.moe_quant_config.w2_scale
    )


def test_a_weight_update_refills_the_replicas_where_they_are(world):
    """vLLM runs the hook again after a reload or a weight update: the replicas a kernel may have read already are
    the same tensors, with the next rank's new weights; a layer's plan follows the ranks' masks."""
    loaded(world)
    before = world.replicas(0, 1)
    place = before.w1.data_ptr()
    theirs = world.experts(1, 1)
    theirs.w13_weight.add_(1)
    theirs.quant_method.moe_quant_config.w2_scale.add_(3)
    # ranks 2 and 3 swap an expert of layer 2: expert 2 is rank 3's first now, expert 3 rank 2's first
    for rank, gives, takes in ((2, 2, 3), (3, 3, 2)):
        mask = world.experts(rank, 2).expert_mask
        mask[gives], mask[takes] = 0, 1
    loaded(world)
    after = world.replicas(0, 1)
    assert after is before and after.w1.data_ptr() == place
    assert torch.equal(after.w1, theirs.w13_weight)
    assert torch.equal(after.w2_scale, theirs.quant_method.moe_quant_config.w2_scale)
    assert world.replicas(5, 2).plan.tolist() == [0, 2, 6, 4, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15]


def test_after_a_weight_update_the_weights_alone_are_the_layers_weights_again(world, monkeypatch):
    """A step of more rows than the kernels share at gets the layer's weights without the replicas beside them. A
    weight update leaves the layer's ``w13_weight`` on other memory, with another layout fact: the next such step
    gets those."""
    op = Op(world)
    monkeypatch.setattr(api, "muse_spark_moe", op)
    loaded(world)
    assert step(world, 513) == [None] * TP
    assert handed(world, op, 513) == [ALONE]
    for rank in range(TP):
        weights = world.experts(rank, 1).w13_weight
        weights.data = weights.data.clone()
        weights.is_shuffled = True
    loaded(world)
    op.calls.clear()
    assert step(world, 513) == [None] * TP
    assert handed(world, op, 513) == [ALONE]
    assert all(w13.is_shuffled is True for _, _, w13, *_ in op.calls)


def test_a_model_that_changed_under_the_replicas_loses_them_for_good(world, caplog):
    """One rank's layer has other experts at a later load: every rank drops the replicas, and a load after that
    takes none again (the memory is the KV cache's by then)."""
    loaded(world)
    world.model(4).layers[1].feed_forward.experts.routed_experts = routed_experts(1, 4)
    with caplog.at_level(logging.WARNING):
        loaded(world)
    assert not world.held()
    assert said(caplog, "the next rank's experts are dropped") == TP
    loaded(world)
    assert not world.held()


def replica_tensors(world):
    """The next rank's ``w13_weight`` every rank holds, of both MXFP4 layers."""
    return [world.replicas(rank, layer).w1 for rank in range(TP) for layer in (1, 2)]


def another_weight_tensor(world):
    """A reload that leaves every layer with another ``w13_weight`` tensor of the same values."""
    for rank in range(TP):
        for layer in (1, 2):
            experts = world.experts(rank, layer)
            experts.w13_weight = experts.w13_weight.clone()


def gathers_that_come_back_wrong(world):
    world.spoil = 6


def masks_that_no_longer_split(world):
    world.experts(3, 2).expert_mask[4] = 1


CHANGES = pytest.mark.parametrize(
    "change", [another_weight_tensor, gathers_that_come_back_wrong, masks_that_no_longer_split]
)


@CHANGES
def test_replicas_that_cannot_be_refilled_before_any_step_are_dropped(world, caplog, change):
    """No kernel has read them: every rank drops them and computes its own experts."""
    loaded(world)
    change(world)
    with caplog.at_level(logging.WARNING):
        loaded(world)
    assert not world.held()
    assert said(caplog, "the next rank's experts are dropped") == TP


@CHANGES
def test_replicas_that_cannot_be_refilled_after_a_step_ran_with_them_stop_the_update(
    world, monkeypatch, change
):
    """A graph captured since holds the replicas' addresses and the kernel's build that shares the experts out:
    dropping them would leave its replays reading freed memory. Every rank raises, and the replicas stay."""
    monkeypatch.setattr(api, "muse_spark_moe", Op(world))
    loaded(world)
    assert step(world, ROWS) == [None] * TP
    replicas = [weakref.ref(tensor) for tensor in replica_tensors(world)]
    change(world)

    def hooked(rank):
        with pytest.raises(RuntimeError, match="cannot be refilled .* steps have run with them"):
            LOADED(SimpleNamespace(model=world.model(rank)))
        return "raised"

    assert world.run(hooked) == ["raised"] * TP
    gc.collect()
    assert all(tensor() is not None for tensor in replicas)


STOPPED = "cannot be refilled .* steps have run with them"


def update_that_stops(world):
    """The post-load hook on every rank, raising on each: replicas that steps ran with cannot be refilled."""

    def hooked(rank):
        with pytest.raises(RuntimeError, match=STOPPED):
            LOADED(SimpleNamespace(model=world.model(rank)))

    world.run(hooked)


@CHANGES
def test_after_an_update_that_stopped_every_step_raises(world, monkeypatch, change):
    """vLLM's worker answers a failed update and serves on, with the owners' new weights and the replicas a
    captured graph reads as they were: the plugin's step watch raises before a step's output leaves the worker,
    step after step."""
    monkeypatch.setattr(api, "muse_spark_moe", Op(world))
    loaded(world)
    assert step(world, ROWS) == [None] * TP
    assert len(plugin.AFTER_STEP) == 1 and step_checks() == []
    change(world)
    update_that_stops(world)
    for _ in range(2):
        (check,) = step_checks()
        with pytest.raises(RuntimeError, match=STOPPED):
            check()


def test_a_later_load_that_refills_the_replicas_lets_the_steps_run_again(world, monkeypatch):
    """Until then a step's experts raise before a kernel is handed the replicas; after it they are their owners'
    weights again, checked, and nothing stops a step any more."""
    op = Op(world)
    monkeypatch.setattr(api, "muse_spark_moe", op)
    loaded(world)
    assert step(world, ROWS) == [None] * TP
    gathers_that_come_back_wrong(world)
    update_that_stops(world)
    calls = len(op.calls)
    with pytest.raises(RuntimeError, match=STOPPED):
        step(world, ROWS)
    assert len(op.calls) == calls and len(step_checks()) == 1
    world.spoil = None
    loaded(world)
    assert step_checks() == []
    assert step(world, ROWS) == [None] * TP
    assert world.held()


def test_a_refill_that_raises_on_the_way_stops_the_steps_too(world, monkeypatch):
    """A gather that fails leaves replicas part old and part new where steps have run with them: the error goes
    on to vLLM, and the steps stop as after a refill that does not check out."""
    monkeypatch.setattr(api, "muse_spark_moe", Op(world))
    loaded(world)
    assert step(world, ROWS) == [None] * TP
    world.broken = True

    def hooked(rank):
        with pytest.raises(OSError, match="the gather broke"):
            LOADED(SimpleNamespace(model=world.model(rank)))

    world.run(hooked)
    (check,) = step_checks()
    with pytest.raises(RuntimeError, match="were not refilled .* steps have run with them"):
        check()


def test_dropped_replicas_are_freed(world, monkeypatch):
    """The ops decline a layer's step, so the experts' route keeps the layer's tensors for its next steps; then a
    reload leaves the layers with other weight tensors and the ranks drop the replicas. Nothing holds their memory
    after that."""
    monkeypatch.setattr(
        api,
        "muse_spark_moe",
        Op(world, declines={(rank, ROWS): FallbackReason.DISABLED for rank in range(TP)}),
    )
    loaded(world)
    assert step(world, ROWS) == [VLLMS] * TP
    replicas = [weakref.ref(tensor) for tensor in replica_tensors(world)]
    another_weight_tensor(world)
    loaded(world)
    assert not world.held()
    gc.collect()
    assert [tensor() for tensor in replicas] == [None] * 2 * TP


def test_where_every_rank_serves_a_step_the_op_gets_the_replicas(world, monkeypatch):
    """The ranks agree at a row count's first step and check what the kernel does with the replicas there, on rows
    of the check's own: the op is called with them, and once more with each rank's own experts alone. The row
    count's next step is one call, with the replicas, and nothing is agreed again."""
    op = Op(world, writes=shared_out(e2=0, e0=7))
    monkeypatch.setattr(api, "muse_spark_moe", op)
    loaded(world)
    assert step(world, ROWS) == [None] * TP
    assert handed(world, op, ROWS) == FIRST_STEP
    agreed = world.collectives
    op.calls.clear()
    assert step(world, ROWS) == [None] * TP
    assert handed(world, op, ROWS) == [WITH] and world.collectives == agreed


def test_the_first_steps_check_is_on_routes_the_ranks_share_out(world, monkeypatch, caplog):
    """A capture's warm-up hands rows of zeros, and a step's routes may fall evenly on the ranks: the check's two
    calls get rows of its own that are not zeros and routes that leave some ranks' experts idle, the same on every
    rank, each row to experts apart. The kernel's summed routes are each rank's own bit for bit, and the ranks say
    so, with the kernel that serves the row count and whether it reads the replicas."""
    kernel = types.ModuleType(f"{KERNEL}.kernel")
    kernel.REPLICAS = "_aklr_expert_replicas"
    monkeypatch.setitem(sys.modules, kernel.__name__, kernel)
    op = Op(world, writes=shared_out(e2=0, e0=7))
    monkeypatch.setattr(api, "muse_spark_moe", op)
    loaded(world)
    with caplog.at_level(logging.DEBUG):
        assert step(world, ROWS) == [None] * TP
    for rank in range(TP):
        (_, _, _, rows, ids), *check = [call for call in op.calls if call[0] == rank]
        assert not rows.any()
        for _, _, _, check_rows, check_ids in check:
            assert check_rows.shape == rows.shape and bool(check_rows.any(-1).all())
            assert check_ids.dtype == ids.dtype
            # each row to two experts, among experts 0, 1, 2, 4 and 6: of ranks 0 to 3, none of ranks 4 to 7
            assert check_ids.tolist() == [[0, 1], [1, 2], [2, 4], [4, 6]]
    assert (
        said(caplog, "least inf dB", "3 of them by the rank before their expert's owner", level=logging.DEBUG)
        == TP
    )
    assert said(caplog, f"served by the kernel of {KERNEL}, which reads them", level=logging.DEBUG) == TP


@pytest.mark.parametrize(
    "broken",
    [
        {"writes": shared_out(e2=())},
        {"writes": shared_out(e2=(0, 1))},
        {"writes": shared_out(e2=0), "wrong": [0]},
    ],
    ids=["a_route_no_rank_computes", "a_route_two_ranks_compute", "a_replica_that_is_not_its_owners"],
)
def test_experts_shared_out_that_are_not_each_ranks_own_stop_the_replicas_for_the_row_count(
    world, monkeypatch, caplog, broken
):
    """The step is computed again by each rank's own experts, and no rank is handed the replicas at that row
    count again: every rank calls the op with the layer's weights alone, and the ranks agree on nothing more."""
    op = Op(world, **broken)
    monkeypatch.setattr(api, "muse_spark_moe", op)
    loaded(world)
    with caplog.at_level(logging.WARNING):
        assert step(world, ROWS) == [None] * TP
    assert handed(world, op, ROWS) == [*FIRST_STEP, ALONE]
    assert said(caplog, f"differ from each rank's own at {ROWS} rows", "each rank computes its own") == TP
    agreed = world.collectives
    op.calls.clear()
    assert step(world, ROWS) == [None] * TP
    assert handed(world, op, ROWS) == [ALONE] and world.collectives == agreed
    assert world.held()


def test_a_row_count_first_reached_in_a_capture_is_not_captured_with_the_replicas(world, monkeypatch):
    """The op's dispatcher would serve the call inside the capture (another layout of the row count ran eagerly):
    the row count's check has not run, so the step is vLLM's on every rank, with no collective. Once an eager step
    has checked it, a capture runs the op with the replicas."""
    op = Op(world, writes=shared_out(e2=0))
    monkeypatch.setattr(api, "muse_spark_moe", op)
    loaded(world)
    before = world.collectives
    world.capturing = True
    assert step(world, ROWS) == [VLLMS] * TP
    assert op.calls == [] and world.collectives == before
    world.capturing = False
    assert step(world, ROWS) == [None] * TP
    assert handed(world, op, ROWS) == FIRST_STEP
    op.calls.clear()
    world.capturing = True
    assert step(world, ROWS) == [None] * TP
    assert handed(world, op, ROWS) == [WITH]


def test_above_the_rows_the_kernels_share_at_a_step_is_each_ranks_own(world, monkeypatch):
    """muse_spark_moe's kernels share a step's experts out at up to 512 rows. A larger step (a part of a prompt)
    gets the layer's weights alone, on each rank's own dispatcher's word: nothing is agreed or checked for it."""
    op = Op(world, writes=shared_out(e2=0))
    monkeypatch.setattr(api, "muse_spark_moe", op)
    loaded(world)
    before = world.collectives
    assert step(world, 513) == [None] * TP
    assert handed(world, op, 513) == [ALONE] and world.collectives == before
    # the routes of the rank's own experts: parked with the experts' mask
    assert all(world.runners[rank, 1].parked_mask is world.experts(rank, 1).expert_mask for rank in range(TP))
    assert step(world, 512) == [None] * TP
    assert handed(world, op, 512) == FIRST_STEP
    # the routes of whichever experts the kernel left the rank: parked alone
    assert all(world.runners[rank, 1].parked_mask is None for rank in range(TP))


def test_where_a_ranks_dispatcher_declines_no_rank_calls_the_op(world, monkeypatch):
    """A kernel that shares the experts out counts on every rank doing so, and what follows a declined op is to be
    the same on every rank. One rank's dispatcher declines the row count: the step is vLLM's on every rank, as are
    the row count's next steps, with nothing agreed again. The replicas stay beside the layer's weights for the row
    counts every rank serves."""
    op = Op(world, declines={(3, ROWS): FallbackReason.NOT_MEASURED})
    monkeypatch.setattr(api, "muse_spark_moe", op)
    loaded(world)
    assert step(world, ROWS) == [VLLMS] * TP
    agreed = world.collectives
    assert step(world, ROWS) == [VLLMS] * TP
    assert op.calls == [] and world.collectives == agreed
    assert world.held()
    assert step(world, OTHER_ROWS) == [None] * TP
    assert handed(world, op, OTHER_ROWS) == FIRST_STEP


def test_a_rank_that_declines_another_row_count_still_decides_it_with_the_others(world, monkeypatch):
    """The layer's experts ran with the replicas at one row count. At another, one rank's dispatcher declines:
    that rank too reaches the ranks' agreement (the others would wait for it), and the step is vLLM's on every
    rank."""
    op = Op(world, declines={(6, OTHER_ROWS): FallbackReason.NO_WORKLOAD})
    monkeypatch.setattr(api, "muse_spark_moe", op)
    loaded(world)
    assert step(world, ROWS) == [None] * TP
    op.calls.clear()
    assert step(world, OTHER_ROWS) == [VLLMS] * TP
    assert op.calls == []


@pytest.mark.parametrize(
    "declining",
    [range(TP), [4]],
    ids=["every_rank", "one_rank"],
)
def test_a_capture_before_a_row_counts_first_eager_step_is_decided_again(world, monkeypatch, declining):
    """Inside a graph capture a Point that never ran outside one is not served: the step is vLLM's on every rank,
    and the row count's next step, an eager one, is agreed anew."""
    op = Op(world, declines={(rank, ROWS): FallbackReason.NOT_WARMED for rank in declining})
    monkeypatch.setattr(api, "muse_spark_moe", op)
    loaded(world)
    assert step(world, ROWS) == [VLLMS] * TP
    assert op.calls == []
    op.declines.clear()
    assert step(world, ROWS) == [None] * TP
    assert handed(world, op, ROWS) == FIRST_STEP


def test_the_owned_routes_op_one_rank_declines_leaves_the_step_to_the_other_op_on_every_rank(
    world, monkeypatch
):
    """At a prefill step's row count one rank's dispatcher declines the owned-routes op: no rank calls it, and
    every rank asks muse_spark_moe, which the ranks agree on in turn."""
    owning = Op(world, declines={(1, OWNED_ROWS): FallbackReason.NOT_QUALIFIED}, writes=[0] * EXPERTS)
    zeroing = Op(world)
    monkeypatch.setattr(api, "muse_spark_moe_owned", owning)
    monkeypatch.setattr(api, "muse_spark_moe", zeroing)
    loaded(world)
    assert step(world, OWNED_ROWS) == [None] * TP
    assert owning.calls == [] and handed(world, zeroing, OWNED_ROWS) == FIRST_STEP
    # every route is written: they are parked alone, for vLLM's finalize to read them all
    assert all(world.runners[rank, 1].parked_mask is None for rank in range(TP))


def test_a_rank_that_declines_a_call_the_ranks_agreed_to_serve_ends_the_step(world, monkeypatch):
    """The other ranks have shared the step's experts out with it: its routes would stay uncomputed."""
    op = Op(world, refuses={(2, ROWS): FallbackReason.NOT_MEASURED})
    monkeypatch.setattr(api, "muse_spark_moe", op)
    loaded(world)
    with pytest.raises(
        RuntimeError, match=r"declines \(not_measured\) a call every TP rank's agreed to serve"
    ):
        step(world, ROWS)


def parked_experts(world):
    """The experts in the mask each rank parked for vLLM's finalize at layer 1's last step."""
    return {rank: world.runners[rank, 1].parked_mask.nonzero().flatten().tolist() for rank in range(TP)}


# the experts of a six-row step's routes (0 to 11) by the rank that owns them
OWN_EXPERTS = {rank: [2 * rank, 2 * rank + 1] if rank < 6 else [] for rank in range(TP)}


def test_a_prefill_step_parks_the_experts_each_rank_wrote(world, monkeypatch, caplog):
    """The owned-routes op shares a step's routes out by whole experts: rank 1 leaves its expert 2 to rank 0, and
    rank 0 its expert 0 to rank 7. What a rank parks for vLLM's finalize is the mask of the experts it wrote this
    step, not aiter's mask of its own; an expert no row routes to is in no rank's.

    The row count's first step is checked on the step's own routes: the ranks exchange which each wrote, every
    route is one rank's, and the routes a rank wrote for the next rank's experts hold what their owner writes for
    them. For that the step is computed again with each rank's own experts, which is what that step parks."""
    op = Op(world, writes=shared_out(e2=0, e0=7))
    monkeypatch.setattr(api, "muse_spark_moe_owned", op)
    monkeypatch.setattr(api, "muse_spark_moe", Op(world))
    loaded(world)
    # the six rows' routes: experts 0 to 11
    with caplog.at_level(logging.DEBUG):
        assert step(world, OWNED_ROWS) == [None] * TP
    assert handed(world, op, OWNED_ROWS) == [WITH, ALONE]
    assert parked_experts(world) == OWN_EXPERTS
    assert (
        said(
            caplog,
            "each of the 12 routes is written by one rank",
            "2 of them by the rank before their expert's owner; 2 of those against their owner's, least inf dB",
            level=logging.DEBUG,
        )
        == TP
    )
    # checked once
    agreed = world.collectives
    op.calls.clear()
    assert step(world, OWNED_ROWS) == [None] * TP
    assert handed(world, op, OWNED_ROWS) == [WITH] and world.collectives == agreed
    wrote = parked_experts(world)
    assert wrote == {0: [1, 2], 1: [3], 2: [4, 5], 3: [6, 7], 4: [8, 9], 5: [10, 11], 6: [], 7: [0]}
    assert all(world.runners[rank, 1].parked_mask.shape == (EXPERTS + 1,) for rank in range(TP))
    # vLLM's finalize takes its expert map from that mask: each expert the rank wrote, in order, else -1
    maps = [FINALIZE_IMPL(world.runners[rank, 1]).take_route_expert_map().tolist() for rank in (0, 6, 7)]
    assert maps == [[-1, 0, 1] + [-1] * 14, [-1] * 17, [0] + [-1] * 16]


@pytest.mark.parametrize(
    "kernel",
    [
        {"writes": shared_out(e2=())},
        {"writes": shared_out(e2=(0, 1))},
        {"writes": shared_out(e2=0), "wrong": [0]},
    ],
    ids=["a_route_no_rank_writes", "a_route_two_ranks_write", "a_replica_that_is_not_its_owners"],
)
def test_a_prefill_step_shared_out_that_is_not_each_ranks_own_is_each_ranks_own_from_then_on(
    world, monkeypatch, caplog, kernel
):
    """The step is computed again, each rank writing the routes to its own experts, which is what it parks; no
    rank is handed the replicas at that row count again. The last case: every route is one rank's, and rank 0
    writes rank 1's expert 2 from its replica with other values than rank 1 does."""
    op = Op(world, **kernel)
    monkeypatch.setattr(api, "muse_spark_moe_owned", op)
    monkeypatch.setattr(api, "muse_spark_moe", Op(world))
    loaded(world)
    with caplog.at_level(logging.WARNING):
        assert step(world, OWNED_ROWS) == [None] * TP
    assert handed(world, op, OWNED_ROWS) == [WITH, ALONE]
    assert (
        said(caplog, f"differ from each rank's own at {OWNED_ROWS} rows", "each rank computes its own") == TP
    )
    assert parked_experts(world) == OWN_EXPERTS
    agreed = world.collectives
    op.calls.clear()
    assert step(world, OWNED_ROWS) == [None] * TP
    assert handed(world, op, OWNED_ROWS) == [ALONE] and world.collectives == agreed


@pytest.mark.parametrize(
    ("kernel", "first_step"),
    [({"writes": shared_out()}, [WITH]), ({"writes": shared_out(e2=0), "blank": True}, [WITH, ALONE])],
    ids=["no_route_leaves_its_experts_owner", "rows_whose_routes_are_zeros"],
)
def test_a_prefill_step_with_nothing_to_compare_leaves_the_row_count_to_its_next_step(
    world, monkeypatch, caplog, kernel, first_step
):
    """Routes that fall on the ranks evenly share nothing out, and a warm-up's rows are no model's: the step's
    values say nothing of the replicas. It parks each rank's own experts, and the next step is checked."""
    op = Op(world, **kernel)
    monkeypatch.setattr(api, "muse_spark_moe_owned", op)
    monkeypatch.setattr(api, "muse_spark_moe", Op(world))
    loaded(world)
    with caplog.at_level(logging.WARNING):
        assert step(world, OWNED_ROWS) == [None] * TP
        assert handed(world, op, OWNED_ROWS) == first_step
        assert parked_experts(world) == OWN_EXPERTS
        # the kernel now shares rank 1's expert 2 out to rank 0, on rows of a model
        op.calls.clear()
        op.writes, op.blank = shared_out(e2=0), False
        assert step(world, OWNED_ROWS) == [None] * TP
        assert handed(world, op, OWNED_ROWS) == [WITH, ALONE]
    assert said(caplog, "differ from each rank's own") == 0
    op.calls.clear()
    assert step(world, OWNED_ROWS) == [None] * TP
    assert handed(world, op, OWNED_ROWS) == [WITH]
    assert parked_experts(world)[0] == [0, 1, 2] and parked_experts(world)[1] == [3]


def test_without_replicas_a_step_is_each_ranks_own(world, monkeypatch):
    """With the switch off the ops get the layer's weights as vLLM holds them, the ranks agree on nothing, and the
    owned-routes op's routes are parked with aiter's mask."""
    monkeypatch.setenv("AKLR_DISABLE", SWITCH)
    env.reset_cache()
    zeroing, owning = Op(world, writes=shared_out()), Op(world, writes=shared_out())
    monkeypatch.setattr(api, "muse_spark_moe", zeroing)
    monkeypatch.setattr(api, "muse_spark_moe_owned", owning)
    loaded(world)
    before = world.collectives
    assert step(world, ROWS) == [None] * TP and step(world, OWNED_ROWS) == [None] * TP
    assert handed(world, zeroing, ROWS) == [ALONE] and handed(world, owning, OWNED_ROWS) == [ALONE]
    assert world.collectives == before
    assert all(world.runners[rank, 1].parked_mask is world.experts(rank, 1).expert_mask for rank in range(TP))


def test_forgetting_lets_a_layers_next_step_be_decided_anew_and_keeps_nothing_of_the_model(
    world, monkeypatch
):
    """The routes remember, by layer and row count, what the ops answered, and each layer's tensors: after
    ``forget`` a step the ops declined is asked again, and nothing the routes kept holds a dropped model's
    weights or their replicas."""
    op = Op(world, declines={(rank, ROWS): FallbackReason.DISABLED for rank in range(TP)})
    monkeypatch.setattr(api, "muse_spark_moe", op)
    loaded(world)
    assert step(world, ROWS) == [VLLMS] * TP and step(world, ROWS) == [VLLMS] * TP
    op.declines.clear()
    api.forget()
    assert step(world, ROWS) == [None] * TP
    assert handed(world, op, ROWS) == FIRST_STEP
    replicas = [weakref.ref(tensor) for tensor in replica_tensors(world)]
    api.forget()
    op.calls.clear()
    world.models.clear()
    world.runners.clear()
    gc.collect()
    assert [tensor() for tensor in replicas] == [None] * 2 * TP


def test_a_layer_of_the_same_shapes_and_another_layout_fact_is_decided_on_its_own(world, monkeypatch):
    """The op's dispatcher serves shuffled weights alone. Layers 1 and 2 have the same shapes, strides and dtypes;
    layer 1's weights are shuffled, layer 2's are not: layer 1's verdict is not layer 2's, whose step is vLLM's on
    every rank, as without replicas."""
    op = Op(world, shuffled=True)
    monkeypatch.setattr(api, "muse_spark_moe", op)
    for rank in range(TP):
        world.experts(rank, 1).w13_weight.is_shuffled = True
    loaded(world)
    assert step(world, ROWS, layer=1) == [None] * TP
    assert step(world, ROWS, layer=2) == [VLLMS] * TP
    assert handed(world, op, ROWS) == FIRST_STEP


def test_a_layer_with_other_scalars_is_agreed_and_checked_on_its_own(world, monkeypatch):
    op = Op(world)
    monkeypatch.setattr(api, "muse_spark_moe", op)
    loaded(world)
    assert step(world, ROWS) == [None] * TP
    agreed = world.collectives
    assert step(world, ROWS, eps=1e-5) == [None] * TP
    assert handed(world, op, ROWS) == 2 * FIRST_STEP and world.collectives > agreed


def test_routes_off_the_dispatchers_alignment_reach_the_op_as_a_copy_on_every_rank(world, monkeypatch):
    """A dispatcher declines an operand by its address, which a rank has alone: what the ranks agree on is the call
    with every plain operand at an address a dispatcher takes."""
    op = Op(world)
    monkeypatch.setattr(api, "muse_spark_moe", op)
    loaded(world)
    routes = (torch.arange(1 + ROWS * TOPK, dtype=torch.int32) % EXPERTS)[1:].view(ROWS, TOPK)
    assert routes.data_ptr() % 16
    assert step(world, ROWS, topk_ids=routes) == [None] * TP
    for rank in range(TP):
        _, _, _, _, ids = next(call for call in op.calls if call[0] == rank)
        assert ids.data_ptr() % 16 == 0 and torch.equal(ids, routes)


def test_the_weights_alone_carry_the_layout_facts_of_the_layers_weights(world, monkeypatch):
    """What a dispatcher reads on ``w13_weight`` beside its values (``is_shuffled``) is on the tensor an op gets
    without the replicas, which has no replicas."""
    op = Op(world, shuffled=True)
    monkeypatch.setattr(api, "muse_spark_moe", op)
    for rank in range(TP):
        world.experts(rank, 1).w13_weight.is_shuffled = True
    loaded(world)
    assert step(world, 513) == [None] * TP
    assert handed(world, op, 513) == [ALONE]
