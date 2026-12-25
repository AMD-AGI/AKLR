# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's row-sharded prefill step (``row_shard``): when it shards, and that a sharded step computes on every rank
what the unsharded one computes.

Eight threads stand in for the TP group's ranks. Their reduce adds the ranks' tensors in rank order, rounding to bf16
after each add, as RCCL's direct reduce does, for the all-reduce and the reduce-scatter alike. The decoder stand-in
keeps vLLM 0.35.0's order of calls (``KimiLinearModel.forward``, ``KimiDecoderLayer.forward_attn_residual``) and runs
the routes themselves: the residual read, o_proj's and the latent-MoE tail's partial sums, the draft's layers."""

import sys
import threading
import types
from types import SimpleNamespace

import pytest
import torch

from aklr.core.contract.registry import ContractRegistry
from aklr.core.runtime.dispatch import DispatcherRegistry, DispatchTable, FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.kimi_k3 import prefill_ar, row_shard
from aklr.plugins.vllm.models.kimi_k3.attn_res import api as attn_res_api
from aklr.plugins.vllm.models.kimi_k3.attn_res.contract import KIMI_K3_ATTN_RES, KIMI_K3_ATTN_RES_FP8
from aklr.plugins.vllm.models.kimi_k3.latent_moe import api as latent_api

TP, ROWS, HIDDEN, LATENT, BLOCK, LAYERS = 8, 8 * 256, 32, 8, 2, 6  # 256 rows a rank, the fewest that shard
BF16 = torch.bfloat16
RANK = threading.local()
READ_ROWS = []  # the rows of every residual read a rank ran
_VLLM = "vllm.models.kimi_k3.amd"
_MODEL = f"{_VLLM}.linear.KimiLinearModel"
_LAYER = f"{_VLLM}.linear.KimiDecoderLayer"


def route(callee):
    (declared,) = (r.route for r in hook.routes() if r.callee == callee)
    return declared


ADD_HIDDEN_STATE = route(f"{_MODEL}._maybe_add_hidden_state")
ATTN_RESIDUAL_LAYER = route(f"{_LAYER}.forward_attn_residual")
RUN_SELF_ATTN = route(f"{_LAYER}._run_self_attn")
RESIDUAL_READ = route(f"{_VLLM}.linear.attn_res")
TAIL = route(f"{_VLLM}.latent_moe_runner.ROCmLatentMoERunner._shard_up_proj_tail")


class Ranks:
    """The TP group: every collective meets the eight threads and logs itself for this rank."""

    world_size = TP
    cpu_group = None

    def __init__(self):
        self.barrier = threading.Barrier(TP, timeout=60)
        self.slots = [None] * TP
        self.log = [[] for _ in range(TP)]
        pynccl = SimpleNamespace(
            disabled=False,
            all_gather=self._all_gather_into,
            all_reduce=self.all_reduce,
            reduce_scatter=self._reduce_scatter_into,
            broadcast=self._broadcast,
        )
        self.device_communicator = SimpleNamespace(qr_comm=None, aiter_ar_comm=None, pynccl_comm=pynccl)

    @property
    def rank_in_group(self):
        return RANK.rank

    def _meet(self, x, kind):
        self.log[RANK.rank].append((kind, tuple(x.shape)))
        self.slots[RANK.rank] = x.clone()
        self.barrier.wait()
        parts = list(self.slots)
        self.barrier.wait()
        return parts

    @staticmethod
    def _sum(parts):
        total = parts[0].clone()
        for part in parts[1:]:
            total = total + part
        return total

    def all_reduce(self, x):
        return self._sum(self._meet(x, "all_reduce"))

    def reduce_scatter(self, x, dim):
        assert dim == 0
        own = x.shape[0] // TP
        parts = self._meet(x, "reduce_scatter")
        return self._sum([part[RANK.rank * own : (RANK.rank + 1) * own] for part in parts])

    def _all_gather_into(self, out, x):
        assert x.is_contiguous() and out.is_contiguous() and len(out) == TP * len(x)
        out.copy_(torch.cat(self._meet(x, "all_gather")))

    def _reduce_scatter_into(self, out, x):
        assert x.is_contiguous() and out.is_contiguous() and len(x) == TP * len(out)
        out.copy_(self.reduce_scatter(x, 0))

    def _broadcast(self, tensor, src):
        assert tensor.is_contiguous()
        tensor.copy_(self._meet(tensor, "broadcast")[src])


@pytest.fixture
def tp(monkeypatch):
    group = Ranks()
    for contract in (
        KIMI_K3_ATTN_RES,
        KIMI_K3_ATTN_RES_FP8,
    ):  # no kernel serves a read unless a test lists them
        monkeypatch.setattr(DispatcherRegistry.default().dispatcher(contract), "table", None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    envs = types.ModuleType("vllm.envs")
    envs.VLLM_BATCH_INVARIANT = False
    envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS = 300
    vllm = types.ModuleType("vllm")
    vllm.envs = envs
    distributed = types.ModuleType("vllm.distributed")
    distributed.get_tp_group = lambda: group
    distributed.get_pp_group = lambda: SimpleNamespace(world_size=1)
    distributed.tensor_model_parallel_all_reduce = group.all_reduce
    distributed.get_tensor_model_parallel_rank = lambda: RANK.rank
    distributed.get_tensor_model_parallel_world_size = lambda: TP
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.envs", envs)
    monkeypatch.setitem(sys.modules, "vllm.distributed", distributed)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # eight ranks' threads each with torch's own pool would fight over the cores

    class Step(threading.local):
        rows, full_layers, full_moe, pending = 0, frozenset(), False, None

    monkeypatch.setattr(row_shard, "STEP", Step())
    yield group
    torch.set_num_threads(threads)


def random(*shape, seed):
    return (torch.randn(*shape, generator=torch.Generator().manual_seed(seed)) / shape[-1] ** 0.5).to(BF16)


def times(x, weight):
    return (x.float() @ weight.float()).to(BF16)


def read(prefix, delta, blocks, norm_weight, qk_weight, output_norm_weight, num_blocks, block_write_idx, eps,
         output_norm_eps, quant_dtype):  # fmt: skip
    """A residual read with vLLM's effects, row by row: the addend into the stream, a new block's stream into the
    bank, then a softmax mix of the blocks and the stream."""
    READ_ROWS.append(len(prefix))
    if delta is not None:
        prefix.add_(delta)
    if block_write_idx >= 0:
        blocks[:, block_write_idx].copy_(prefix)
    valid = num_blocks + (block_write_idx >= 0)
    stack = torch.cat((blocks[:, :valid], prefix[:, None]), dim=1).float()
    score = torch.softmax((stack * qk_weight.float()).sum(-1), -1)
    out = (score[..., None] * stack).sum(1)
    if output_norm_weight is not None:
        out = out * output_norm_weight.float()
    out = out.to(BF16)
    if quant_dtype is None:
        return out
    scale = out.float().abs().amax(-1, keepdim=True).clamp_min(1e-6) / 448
    return (out.float() / scale).to(quant_dtype), scale


def residual_op(quant):
    """AKLR's residual read op as the route calls it, running ``read``."""

    def op(prefix, bank, score_norm_weight, score_proj_weight, *, n_valid_rows, write_bank, addend, norm_weight,
           score_eps, norm_eps):  # fmt: skip
        idx = n_valid_rows if write_bank else -1
        args = (prefix, addend, bank, score_norm_weight, score_proj_weight, norm_weight, n_valid_rows, idx)
        return read(*args, score_eps, norm_eps, quant)

    return op


def vllms_read(prefix, delta, blocks, norm_weight, qk_weight, output_norm_weight, num_blocks, block_write_idx, eps,
               output_norm_eps, *, quant_dtype=None):  # fmt: skip
    """vLLM's own ``attn_res``, running ``read``."""
    args = (prefix, delta, blocks, norm_weight, qk_weight, output_norm_weight, num_blocks, block_write_idx)
    return read(*args, eps, output_norm_eps, quant_dtype)


class Serves:
    """A dispatch table's runnables holding every Point, or none, and listing none."""

    def __init__(self, serves):
        self.serves = serves

    def __contains__(self, key):
        return self.serves

    def __iter__(self):
        return iter(())


def reads_table(serves):
    """A DispatcherRegistry whose tables say AKLR serves every read's Point, or none."""
    table = SimpleNamespace(fast_key=lambda call: (), match_key=lambda key: key, runnables=Serves(serves))
    registry = SimpleNamespace(dispatcher=lambda contract: SimpleNamespace(table=table))
    return SimpleNamespace(default=lambda: registry)


class Quantized:
    """vLLM's QuantizedActivation: the fp8 read, its scale and the shape it stands for."""

    def __init__(self, data, scale, orig_shape):
        self.data, self.scale, self.orig_shape = data, scale, orig_shape


class Layer:
    """vLLM's KimiDecoderLayer with attention residuals, on this rank's weights."""

    def __init__(self, idx, rank, quant):
        self.layer_idx, self.quant = idx, quant
        self.is_block_write_layer = idx % BLOCK == 0
        self.block_write_idx = idx // BLOCK
        self.prev_valid_blocks = (idx + BLOCK - 1) // BLOCK
        seed = 1000 * idx
        self.qk = random(HIDDEN, seed=seed + 1) * 4
        self.norm = random(HIDDEN, seed=seed + 2) * 4
        self.o = random(HIDDEN, HIDDEN, seed=seed + 100 + rank)
        o_proj = SimpleNamespace(
            reduce_results=True, tp_size=TP, output_size=HIDDEN, params_dtype=BF16, bias=None
        )
        self.self_attn = SimpleNamespace(o_proj=o_proj)
        self.down = random(HIDDEN, LATENT, seed=seed + 200 + rank)
        self.shared = random(HIDDEN, HIDDEN, seed=seed + 300 + rank)
        transform = SimpleNamespace(
            norm=Norm(random(LATENT, seed=seed + 3) * 2),
            up_proj=SimpleNamespace(weight=random(HIDDEN // TP, LATENT, seed=seed + 400 + rank)),
        )
        config = SimpleNamespace(is_sequence_parallel=False, skip_final_all_reduce=False, tp_size=TP)
        self.runner = SimpleNamespace(
            routed_output_transform=transform,
            _up_proj_preshard=True,
            _up_proj_shard_size=HIDDEN // TP,
            moe_config=config,
            _maybe_reduce_final_output=final_reduce,
        )

    def attention(self, positions, hidden_states):
        if isinstance(hidden_states, Quantized):
            hidden_states = (hidden_states.data.float() * hidden_states.scale).to(BF16)
        partial = times(hidden_states, self.o)
        o_proj = self.self_attn.o_proj
        return (
            sys.modules["vllm.distributed"].get_tp_group().all_reduce(partial)
            if o_proj.reduce_results
            else partial
        )

    def mlp(self, x):
        distributed = sys.modules["vllm.distributed"]
        if self.layer_idx == 0:  # the dense MLP
            return distributed.tensor_model_parallel_all_reduce(times(x, self.shared))
        fused, shared = times(x, self.down), times(x, self.shared)
        out = TAIL(self.runner, fused, shared, None)
        if not isinstance(out, FallbackReason):
            return out
        transform = self.runner.routed_output_transform  # vLLM's own tail
        latent = transform.norm(distributed.tensor_model_parallel_all_reduce(fused))
        cols = slice(RANK.rank * (HIDDEN // TP), (RANK.rank + 1) * (HIDDEN // TP))
        shared[:, cols].addmm_(latent, transform.up_proj.weight.t())
        return final_reduce(shared, None, output_is_reduced=False)


class Norm:
    variance_epsilon = 1e-5

    def __init__(self, weight):
        self.weight = weight

    def __call__(self, x):
        return (x.float() * self.weight.float()).to(BF16)


def final_reduce(states, trunc_size, output_is_reduced):
    return (
        states
        if output_is_reduced
        else sys.modules["vllm.distributed"].tensor_model_parallel_all_reduce(states)
    )


def residual_read(layer, prefix, blocks, num_blocks, delta, *, block_write_idx=-1, final=False, quant=None):
    output_norm = None if final else layer.norm
    args = (prefix, delta, blocks, layer.norm, layer.qk, output_norm, num_blocks, block_write_idx, 1e-5, 1e-5)
    return RESIDUAL_READ(*args, quant_dtype=quant)


def vllms_layer(self, positions, hidden_states, block_residual, prefix_delta):
    prefix = hidden_states
    hidden_states = residual_read(
        self,
        prefix,
        block_residual,
        self.prev_valid_blocks,
        prefix_delta,
        block_write_idx=self.block_write_idx if self.is_block_write_layer else -1,
        quant=self.quant,
    )
    if self.quant is not None:
        hidden_states = Quantized(*hidden_states, prefix.shape)
    if self.is_block_write_layer:
        prefix = None
    attended = RUN_SELF_ATTN(self, positions, hidden_states)
    if isinstance(attended, FallbackReason):
        attended = self.attention(positions, hidden_states)
    if prefix is None:
        prefix, prefix_delta = attended, None
    else:
        prefix_delta = attended
    valid = self.prev_valid_blocks + self.is_block_write_layer
    hidden_states = residual_read(self, prefix, block_residual, valid, prefix_delta)
    return prefix, block_residual, self.mlp(hidden_states)


def vllms_add_hidden_state(self, aux_hidden_states, layer_idx, hidden_states, residual):
    if layer_idx in self.aux_hidden_state_layers:
        aux_hidden_states.append(hidden_states.clone())
    return aux_hidden_states


def vllms_forward(model, hidden_states):
    aux = ADD_HIDDEN_STATE(model, [], 0, hidden_states, None)
    bank = hidden_states.new_zeros(len(hidden_states), -(-LAYERS // BLOCK), HIDDEN)
    delta = None
    for layer_idx, layer in enumerate(model.layers):
        hidden_states, bank, delta = ATTN_RESIDUAL_LAYER(layer, None, hidden_states, bank, delta)
        if layer_idx + 1 in model.aux_hidden_state_layers:
            ADD_HIDDEN_STATE(model, aux, layer_idx + 1, hidden_states + delta, None)
    last = model.layers[-1]
    out = residual_read(last, hidden_states, bank, bank.shape[1], delta, final=True)
    return out, aux


def run(tp, monkeypatch, *, sharded, aux=(2, 3), quant=None, ours=True, rows=ROWS):
    """Every rank's (output, the draft's hidden states) of one forward, and its collectives."""
    originals = {
        ADD_HIDDEN_STATE: vllms_add_hidden_state,
        ATTN_RESIDUAL_LAYER: vllms_layer,
    }
    monkeypatch.setattr(row_shard, "original", originals.__getitem__)
    monkeypatch.setattr(prefill_ar, "original", lambda route: Layer.attention)
    monkeypatch.setattr(attn_res_api, "kimi_k3_attn_res", residual_op(None))
    monkeypatch.setattr(attn_res_api, "kimi_k3_attn_res_fp8", residual_op(torch.float8_e4m3fn))
    monkeypatch.setattr(attn_res_api, "original", lambda route: vllms_read)
    monkeypatch.setattr(
        attn_res_api, "DispatcherRegistry", reads_table(ours)
    )  # whether the whole step's are AKLR's
    declines = SimpleNamespace(serving=lambda *args, **kwargs: FallbackReason.NO_WORKLOAD)
    monkeypatch.setattr(latent_api, "kimi_k3_latent_up_proj", declines)
    monkeypatch.setattr(prefill_ar, "row_sharding", lambda: sharded)
    for log in tp.log:
        log.clear()
    results, errors = [None] * TP, []

    def rank_forward(rank):
        RANK.rank = rank
        try:
            model = SimpleNamespace(
                config=SimpleNamespace(attn_res_block_size=BLOCK),
                layers=[Layer(i, rank, quant) for i in range(LAYERS)],
                aux_hidden_state_layers=aux,
                start_layer=0,
            )
            results[rank] = vllms_forward(model, random(rows, HIDDEN, seed=7) * 4)
            assert row_shard.STEP.rows == 0 and row_shard.STEP.pending is None  # the step left the sharding
        except BaseException as error:  # noqa: BLE001 (re-raised below; the others must not wait for this one)
            errors.append(error)
            tp.barrier.abort()

    threads = [threading.Thread(target=rank_forward, args=(rank,)) for rank in range(TP)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise next((e for e in errors if not isinstance(e, threading.BrokenBarrierError)), errors[0])
    return results, [list(log) for log in tp.log]


@pytest.mark.parametrize("rows", [ROWS, ROWS + 3, ROWS + 7], ids=["eighths", "three_past", "seven_past"])
@pytest.mark.parametrize("ours", [True, False], ids=["aklrs_reads", "vllms_reads"])
@pytest.mark.parametrize("quant", [None, torch.float8_e4m3fn], ids=["bf16", "fp8_attention_input"])
@pytest.mark.parametrize("aux", [(2, 3), (LAYERS,), ()], ids=["inner", "last", "none"])
def test_a_sharded_step_computes_what_the_unsharded_one_does(tp, monkeypatch, aux, quant, ours, rows):
    """Bit for bit on every rank, the draft's hidden states too; the sharded step reduce-scatters what the unsharded
    one all-reduces, all but the dense MLP's, the latents' and the draft layers' MoE outs. Rows past the eighths are
    all-reduced and are the last rank's to read."""
    plain, plain_log = run(tp, monkeypatch, sharded=False, aux=aux, quant=quant, rows=rows)
    READ_ROWS.clear()
    sharded, sharded_log = run(tp, monkeypatch, sharded=True, aux=aux, quant=quant, ours=ours, rows=rows)
    extra = rows % TP
    assert sorted(set(READ_ROWS)) == sorted(
        {rows // TP, rows // TP + extra}
    )  # no rank reads the few rows alone
    for rank in range(TP):
        (out, hidden), (want, want_hidden) = sharded[rank], plain[rank]
        assert torch.equal(out, want) and torch.equal(out, plain[0][0])
        assert len(hidden) == len(want_hidden) == len(aux)
        for ours, theirs in zip(hidden, want_hidden, strict=True):
            assert torch.equal(ours, theirs)
    assert out.shape == (rows, HIDDEN) and out.float().std() > 0
    # every rank takes part in every collective, in one order (a broadcast's rows are the same on all of them)
    full = [log == sharded_log[0] for log in sharded_log] + [log == plain_log[0] for log in plain_log]
    assert all(full)
    kinds = lambda log, kind: [shape for k, shape in log if k == kind]  # noqa: E731
    assert not kinds(plain_log[0], "reduce_scatter") and not kinds(plain_log[0], "all_gather")
    every = LAYERS + 1 + 2 * (LAYERS - 1)  # o_proj, the dense MLP, a latent and a MoE out
    assert len(kinds(plain_log[0], "all_reduce")) == every
    kept = 1 + (LAYERS - 1) + len([i for i in range(1, LAYERS) if i + 1 in aux])
    whole = [shape for shape in kinds(sharded_log[0], "all_reduce") if shape[0] != extra]
    past = [shape for shape in kinds(sharded_log[0], "all_reduce") if shape[0] == extra]
    assert len(whole) == kept
    assert kinds(sharded_log[0], "reduce_scatter") == [(rows - extra, HIDDEN)] * (every - kept)
    assert past == [(extra, HIDDEN)] * (every - kept if extra else 0)
    assert bool(kinds(sharded_log[0], "broadcast")) is bool(extra)


def test_the_routes_are_on_vllms_own_calls():
    callers = {r.route: r.caller for r in hook.routes()}
    assert callers[ADD_HIDDEN_STATE] == f"{_MODEL}.forward"
    assert callers[ATTN_RESIDUAL_LAYER] == f"{_LAYER}.forward"


class Quick:
    disabled = False

    def should_quick_allreduce(self, x):
        return True


class Custom:
    disabled = False

    def should_custom_ar(self, x):
        return True


def takes(tp, monkeypatch, case):
    """Whether a forward that is the sharded one but for ``case`` is sharded."""
    monkeypatch.setattr(prefill_ar, "CODEC", "int4" if case == "codec" else "bf16")
    if case == "disabled":
        monkeypatch.setenv("AKLR_DISABLE", "kimi_k3_all_reduce@1.0")
    config = SimpleNamespace(attn_res_block_size=None if case == "no_attn_res" else 12)
    model = SimpleNamespace(config=config, layers=[])
    rows = ROWS - 1 if case == "narrow" else ROWS  # 255 rows a rank: vLLM's read tiles so few another way
    x = torch.zeros(rows, HIDDEN, dtype=torch.float32 if case == "dtype" else BF16)
    distributed = sys.modules["vllm.distributed"]
    if case == "batch_invariant":
        sys.modules["vllm"].envs.VLLM_BATCH_INVARIANT = True
    if case == "tp":
        monkeypatch.setattr(Ranks, "world_size", 4)
    if case == "pipeline":
        monkeypatch.setattr(distributed, "get_pp_group", lambda: SimpleNamespace(world_size=2))
    comm = tp.device_communicator
    if case == "quick":
        comm.qr_comm = Quick()
    if case == "custom":
        comm.aiter_ar_comm, comm.use_aiter_allreduce = Custom(), True
    if case == "vllms_custom":
        comm.ca_comm = Custom()
    if case == "custom_off":  # aiter's communicator there, its all-reduce not in use
        comm.aiter_ar_comm, comm.use_aiter_allreduce = Custom(), False
    if case == "no_pynccl":
        comm.pynccl_comm.disabled = True
    row_shard.begin_step(model, x)
    return row_shard.sharding(len(x))


@pytest.mark.parametrize("case", [None, "custom_off"])
def test_a_large_bf16_step_over_rccl_is_sharded(tp, monkeypatch, case):
    assert takes(tp, monkeypatch, case)


@pytest.mark.parametrize(
    "case",
    [
        "codec",
        "disabled",
        "no_attn_res",
        "narrow",
        "dtype",
        "batch_invariant",
        "vllms_custom",
        "tp",
        "pipeline",
        "quick",
        "custom",
        "no_pynccl",
    ],  # fmt: skip
)
def test_what_is_not_sharded(tp, monkeypatch, case):
    assert not takes(tp, monkeypatch, case)


_ROW_BYTES = 7168 * 2  # a row of the bf16 stream


@pytest.mark.parametrize(
    "rows, environment, sharded",
    [
        (8704, {}, True),
        (9362, {}, True),  # the last row count within 128 MiB
        (9363, {}, False),
        (10240, {}, False),
        (8704, {"RCCL_DDA_THRESHOLD": str(8704 * _ROW_BYTES)}, True),  # exactly the threshold
        (8704, {"RCCL_DDA_THRESHOLD": str(8703 * _ROW_BYTES)}, False),  # one row over it
        (8704, {"RCCL_DDA_THRESHOLD": str(100 << 20)}, False),  # lowered
        (5120, {"RCCL_DDA_THRESHOLD": str(100 << 20)}, True),
        (10240, {"RCCL_DDA_THRESHOLD": str(10240 * _ROW_BYTES)}, True),  # raised
        (8704, {"RCCL_DDA_THRESHOLD": "128MiB"}, False),
        (8704, {"RCCL_DDA_ENABLE": "0"}, False),
        (8704, {"RCCL_DDA_ENABLE": "1"}, True),
    ],  # fmt: skip
)
def test_a_step_rccl_would_not_reduce_directly_is_not_sharded(tp, monkeypatch, rows, environment, sharded):
    monkeypatch.setattr(prefill_ar, "CODEC", "bf16")
    for name in ("RCCL_DDA_THRESHOLD", "RCCL_DDA_ENABLE"):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    model = SimpleNamespace(config=SimpleNamespace(attn_res_block_size=12), layers=[])
    row_shard.begin_step(model, torch.empty(rows, 7168, dtype=BF16, device="meta"))
    assert row_shard.sharding(rows) is sharded


def committed_reads(monkeypatch, *listed_too: tuple[int, int]):
    """The residual reads' tables as the committed schemas make them; each of ``listed_too`` (rows, more): every
    workload at ``rows`` rows listed at ``more`` rows too, as measured."""
    registry = ContractRegistry.default()
    for contract in (KIMI_K3_ATTN_RES, KIMI_K3_ATTN_RES_FP8):
        loaded, errors = registry.read_schemas(contract.op_package)
        assert not errors, errors
        entries = []
        for path, schema in loaded:
            if schema.contract_id != contract.contract_id:
                continue
            workloads = list(schema.workloads)
            for rows, more in listed_too:
                workloads += [
                    w.model_copy(update={"axes": {**w.axes, "n_tokens": more}})
                    for w in schema.workloads
                    if w.axes["n_tokens"] == rows
                ]
            entries.append((schema, str(path), workloads))
        table = DispatchTable.from_schemas(contract, torch.device("cpu"), entries, min_speedup=1.05)
        monkeypatch.setattr(DispatcherRegistry.default().dispatcher(contract), "table", table)


def begins(monkeypatch, rows: int) -> bool:
    """Whether a Kimi-K3 step of ``rows`` rows starts sharded."""
    monkeypatch.setattr(prefill_ar, "CODEC", "bf16")
    for name in ("RCCL_DDA_THRESHOLD", "RCCL_DDA_ENABLE"):
        monkeypatch.delenv(name, raising=False)
    model = SimpleNamespace(config=SimpleNamespace(attn_res_block_size=12), layers=[None] * 93)
    row_shard.begin_step(model, torch.empty(rows, 7168, dtype=BF16, device="meta"))
    return row_shard.sharding(rows)


@pytest.mark.parametrize(
    "rows, sharded",
    [
        (8192, True),  # AKLR's reads serve 8192 rows and a rank's 1024
        (8704, True),  # and neither 8704 nor 1088
        (7712, True),  # nor 7712 nor 964
        (6144, False),  # they serve 6144 and not 768
        (7680, False),  # nor 960 for 7680
        (7715, True),  # nor 7715, 964 nor 967: a step of a load's decode rows
    ],  # fmt: skip
)
def test_a_step_is_sharded_only_where_its_reads_run_alike_on_a_ranks_rows(tp, monkeypatch, rows, sharded):
    committed_reads(monkeypatch)
    assert begins(monkeypatch, rows) is sharded


def test_points_at_a_ranks_rows_let_a_step_shard(tp, monkeypatch):
    committed_reads(monkeypatch, (7680, 960))
    assert begins(monkeypatch, 7680)


@pytest.mark.parametrize(
    "more, sharded",
    [
        ((), False),  # 7683 served and neither a rank's 960 nor the last one's 963
        (((7680, 960),), False),  # the last rank's 963 still not
        (((7680, 963),), False),  # the others' 960 still not
        (((7680, 960), (7680, 963)), True),
    ],  # fmt: skip
)
def test_rows_past_the_eighths_must_be_served_where_the_whole_step_is(tp, monkeypatch, more, sharded):
    committed_reads(monkeypatch, (7680, 7683), *more)
    assert begins(monkeypatch, 7683) is sharded


def test_the_tp_group_agrees_before_a_step_is_sharded(tp, monkeypatch):
    committed_reads(monkeypatch)
    tp.cpu_group, asked = object(), []
    monkeypatch.setattr(row_shard.ranks, "all_ranks", lambda ok, group: asked.append((ok, group)))
    assert not begins(monkeypatch, 8192)  # another rank's "no" (all_ranks: None)
    assert asked == [(True, tp.cpu_group)]


@pytest.mark.parametrize(
    "valid, addend, ran",
    [
        (3, True, "aklr"),  # a KDA layer's first read: AKLR serves it at 8192 rows
        (1, False, "vllm"),  # layer 0's second: at 1024 rows and not at 8192
    ],  # fmt: skip
)
def test_a_sharded_step_reads_as_the_whole_step_would(tp, monkeypatch, valid, addend, ran):
    committed_reads(monkeypatch)
    calls = []
    monkeypatch.setattr(attn_res_api, "kimi_k3_attn_res_fp8", lambda *args, **kwargs: calls.append("aklr"))
    monkeypatch.setattr(attn_res_api, "original", lambda route: lambda *args, **kwargs: calls.append("vllm"))
    monkeypatch.setattr(row_shard, "sharding", lambda rows: True)
    monkeypatch.setattr(row_shard, "attn_res", lambda read, *args: read(*args[:-1], quant_dtype=args[-1]))
    x, weight = torch.empty(8192, 7168, dtype=BF16), torch.ones(7168, dtype=BF16)  # the pages stay untouched
    bank = torch.empty(8192, 8, 7168, dtype=BF16)
    delta = torch.empty_like(x) if addend else None
    args = (x, delta, bank, weight, weight, weight, valid, -1, 1e-5, 1e-5)
    RESIDUAL_READ(*args, quant_dtype=torch.float8_e4m3fn)
    assert calls == [ran]


def test_a_partial_sum_that_is_not_this_reads_stops_the_step(tp):
    RANK.rank = 0
    row_shard.STEP.rows = ROWS
    stream, other = random(ROWS, HIDDEN, seed=1), random(ROWS, HIDDEN, seed=2)
    row_shard.partial(other)
    with pytest.raises(RuntimeError, match="not this residual read's"):
        row_shard.attn_res(read, stream, None, None, None, None, None, 0, -1, 1e-5, 1e-5, None)


@pytest.mark.parametrize(
    ("case", "left"),
    [
        (None, True),
        ("trunc_width", True),
        ("sequence_parallel", False),
        ("skipped", False),
        ("one_rank", False),
        ("zero_expert", False),
        ("truncated", False),
        ("no_config", False),
    ],
)
def test_the_moe_out_stays_unreduced_only_where_vllms_last_step_is_a_plain_tp_sum(
    tp, monkeypatch, case, left
):
    """A sharded step's tail: unreduced for the next residual read, else the call goes back to vLLM."""
    RANK.rank = 0
    monkeypatch.setattr(prefill_ar, "row_sharding", lambda: True)
    monkeypatch.setattr(sys.modules["vllm.distributed"], "tensor_model_parallel_all_reduce", lambda x: x)
    declines = SimpleNamespace(serving=lambda *args, **kwargs: FallbackReason.NO_WORKLOAD)
    monkeypatch.setattr(latent_api, "kimi_k3_latent_up_proj", declines)
    model = SimpleNamespace(config=SimpleNamespace(attn_res_block_size=BLOCK), layers=[])
    row_shard.begin_step(model, random(ROWS, HIDDEN, seed=1))
    runner = Layer(1, 0, None).runner
    config = runner.moe_config
    config.is_sequence_parallel = case == "sequence_parallel"
    config.skip_final_all_reduce = case == "skipped"
    config.tp_size = 1 if case == "one_rank" else TP
    if case == "no_config":
        runner.moe_config = None
    if case == "zero_expert":
        runner.router = type("ZeroExpertRouter", (), {})()
    trunc_size = {"trunc_width": HIDDEN, "truncated": HIDDEN - 8}.get(case)
    out = TAIL(runner, random(ROWS, LATENT, seed=2), random(ROWS, HIDDEN, seed=3), trunc_size)
    assert isinstance(out, FallbackReason) is not left
