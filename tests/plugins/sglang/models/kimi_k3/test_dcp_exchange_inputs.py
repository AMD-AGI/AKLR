# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The operands kimi_k3_dcp_verify_exchange gets from a DCP target verify: the verify's own tensors where the launch
reads them in place, rows apart or not, and a copy into the planned buffer where it cannot."""

import ast
import importlib
import inspect
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.contract.fastkey import FastKeyCodec, FastKeyFnGenerator
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.models.kimi_k3.api import dcp_exchange_input
from aklr.plugins.sglang.models.kimi_k3.contract import KIMI_K3_DCP_VERIFY_EXCHANGE

k3 = importlib.import_module("aklr.plugins.sglang.models.kimi_k3.api")
ROUTE = {declared.target: declared.route for declared in hook.routes()}[
    "sglang.srt.models.kimi_k3.KimiK3MLAAttention.forward_absorb_rocm_core"
]
ROWS, HEADS, PADDED_HEADS = 8, 96, 128
SCHEMAS = sorted(
    Path(k3.__file__).parent.glob("impls/flydsl/kimi_k3_dcp_verify_exchange_tp_size8*/*.json"),
    key=lambda path: (path.parent.name, path.name),
)
LAUNCH_SIZES = {"TP", "HEADS", "HL", "MAX_ROWS", "PART_ELEMENTS", "LSE_ELEMENTS"}


def padded(dtype, *head_dim):
    """A verify output at its padded head count, and the group's heads of it as sglang slices them."""
    return torch.randn(ROWS, PADDED_HEADS, *head_dim).to(dtype)[:, :HEADS]


@pytest.mark.parametrize("contiguous", [False, True], ids=["rows apart", "contiguous"])
@pytest.mark.parametrize(
    "head_dim, dtype",
    [((512,), torch.bfloat16), ((128,), torch.bfloat16), ((), torch.float32)],
    ids=["latent partials", "projected partials", "lse"],
)
def test_an_operand_of_dense_rows_goes_to_the_exchange_as_it_is(head_dim, dtype, contiguous):
    operand = padded(dtype, *head_dim)
    if contiguous:
        operand = operand.contiguous()
    buffer = torch.zeros(operand.shape, dtype=dtype)

    assert dcp_exchange_input(buffer, operand) is operand
    assert not buffer.any(), "nothing copied"


def heads_first():
    """Partials the backend hands over heads first: token-major by their strides, their rows not dense."""
    return torch.randn(HEADS, ROWS, 128).to(torch.bfloat16).transpose(0, 1)


def off_a_16_byte_boundary():
    """Contiguous partials starting one element into their storage."""
    return torch.randn(ROWS * HEADS * 128 + 1).to(torch.bfloat16)[1:].view(ROWS, HEADS, 128)


def rows_off_a_16_byte_boundary():
    """Rows one element more than a row apart: every other one starts inside a 32-bit word."""
    row = HEADS * 128 + 1
    return torch.randn(ROWS * row).to(torch.bfloat16).as_strided((ROWS, HEADS, 128), (row, 128, 1))


def rows_overlapping():
    return torch.randn(1, HEADS, 128).to(torch.bfloat16).expand(ROWS, -1, -1)


def wider_dtype():
    return torch.randn(ROWS, HEADS, 128)


@pytest.mark.parametrize(
    "make", [heads_first, off_a_16_byte_boundary, rows_off_a_16_byte_boundary, rows_overlapping, wider_dtype]
)
def test_an_operand_the_launch_cannot_read_in_place_is_copied_into_the_planned_buffer(make):
    operand = make()
    buffer = torch.zeros(ROWS, HEADS, 128, dtype=torch.bfloat16)

    assert dcp_exchange_input(buffer, operand) is buffer
    assert torch.equal(buffer, operand.to(torch.bfloat16))


@pytest.mark.parametrize("contiguous", [False, True], ids=["rows apart", "contiguous"])
def test_the_exchange_takes_dense_rows_under_strided_rows(contiguous):
    part, lse = padded(torch.bfloat16, 128), padded(torch.float32)
    if contiguous:
        part, lse = part.contiguous(), lse.contiguous()
    call = {
        "part": part,
        "lse": lse,
        "empty": torch.zeros(ROWS, dtype=torch.bool),
        "gate": None,
        "tp_size": 8,
        "base_e": True,
        "out": torch.zeros(ROWS, HEADS // 8, 128, dtype=torch.bfloat16),
    }
    key_of = FastKeyFnGenerator(FastKeyCodec.from_contract(KIMI_K3_DCP_VERIFY_EXCHANGE), None).generate()

    assert key_of(call | {"storage": "strided_rows"}) is not None
    # the default, row_major, takes contiguous operands alone
    assert (key_of(call | {"storage": "row_major"}) is not None) is contiguous


def test_a_contiguous_call_that_names_no_storage_selects_a_variant_with_a_kernel():
    storage = inspect.signature(k3.kimi_k3_dcp_verify_exchange).parameters["storage"].default
    assert SCHEMAS
    assert {
        name for path in SCHEMAS for name in json.loads(path.read_text())["layout_variants"]["by_name"]
    } == {storage}
    call = {
        "part": padded(torch.bfloat16, 128).contiguous(),
        "lse": padded(torch.float32).contiguous(),
        "empty": torch.zeros(ROWS, dtype=torch.bool),
        "gate": None,
        "tp_size": 8,
        "base_e": True,
        "out": torch.zeros(ROWS, HEADS // 8, 128, dtype=torch.bfloat16),
        "storage": storage,
    }
    key_of = FastKeyFnGenerator(FastKeyCodec.from_contract(KIMI_K3_DCP_VERIFY_EXCHANGE), None).generate()

    assert key_of(call) is not None


def launcher(path):
    """The schema's exchange_launch with the sizes it reads, the kernel build and torch's stream stood in, and the
    launches it made."""
    sources = {
        source["path"]: source["content"] for source in json.loads(path.read_text())["kernel"]["sources"]
    }
    wanted = [
        node
        for node in ast.parse(sources["exchange.py"]).body
        if (isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in LAUNCH_SIZES)
        or (isinstance(node, ast.FunctionDef) and node.name == "exchange_launch")
    ]
    launches = []
    stand_in = SimpleNamespace(
        bfloat16=torch.bfloat16,
        float32=torch.float32,
        bool=torch.bool,
        cuda=SimpleNamespace(current_stream=lambda: None),
    )
    scope = {"torch": stand_in, "build": lambda *key: lambda *args, **kwargs: launches.append(key)}
    exec(compile(ast.Module(wanted, []), str(path), "exec"), scope)
    return scope["exchange_launch"], launches


def launch_rows_apart(launch, path, part_row, lse_row):
    """``launch`` on ROWS rows of the schema's shapes, part's and lse's that many elements apart. Meta tensors: the
    strides are what the launcher reads, and none of this is ever touched."""
    head_dim = 512 if path.parent.name.endswith("head_dim512") else 128

    def meta(shape, dtype, strides=None):
        if strides is None:
            return torch.empty(shape, dtype=dtype, device="meta")
        return torch.empty(0, dtype=dtype, device="meta").as_strided(shape, strides)

    gate = meta((ROWS, HEADS // 8, head_dim), torch.bfloat16) if "_gate_" in path.parent.name else None
    launch(
        meta((ROWS, HEADS, head_dim), torch.bfloat16, (part_row, head_dim, 1)),
        meta((ROWS, HEADS), torch.float32, (lse_row, 1)),
        meta((ROWS,), torch.bool),
        gate,
        meta((ROWS, HEADS // 8, head_dim), torch.bfloat16),
        epoch=meta((1,), torch.int32),
        peers=meta((8,), torch.int64),
        rank=0,
        base_e=True,
    )


def reach(path):
    """The farthest apart part's and lse's ROWS rows may be: the last element of each at the contract's bound."""
    head_dim = 512 if path.parent.name.endswith("head_dim512") else 128
    part_row = (2**30 - HEADS * head_dim) // (ROWS - 1)
    return head_dim, part_row - part_row % 2, (2**29 - HEADS) // (ROWS - 1)


@pytest.mark.parametrize("path", SCHEMAS, ids=lambda path: f"{path.parent.name}-{path.stem[:8]}")
def test_the_launch_takes_rows_an_even_number_apart_up_to_its_reach(path):
    head_dim, part_far, lse_far = reach(path)
    launch, launches = launcher(path)

    launch_rows_apart(launch, path, PADDED_HEADS * head_dim, PADDED_HEADS)  # as sglang's verify slices them
    launch_rows_apart(launch, path, part_far, lse_far)

    assert len(launches) == 2


@pytest.mark.parametrize("path", SCHEMAS, ids=lambda path: f"{path.parent.name}-{path.stem[:8]}")
def test_the_launch_refuses_rows_outside_the_contracts_premises(path):
    head_dim, part_far, lse_far = reach(path)
    sglang_row = PADDED_HEADS * head_dim
    launch, launches = launcher(path)

    with pytest.raises(AssertionError, match="not an even number"):
        launch_rows_apart(launch, path, sglang_row + 1, PADDED_HEADS)
    with pytest.raises(AssertionError, match="part's rows reach past"):
        launch_rows_apart(launch, path, part_far + 2, PADDED_HEADS)
    with pytest.raises(AssertionError, match="lse's rows reach past"):
        launch_rows_apart(launch, path, sglang_row, lse_far + 1)

    assert not launches


TP, LOCAL_HEADS, LATENT, V_DIM, QK_DIM = 8, 12, 512, 128, 64


def _stub(monkeypatch, name, **members):
    module = ModuleType(name)
    module.__dict__.update(members)
    monkeypatch.setitem(sys.modules, name, module)


class Backend:
    def __init__(self):
        self.forward_metadata = SimpleNamespace(
            use_asm_cprr_verify=True,
            cprr_kernel_heads=PADDED_HEADS,
            cprr_empty_rows=torch.zeros(64, dtype=torch.bool),
        )


class OutputProjection:
    weight = torch.zeros(1, 1, dtype=torch.bfloat16)

    def __call__(self, x):
        return x, None


class Attention:
    """A DCP8 MLA attention whose verify hands back slices of outputs at the padded head count."""

    num_local_heads, dcp_size, kv_lora_rank, qk_rope_head_dim = LOCAL_HEADS, TP, LATENT, QK_DIM
    current_attention_backend, next_skip_topk, use_deep_gemm_bmm = "aiter", None, False
    w_scale, attn_mqa = 1.0, SimpleNamespace(layer_id=0)

    def __init__(self, rows, gated):
        self.use_output_gate = gated
        self.w_vc = torch.zeros(LOCAL_HEADS, LATENT, V_DIM, dtype=torch.bfloat16)
        self.o_proj = OutputProjection()
        self.partials, self.lse = padded(torch.bfloat16, LATENT)[:rows], padded(torch.float32)[:rows]

    def is_dcp_mla_decode_phase(self, forward_batch):
        return True

    def attn_mqa_for_dcp_decode(self, q, k, v, forward_batch, save_kv_cache):
        return self.partials, self.lse

    def _compute_output_gate(self, gate):
        return gate


class Exchange:
    """kimi_k3_dcp_verify_exchange serving every call, keeping what it was launched with."""

    def __init__(self):
        self.launched = []

    def fallback_reason(self, **call):
        return None

    def __call__(self, **call):
        self.launched.append(call)
        return call["out"]


def _sglang(monkeypatch, backend):
    base = "sglang.srt.models.deepseek_common"
    forwards = f"{base}.attention_forward_methods"
    mla = SimpleNamespace(
        _use_aiter=True,
        _SGLANG_EXPERIMENTAL_LORA_OPTI=False,
        is_kv_b_lora_active=lambda attn: False,
        rocm_absorb_v_bmm=lambda attn, x: x,
    )
    group = SimpleNamespace(ranks=list(range(TP)), world_size=TP)
    store = SimpleNamespace(store_mla=lambda *args: None)
    _stub(
        monkeypatch,
        "sglang.srt.layers.attention",
        aiter_backend=SimpleNamespace(fp8_dtype=torch.float8_e4m3fn),
    )
    _stub(monkeypatch, "sglang.srt.layers.logits_processor", get_in_autotune_dummy_run=lambda: False)
    _stub(monkeypatch, f"{forwards}", forward_mla_rocm=mla)
    _stub(monkeypatch, f"{forwards}.forward_mha", resolve_attn_backend=lambda forward_batch: backend)
    _stub(monkeypatch, f"{base}.utils", FORWARD_ABSORB_CORE_ATTENTION_BACKENDS=())
    _stub(monkeypatch, "sglang.srt.layers.dcp", cp_lse_ag_out_rs_mla=None, dcp_a2a_lse_reduce=None)
    _stub(monkeypatch, "sglang.srt.layers.dcp.layout", is_mla_dcp_lse_base_on_e=lambda name: True)
    _stub(
        monkeypatch,
        "sglang.srt.mem_cache.memory_pool",
        KVWriteLoc=SimpleNamespace(for_batch=lambda batch: None),
    )
    _stub(
        monkeypatch,
        "sglang.srt.model_executor.forward_context",
        get_kv_layers=lambda: SimpleNamespace(layer=lambda layer_id: store),
    )
    _stub(
        monkeypatch,
        "sglang.srt.runtime_context",
        get_parallel=lambda: SimpleNamespace(dcp_comm_backend="a2a", dcp_group=group),
    )
    monkeypatch.setattr(k3, "sglang_version", lambda: "1.0.0")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: TP)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, op=None: None)

    def gather(out, mine):
        out[: mine.shape[0]].copy_(mine)

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)


@pytest.mark.parametrize("rows, gated", [(8, False), (6, True)], ids=["latent", "projected first"])
def test_the_verify_tail_launches_the_exchange_on_the_verifys_own_rows(monkeypatch, rows, gated):
    exchange, attn = Exchange(), Attention(rows, gated)
    _sglang(monkeypatch, Backend())
    monkeypatch.setattr(k3, "kimi_k3_dcp_verify_exchange", exchange)
    forward_batch = SimpleNamespace(forward_mode=SimpleNamespace(is_target_verify=lambda: True))
    q = torch.zeros(rows, PADDED_HEADS, LATENT + QK_DIM).to(torch.float8_e4m3fn)
    gate = torch.zeros(rows, LOCAL_HEADS * V_DIM, dtype=torch.bfloat16)
    k3.hand_mla_front(attn, q, gate)

    ROUTE(attn, None, None, None, None, forward_batch, None, None, None, None)

    (call,) = exchange.launched
    assert call["storage"] == "strided_rows"
    assert call["lse"] is attn.lse, "the verify's LSEs as they are"
    if gated:
        assert call["part"].shape == (rows, HEADS, V_DIM), (
            "every head's partial projected, into the planned buffer"
        )
    else:
        assert call["part"].data_ptr() == attn.partials.data_ptr(), "the verify's partials as they are"
