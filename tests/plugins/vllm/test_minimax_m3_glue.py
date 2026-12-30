# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's decode glue setup and epoch-reset routes on stand-ins of vLLM's glue: the widths the setup claims for
each op, the groups it sets up, the warm launches it makes before any capture, and the reset of those groups."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook, ranks
from aklr.plugins.vllm.models.minimax_m3.glue_front import api

H = 256
GLUE = "vllm.models.minimax_m3.amd.glue"
DECLARED = {declared.callee: declared for declared in hook.routes()}
SETUP = DECLARED[f"{GLUE}.decode.DecodeGlue.setup"]
RESET = DECLARED[f"{GLUE}.runtime.M3Glue.reset_epoch"]


def test_the_setup_route_is_on_the_glues_setup_for_vllm_0_36():
    assert SETUP.caller == f"{GLUE}.runtime.M3Glue._setup_decode"
    assert SETUP.versions == ("0.36.0",)


class _Op:
    def __init__(self, log, name, rows):
        self.log, self.name, self.rows = log, name, rows

    def serving(self, *args, **kwargs):
        if args[0].shape[0] not in self.rows:
            return FallbackReason.NO_WORKLOAD
        return SimpleNamespace(misc={"module_name": f"pkg_{self.name}.kernel"})

    def __call__(self, *args, **kwargs):
        self.log.append((self.name, args[0].shape[0]))
        return None


def _warm(log):
    """The ops' launches the setup made, in order."""
    return [e for e in log if isinstance(e, tuple) and e[0] in ("front", "post")]


@pytest.fixture
def glue(monkeypatch):
    log = []
    tp = SimpleNamespace(cpu_group=None, rank_in_group=0, world_size=1)
    distributed = ModuleType("vllm.distributed")
    distributed.get_tp_group = lambda: tp
    for name in ("vllm",):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm.distributed", distributed)
    monkeypatch.setattr(
        torch.distributed, "all_gather_object", lambda out, obj, group=None: out.__setitem__(0, obj)
    )
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    for pkg in ("pkg_front", "pkg_post"):
        runtime = ModuleType(f"{pkg}.runtime")
        runtime.setup = lambda cpu, rank, world, device, pkg=pkg: (
            log.append(("setup", pkg)) or SimpleNamespace(pkg=pkg)
        )
        monkeypatch.setitem(sys.modules, f"{pkg}.runtime", runtime)
    monkeypatch.setattr(api.ranks, "watch", lambda state, what, cid: log.append(("watch", state.pkg)))

    def width(s):
        return SimpleNamespace(
            s=s,
            xn=torch.zeros(s, H),
            res_out=None,
            xq=None,
            xsc=None,
            ids=None,
            w=None,
            sids=None,
            sw=None,
            seids=None,
            nv=None,
            moe_buf=None,
            compiled="flydsl",
        )

    self = SimpleNamespace(
        fused=None,
        shared_inter=0,
        device=torch.device("cpu"),
        widths=(24, 32),
        bufs={24: width(24), 32: width(32)},
    )
    self._alloc = lambda s: log.append(("alloc", s)) or width(s)
    self._view = lambda full, s: width(s)
    monkeypatch.setattr(api, "original", lambda route: lambda glue: log.append("vllm_setup"))
    return self, log


def test_the_setup_claims_each_ops_widths_apart(glue, monkeypatch):
    self, log = glue
    monkeypatch.setattr(api, "minimax_m3_glue_front", _Op(log, "front", {8, 16, 24}))
    monkeypatch.setattr(api, "minimax_m3_post_moe_norm", _Op(log, "post", {8, 32, 40}))
    SETUP.route(self)
    assert log[0] == "vllm_setup"
    assert self.widths == (8, 16, 24, 32)  # vLLM's own (its FlyDSL kernel's) and the front's
    assert self.bufs[8].compiled == "flydsl" and 16 in self.bufs  # views for widths the glue had none for
    assert 40 not in self.bufs
    assert ("setup", "pkg_front") in log and ("setup", "pkg_post") in log
    # a warm launch of each op at each width it claims, before the groups are watched: the front where it serves,
    # the post-MoE norm at the glue's widths (vLLM's 24, 32 and the front's) alone
    assert _warm(log) == [("front", 8), ("post", 8), ("front", 16), ("front", 24), ("post", 32)]
    assert log.index(("watch", "pkg_front")) > log.index(("post", 32))


def test_the_post_moe_norm_alone_keeps_vllms_launch(glue, monkeypatch):
    self, log = glue
    monkeypatch.setattr(api, "minimax_m3_glue_front", _Op(log, "front", set()))
    monkeypatch.setattr(api, "minimax_m3_post_moe_norm", _Op(log, "post", {8, 24}))
    SETUP.route(self)
    assert _warm(log) == [("post", 24)]
    assert self.widths == (24, 32) and 8 not in self.bufs


def test_with_aiters_fused_op_or_no_width_the_glue_is_vllms(glue, monkeypatch):
    self, log = glue
    monkeypatch.setattr(api, "minimax_m3_glue_front", _Op(log, "front", set()))
    monkeypatch.setattr(api, "minimax_m3_post_moe_norm", _Op(log, "post", {16}))
    SETUP.route(self)
    assert self.widths == (24, 32) and log == ["vllm_setup"] + [("alloc", 256)]
    self.fused = "aiter"
    log.clear()
    SETUP.route(self)
    assert log == ["vllm_setup"]


def test_with_the_shared_expert_inside_aiters_moe_the_glue_is_vllms(glue, monkeypatch):
    """The MoE half's route declines then and vLLM's launch runs, at a width it had no kernel for too: no width is
    added, nothing launched."""
    self, log = glue
    self.shared_inter = 1536
    monkeypatch.setattr(api, "minimax_m3_glue_front", _Op(log, "front", {8, 16, 24}))
    monkeypatch.setattr(api, "minimax_m3_post_moe_norm", _Op(log, "post", {8, 24}))
    SETUP.route(self)
    assert log == ["vllm_setup"]
    assert self.widths == (24, 32) and 8 not in self.bufs and not self._aklr_front and not self._aklr_post


def test_a_kernel_with_no_width_left_is_not_set_up(glue, monkeypatch):
    """The post-MoE norm serves only where vLLM's glue has no width (200) and the front op's: its kernel is used at
    none, so its group gets no warm launch and no peer memory (a watch of it has no peer table to read)."""
    self, log = glue
    monkeypatch.setattr(api, "minimax_m3_glue_front", _Op(log, "front", {8}))
    monkeypatch.setattr(api, "minimax_m3_post_moe_norm", _Op(log, "post", {200}))
    SETUP.route(self)
    assert ("setup", "pkg_front") in log and ("watch", "pkg_front") in log
    assert ("setup", "pkg_post") not in log and ("watch", "pkg_post") not in log
    assert _warm(log) == [("front", 8)]
    assert self._aklr_front == {8} and self._aklr_post == frozenset()
    # the same kernel with a width left (24 is vLLM's own): set up and watched
    log.clear()
    monkeypatch.setattr(api, "minimax_m3_post_moe_norm", _Op(log, "post", {24, 200}))
    SETUP.route(self)
    assert ("setup", "pkg_post") in log and ("watch", "pkg_post") in log
    assert _warm(log) == [("front", 8), ("post", 24)]


def _odd(rows, dtype=torch.bfloat16):
    """A contiguous [rows, H] view at an address the dispatcher declines (2 bytes past a 16-byte multiple)."""
    flat = torch.arange(rows * H + 8, dtype=torch.float32).to(dtype)
    view = flat[1 : 1 + rows * H].view(rows, H)
    assert view.is_contiguous() and view.data_ptr() % ranks.ALIGN != 0
    return view


class _Records:
    """An op's stand-in that keeps what it is called with: the operands' alignment and values."""

    def __init__(self, result=None):
        self.calls, self.result = [], result

    def __call__(self, *args, **kwargs):
        self.calls.append([(a.data_ptr() % ranks.ALIGN, a.clone()) for a in args if torch.is_tensor(a)])
        return self.result


def test_the_front_ops_operands_are_at_addresses_every_ranks_dispatcher_takes(monkeypatch):
    part, residual = _odd(8), _odd(8)
    weights = [_odd(1)[0] for _ in range(3)]  # norm, router and bias: long enough, at odd addresses
    layer = SimpleNamespace(
        block_sparse_moe=SimpleNamespace(
            gate=SimpleNamespace(weight=weights[1]), e_score_correction_bias=weights[2]
        ),
        post_attention_layernorm=SimpleNamespace(weight=weights[0]),
    )
    b = SimpleNamespace(
        res_out=None,
        xn=None,
        xq=None,
        xsc=None,
        ids=None,
        w=None,
        sids=None,
        sw=None,
        seids=None,
        nv=None,
        moe_buf=None,
    )
    glue = SimpleNamespace(_aklr_front=frozenset({8}), bufs={8: b})
    op = _Records()
    monkeypatch.setattr(api, "minimax_m3_glue_front", op)
    assert api.front(glue, layer, part, residual) is b
    (call,) = op.calls
    assert [ptr for ptr, _ in call] == [0] * 5  # every operand aligned, a copy where it was not
    for (_, seen), given in zip(call, (part, residual, *weights)):
        assert torch.equal(seen, given)


def test_the_post_moe_norms_operands_are_at_addresses_every_ranks_dispatcher_takes(monkeypatch):
    for name in ("vllm", "vllm.models", "vllm.models.minimax_m3", "vllm.models.minimax_m3.amd", GLUE):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    carry = ModuleType(f"{GLUE}.carry")
    # vLLM 0.36.0's carry: the rows' MXFP8 values and scales and the local residual (0.35.0's also took the rows)
    carry.Mxfp8Carry = lambda x_q, x_scale, residual: ("carry", x_q, x_scale, residual)
    monkeypatch.setitem(sys.modules, f"{GLUE}.carry", carry)
    moe_out, weight = _odd(8), _odd(1)[0]
    b = SimpleNamespace(s=8, res_out=torch.zeros(8, H, dtype=torch.bfloat16))
    glue = SimpleNamespace(_aklr_post=frozenset({8}))
    nxt = SimpleNamespace(weight=weight, variance_epsilon=1e-6)
    op = _Records(result=("x_q", "x_scale", "residual_out"))
    monkeypatch.setattr(api, "minimax_m3_post_moe_norm", op)
    assert api.post_moe(glue, moe_out, b, nxt) == (
        ("carry", "x_q", "x_scale", "residual_out"),
        "residual_out",
    )
    (call,) = op.calls
    assert [ptr for ptr, _ in call] == [0, 0, 0]
    assert torch.equal(call[0][1], moe_out) and torch.equal(call[2][1], weight)


def test_the_epoch_reset_clears_the_claimed_ops_groups_after_vllms_own(glue, monkeypatch):
    self, log = glue
    monkeypatch.setattr(api, "minimax_m3_glue_front", _Op(log, "front", {8, 24}))
    monkeypatch.setattr(api, "minimax_m3_post_moe_norm", _Op(log, "post", {8, 24}))
    SETUP.route(self)
    for pkg in ("pkg_front", "pkg_post"):
        sys.modules[f"{pkg}.runtime"].reset = lambda state: log.append(("reset", state.pkg))
    m3 = SimpleNamespace(decode=self)
    monkeypatch.setattr(api, "original", lambda route: lambda glue: log.append("vllm_reset"))
    log.clear()
    RESET.route(m3)
    assert log[0] == "vllm_reset" and sorted(log[1:]) == [("reset", "pkg_front"), ("reset", "pkg_post")]
    # a glue the setup route claimed nothing for: vLLM's reset alone
    log.clear()
    RESET.route(SimpleNamespace(decode=SimpleNamespace()))
    assert log == ["vllm_reset"]


def test_the_epoch_reset_route_is_on_vllms_reset_for_vllm_0_36():
    assert RESET.caller == f"{GLUE}.runtime.M3Glue.output_step"
    assert RESET.versions == ("0.36.0",)
