# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1's prefill all-reduces on vLLM beside the layer's own work (CPU).

A decoder layer of a prefill step all-reduces wo_b's output and the MoE's over the TP group. The route runs vLLM's
attention seam and attention core on all the rows, then the rest of the layer (wo_a and wo_b, the FFN seam, the MoE)
by chunks of rows, each chunk's two sums on a side stream while the next chunk's work runs. Here vLLM's layer is
written with stand-ins that are exact row by row (elementwise, the attention core a running sum over all the rows,
the TP group's sum four times a rank's partial, as four equal ranks give), so the route's outputs must be vLLM's bit
for bit. The side stream runs its work only when the main stream waits on it, and a sum's rows read NaN until then:
a chunk read before its sum is waited for does not come out as vLLM's."""

import math
import sys
import types
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.deepseek_v41 import prefill_overlap

MODEL = "vllm.models.deepseek_v41.amd.model"
ROCM = "vllm.models.deepseek_v41.amd.rocm"
DECLARED = {d.callee: d.route for d in hook.routes() if d.route.__module__ == prefill_overlap.__name__}
LAYER = DECLARED[f"{MODEL}.DeepseekV4DecoderLayer.forward"]
O_PROJ = DECLARED[f"{ROCM}.DeepseekV41ROCMAiterMLAAttention._o_proj"]
TP, HC, HIDDEN, HEADS = 4, 4, 256, 8
# the tests' steps: chunks of 4 rows from 8 rows
CHUNK_ROWS, MIN_ROWS = 4, 8
BF16 = torch.bfloat16


class Stream:
    """A device stream: the side stream's work runs when the main stream waits on it (``wait_event``,
    ``wait_stream``), the main stream's at once."""

    def __init__(self, name):
        self.name, self.queue, self.ran = name, [], 0

    def run_to(self, mark):
        while self.ran < mark:
            self.queue[self.ran]()
            self.ran += 1

    def wait_stream(self, other):
        if other is not self and other is SIDE:
            SIDE.run_to(len(SIDE.queue))

    def wait_event(self, event):
        if event.stream is SIDE:
            SIDE.run_to(event.mark)


class Event:
    def __init__(self, *args, **kwargs):
        self.stream, self.mark = None, 0

    def record(self, stream=None):
        self.stream = stream or MAIN
        self.mark = len(self.stream.queue)


MAIN, SIDE = Stream("main"), Stream("side")


class Rccl:
    """vLLM's TP group's RCCL communicator: a sum is four times the rank's partial, written into ``out`` when the side
    stream runs it (its rows NaN until then); every sum the route makes is on the side stream."""

    disabled = False

    def __init__(self):
        self.sums = []

    def all_reduce(self, in_tensor, out_tensor=None, op=None, stream=None):
        assert stream is SIDE, "a chunk's sum off the side stream"
        src = in_tensor.clone()
        out_tensor.fill_(math.nan)
        self.sums.append(tuple(src.shape))
        SIDE.queue.append(lambda: out_tensor.copy_(src * TP))
        return out_tensor


@dataclass
class Quantized:
    """vLLM's QuantizedActivation: the attention's MXFP8 output, values and scales by row."""

    data: torch.Tensor
    scale: torch.Tensor
    orig_dtype: torch.dtype
    orig_shape: torch.Size


@pytest.fixture
def vllm(monkeypatch):
    """vLLM as the route reads it: its TP group (``world_size``, its RCCL communicator ``rccl``), whether a graph is
    being captured (``capturing``) or a piecewise graph runs (``piecewise``), aiter's fused FFN seam, the mHC seam's
    MXFP8 variant, and the device's streams."""
    world = SimpleNamespace(world_size=TP, rccl=Rccl(), capturing=False, piecewise=False, has_fused_seam=True)
    world.device_communicator = SimpleNamespace(pynccl_comm=world.rccl)
    MAIN.queue.clear(), SIDE.queue.clear()
    MAIN.ran = SIDE.ran = 0
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: world.capturing)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: MAIN)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None, priority=0: SIDE)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(prefill_overlap, "MIN_ROWS", MIN_ROWS)
    monkeypatch.setattr(prefill_overlap, "CHUNK_ROWS", CHUNK_ROWS)
    # the hook's saved callable of the attention's projection: vLLM's own
    monkeypatch.setattr(prefill_overlap, "original", lambda route: vllms_o_proj)

    def module(name, **attributes):
        made = types.ModuleType(name)
        made.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, made)

    module("vllm.distributed", get_tp_group=lambda: world)
    module("vllm.forward_context", in_piecewise_cudagraph=lambda: world.piecewise)
    module(
        "vllm.model_executor.layers.mhc",
        HAS_AITER_MHC=True,
        HAS_AITER_MHC_FUSED_POST_PRE_DELAYED_RMS_NORM=world.has_fused_seam,
    )
    module("vllm._aiter_ops", rocm_aiter_ops=SimpleNamespace(mhc_mega_post_pre_delayed_rms_norm=fused_seam))
    module("vllm.models.deepseek_v41.amd.mhc", mhc_pre_delayed_mxfp8=seam_mxfp8)
    return world


def fused_seam(residual, fn_packed, scale, base, rms_eps, pre_eps, sinkhorn_eps, post_alpha, iters, pre_mix,
               sublayer_out, post_layer_mix, comb_res_mix, norm_weight, norm_eps, residual_out):  # fmt: skip
    """aiter's fused mHC seam, row by row: the owed post folded into the residual (into ``residual_out``), the next
    mixes from it, the sublayer's input collapsed from it by ``pre_mix`` and normed."""
    if sublayer_out is not None:
        settled = residual * comb_res_mix + sublayer_out[:, None, :] * post_layer_mix
        residual_out.copy_(settled)
    else:
        settled = residual
    post = torch.sigmoid(settled[:, :, :1] * scale + base)
    comb = torch.cos(settled[:, :, 1:2] + fn_packed)
    layer_input = (
        settled[:, 0] * pre_mix[:, 0] + settled[:, 1] * pre_mix[:, 1] + settled[:, 3]
    ) * norm_weight
    return post, comb, layer_input, torch.tanh(settled[:, :, 2:3] * post_alpha)


class SeamOp:
    """vLLM's MHCPreDelayedOp on ROCm (``forward_hip``): aiter's fused seam where it takes the call."""

    def __init__(self):
        self._forward_method = self.forward_hip

    def __call__(self, *args, **kwargs):
        return self._forward_method(*args, **kwargs)

    def forward_hip(self, residual, fn, scale, base, rms_eps, pre_eps, sinkhorn_eps, post_alpha, iters, pre_mix=None,
                    x=None, norm_weight=None, norm_eps=1e-6, sublayer_out=None, post_layer_mix=None,
                    comb_res_mix=None, fn_packed=None):  # fmt: skip
        residual_out = torch.empty_like(residual) if sublayer_out is not None else None
        rest = fused_seam(residual, fn_packed, scale, base, rms_eps, pre_eps, sinkhorn_eps, post_alpha, iters,
                          pre_mix, sublayer_out, post_layer_mix, comb_res_mix, norm_weight, norm_eps, residual_out)  # fmt: skip
        return (residual if residual_out is None else residual_out), *rest

    def forward_native(self, *args, **kwargs):
        raise AssertionError("not the op's ROCm path")

    def dispatch_native(self):
        """The op as vLLM dispatches it off ROCm."""
        self._forward_method = self.forward_native


def seam_mxfp8(op, *args, **kwargs):
    """vLLM's mhc_pre_delayed_mxfp8: the seam, its layer input as MXFP8 values and scales."""
    residual, post, comb, x, pre = op(*args, **kwargs)
    return residual, post, comb, Quantized(x, x[:, ::32].clone(), x.dtype, x.shape), pre


def vllms_o_proj(attention, attn_out, positions):
    """vLLM's projection of the attention's output: wo_a and wo_b row by row, then the TP group's sum unless
    ``wo_b.reduce_results`` is off."""
    if isinstance(attn_out, Quantized):
        part = attn_out.data * 3 + attn_out.scale.repeat_interleave(32, 1) + positions[:, None]
    else:
        part = attn_out.flatten(1) * 3 + positions[:, None]
    return part * TP if attention.wo_b.reduce_results else part


class Attention:
    """vLLM's DeepseekV41ROCMAiterMLAAttention: its core a running sum over all the rows, its output a tensor or
    MXFP8 values and scales (``quantized``), then its projection through the route as the hook calls it."""

    _o_proj = vllms_o_proj

    def __init__(self, quantized, reduce_results=True):
        self.quantized, self.calls = quantized, 0
        self.wo_b = SimpleNamespace(reduce_results=reduce_results)

    def __call__(self, positions, x, _):
        self.calls += 1
        data = x.data if isinstance(x, Quantized) else x
        core = torch.cumsum(data.float(), 0).to(BF16)
        if self.quantized:
            attn_out = Quantized(core, core[:, ::32].clone(), BF16, core.shape)
        else:
            attn_out = core.reshape(core.shape[0], HEADS, -1)
        out = O_PROJ(self, attn_out, positions)
        return self._o_proj(attn_out, positions) if isinstance(out, FallbackReason) else out


class Moe:
    """vLLM's DeepseekV4MoE: experts row by row, then the TP group's sum unless the experts' config skips it."""

    def __init__(self):
        self.experts = SimpleNamespace(moe_config=SimpleNamespace(skip_final_all_reduce=False))
        self.rows, self.fail = [], False

    def __call__(self, x, input_ids):
        self.rows.append(x.shape[0])
        if self.fail:
            raise RuntimeError("the MoE failed")
        part = torch.tanh(x) * 0.5 + input_ids[:, None]
        return part if self.experts.moe_config.skip_final_all_reduce else part * TP


class Engram:
    layer_hash_index = 1

    def __call__(self, residual, hashes, mask):
        return residual + hashes[:, None, None] * mask[:, None, None]


class Mono:
    """vLLM's mono decode layer: it serves no prefill step (``serves``: the outputs it hands back where it does); an
    ``ffn_only`` layer's attention leaves wo_b's output unreduced, and the layer sums it where the mono FFN launch
    does not serve the step (``ffn``: never a prefill step)."""

    def __init__(self, ffn_only):
        self.ffn_only, self.serves = ffn_only, None

    def __call__(self, layer, x, positions, residual, post_mix, res_mix, pre_mix, hashes, mask):
        return self.serves

    def ffn(self, layer, part, residual, post_mix, res_mix, pre_mix):
        return None


class Layer:
    """vLLM's DeepseekV4DecoderLayer on gfx950: the fused attention and FFN seams, the attention's input in MXFP8
    (``quantized``: the attention's output too), an Engram layer (``engram``), a layer whose mono decode launch is the
    FFN alone (``ffn_only``)."""

    def __init__(self, quantized=True, engram=False, ffn_only=False):
        self.hidden_size, self.hc_mult = HIDDEN, HC
        self.hc_attn_fn = self.hc_ffn_fn = None
        self.hc_attn_fn_packed, self.hc_ffn_fn_packed = (
            torch.tensor(0.25, dtype=BF16),
            torch.tensor(-0.5, dtype=BF16),
        )
        self.hc_attn_scale, self.hc_ffn_scale = torch.tensor(1.5, dtype=BF16), torch.tensor(0.75, dtype=BF16)
        self.hc_attn_base, self.hc_ffn_base = torch.tensor(0.125, dtype=BF16), torch.tensor(-0.25, dtype=BF16)
        self.rms_norm_eps, self.hc_eps, self.hc_post_alpha, self.hc_sinkhorn_iters = 1e-6, 1e-6, 2.0, 20
        self.attn_norm = SimpleNamespace(
            weight=torch.full((HIDDEN,), 1.25, dtype=BF16), variance_epsilon=1e-6
        )
        self.ffn_norm = SimpleNamespace(weight=torch.full((HIDDEN,), 0.5, dtype=BF16), variance_epsilon=1e-6)
        self.fuse_seam_norm, self.attn_seam_mxfp8, self.ffn_seam_mxfp8 = True, quantized, False
        self.mhc_seam, self.mhc_pre_delayed, self.mhc_overlap = None, SeamOp(), None
        self.use_sequence_parallel = False
        self.engram = Engram() if engram else None
        self.attn, self.ffn = Attention(quantized, reduce_results=not ffn_only), Moe()
        self.mono = Mono(ffn_only)

    def mhc_post(self, x, residual, post_mix, res_mix):
        return residual * res_mix + x[:, None, :] * post_mix


def vllms_layer(layer, x, positions, input_ids, pre_mix, post_mix, res_mix, residual, hashes=None, mask=None):
    """vLLM's DeepseekV4DecoderLayer.forward past its first layer, as it runs a prefill step on gfx950."""
    seam_a = (
        (lambda *a, **k: seam_mxfp8(layer.mhc_pre_delayed, *a, **k))
        if layer.attn_seam_mxfp8
        else layer.mhc_pre_delayed
    )
    args = (layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, layer.rms_norm_eps, layer.hc_eps,
            layer.hc_eps, layer.hc_post_alpha, layer.hc_sinkhorn_iters)  # fmt: skip
    norm = {"norm_weight": layer.attn_norm.weight, "norm_eps": 1e-6, "fn_packed": layer.hc_attn_fn_packed}
    if layer.engram is not None and hashes is not None:
        residual = layer.mhc_post(x, residual, post_mix, res_mix)
        residual = layer.engram(residual, hashes[:, layer.engram.layer_hash_index], mask)
        residual, post_mix, res_mix, x, attn_pre = seam_a(residual, *args, pre_mix=pre_mix, **norm)
    else:
        residual, post_mix, res_mix, x, attn_pre = seam_a(
            residual,
            *args,
            pre_mix=pre_mix,
            sublayer_out=x,
            post_layer_mix=post_mix,
            comb_res_mix=res_mix,
            **norm,
        )
    x = layer.attn(positions, x, None)
    if layer.mono.ffn_only:
        assert layer.mono.ffn(layer, x, residual, post_mix, res_mix, attn_pre) is None
        x = x * TP
    residual, post_mix, res_mix, x, ffn_pre = layer.mhc_pre_delayed(
        residual, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, layer.rms_norm_eps, layer.hc_eps,
        layer.hc_eps, layer.hc_post_alpha, layer.hc_sinkhorn_iters, pre_mix=attn_pre, sublayer_out=x,
        post_layer_mix=post_mix, comb_res_mix=res_mix, norm_weight=layer.ffn_norm.weight, norm_eps=1e-6,
        fn_packed=layer.hc_ffn_fn_packed,
    )  # fmt: skip
    return layer.ffn(x, input_ids), residual, post_mix, res_mix, ffn_pre


def step(rows, seed=0):
    """A layer's inputs on a step of ``rows`` rows: the previous layer's output, the positions, the token ids, the
    pre, post and comb mixes, the residual stream, and the Engram's hashes and mask."""
    g = torch.Generator().manual_seed(seed)

    def draw(*shape):
        return (torch.randn(*shape, generator=g) * 0.5).to(BF16)

    return (
        draw(rows, HIDDEN),
        torch.arange(rows, dtype=torch.int64) % 5,
        torch.arange(rows, dtype=torch.int64) % 7,
        draw(rows, HC, 1),
        draw(rows, HC, 1),
        draw(rows, HC, 1),
        draw(rows, HC, HIDDEN),
        torch.arange(rows * 3, dtype=torch.int64).reshape(rows, 3) % 3,
        torch.ones(rows, dtype=torch.int64),
    )


def same(got, want):
    assert len(got) == len(want)
    for g, w in zip(got, want, strict=True):
        assert g.shape == w.shape and torch.equal(g, w)


KINDS = {
    "layer": {},
    "bf16_attn_out": {"quantized": False},
    "engram_layer": {"engram": True},
    "ffn_only_layer": {"ffn_only": True},
}


@pytest.mark.parametrize("rows", [8, 9, 13])
@pytest.mark.parametrize("kind", KINDS)
def test_a_prefill_steps_layer_is_vllms_by_chunks(vllm, rows, kind):
    """vLLM's attention core once on all the rows, the MoE once a chunk, two sums a chunk on the side stream, all
    of them waited for before the layer returns; every output vLLM's bit for bit."""
    inputs = step(rows)
    want = vllms_layer(Layer(**KINDS[kind]), *inputs)
    layer = Layer(**KINDS[kind])
    got = LAYER(layer, *inputs)
    same(got, want)
    bounds = prefill_overlap.chunks(rows)
    assert len(bounds) > 1
    assert layer.attn.calls == 1 and layer.ffn.rows == [end - start for start, end in bounds]
    assert vllm.rccl.sums == [(end - start, HIDDEN) for start, end in bounds] * 2
    assert SIDE.ran == len(SIDE.queue), "the side stream's work not joined"
    assert layer.attn.wo_b.reduce_results is not layer.mono.ffn_only
    assert not layer.ffn.experts.moe_config.skip_final_all_reduce


def test_the_layers_route_leaves_vllms_attention_its_projection_elsewhere(vllm):
    """Outside the layer's route the attention's projection is vLLM's, its sum included."""
    layer = Layer(quantized=False)
    x, positions = step(MIN_ROWS)[:2]
    out = layer.attn(positions, x, None)
    core = torch.cumsum(x.float(), 0).to(BF16).reshape(MIN_ROWS, HEADS, -1)
    assert torch.equal(out, vllms_o_proj(layer.attn, core, positions))
    assert vllm.rccl.sums == []


def test_a_step_the_mono_layer_serves_is_its(vllm):
    layer = Layer()
    layer.mono.serves = ("the mono layer's outputs",)
    assert LAYER(layer, *step(MIN_ROWS)) == layer.mono.serves
    assert layer.attn.calls == 0 and vllm.rccl.sums == []


LEFT_TO_VLLM = {
    "fewer_rows": lambda world, layer: setattr(prefill_overlap, "MIN_ROWS", MIN_ROWS + 1),
    "graph_capture": lambda world, layer: setattr(world, "capturing", True),
    "piecewise_graph": lambda world, layer: setattr(world, "piecewise", True),
    "one_rank": lambda world, layer: setattr(world, "world_size", 1),
    "no_rccl": lambda world, layer: setattr(world.device_communicator, "pynccl_comm", None),
    "rccl_disabled": lambda world, layer: setattr(world.rccl, "disabled", True),
    "sequence_parallel": lambda world, layer: setattr(layer, "use_sequence_parallel", True),
    "unfused_norm": lambda world, layer: setattr(layer, "fuse_seam_norm", False),
    "ffn_seam_mxfp8": lambda world, layer: setattr(layer, "ffn_seam_mxfp8", True),
    "mhc_seam": lambda world, layer: setattr(layer, "mhc_seam", layer.mhc_pre_delayed),
    "seam_not_on_rocm": lambda world, layer: layer.mhc_pre_delayed.dispatch_native(),
    "unpacked_ffn_seam": lambda world, layer: setattr(layer, "hc_ffn_fn_packed", None),
    "float_ffn_norm": lambda world, layer: setattr(layer.ffn_norm, "weight", layer.ffn_norm.weight.float()),
    "mega_moe": lambda world, layer: setattr(layer.ffn, "use_mega_moe", True),
}


@pytest.mark.parametrize("why", LEFT_TO_VLLM)
def test_steps_and_layers_the_route_leaves_to_vllm(vllm, why):
    """Every such call goes back to vLLM before anything runs; each condition reads only what every rank has
    alike."""
    layer = Layer()
    LEFT_TO_VLLM[why](vllm, layer)
    assert isinstance(LAYER(layer, *step(MIN_ROWS)), FallbackReason)
    assert layer.attn.calls == 0 and layer.ffn.rows == [] and vllm.rccl.sums == []


def test_the_first_layer_is_vllms(vllm):
    """The first layer takes the embedding, not a residual stream: its seam is vLLM's own branch."""
    layer = Layer()
    x, positions, input_ids, *_ = step(MIN_ROWS)
    assert isinstance(LAYER(layer, x, positions, input_ids), FallbackReason)
    assert layer.attn.calls == 0


def test_disabled(vllm, monkeypatch):
    monkeypatch.setenv("AKLR_DISABLE", prefill_overlap.ROUTE_ID)
    env.reset_cache("AKLR_DISABLE")
    layer = Layer()
    assert LAYER(layer, *step(MIN_ROWS)) is FallbackReason.DISABLED
    assert layer.attn.calls == 0


def test_a_failing_chunk_leaves_vllms_switches_as_they_were(vllm):
    """wo_b's reduce and the MoE's final sum are switched off only for the layer's call, an error included; the
    attention's projection is vLLM's again after it."""
    layer = Layer(quantized=False)
    layer.ffn.fail = True
    with pytest.raises(RuntimeError, match="the MoE failed"):
        LAYER(layer, *step(MIN_ROWS))
    assert layer.attn.wo_b.reduce_results and not layer.ffn.experts.moe_config.skip_final_all_reduce
    x, positions = step(MIN_ROWS)[:2]
    assert isinstance(O_PROJ(layer.attn, x.reshape(MIN_ROWS, HEADS, -1), positions), FallbackReason)


@pytest.mark.parametrize("rows", [8192, 8558, 12000, 16384])
def test_a_step_is_cut_into_chunks_of_about_chunk_rows(rows):
    bounds = prefill_overlap.chunks(rows)
    assert bounds[0][0] == 0 and bounds[-1][1] == rows
    assert all(a[1] == b[0] for a, b in zip(bounds, bounds[1:]))
    assert all(end > start for start, end in bounds)
    assert len(bounds) == max(1, round(rows / prefill_overlap.CHUNK_ROWS))
    assert len(bounds) > 1
