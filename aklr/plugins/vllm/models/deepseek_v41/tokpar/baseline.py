# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM runs in their place on a step of 12 to 48 rows with ``--monokernel``: its mono decode runner's K1 and K2
on every row of every rank (``DSV41MonoLayer.forward``, ``models/deepseek_v41/amd/mono/runner.py``; the layer's, as
deepseek_v41_mono_layer's baseline runs them), an index source's K1 alone and K2 alone as ``forward`` launches them
around vLLM's selection (K1 runs wq_b, which the token-parallel back does; K2 reads K1's q), and for the row gather, which vLLM has no need of (its every rank holds every row), the four
tensors' own rows gathered by one all-gather over torch.distributed's default group (RCCL).

The ops are validated on idle cards, every card of the group, as deepseek_v41_mono_layer's."""

import torch
import torch.distributed as dist

from aklr.core.contract.baseline import DistOpBaseline
from aklr.plugins.vllm.models.deepseek_v41.mono_layer.baseline import MonoLayerBaseline
from aklr.plugins.vllm.models.deepseek_v41.tokpar.reference import Q_RANK, SLABS, own_rows

__all__ = ["RowGatherBaseline", "TokparBackBaseline", "TokparFrontBaseline", "TokparLayerBaseline"]

# the target's runner: 384 experts, top 6, a 128-wide window (an index source is the target's)
_TARGET = (384, 6, 128)


def _launch(kernel, *args):
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    _run_compiled(
        kernel,
        *(a.data_ptr() if isinstance(a, torch.Tensor) else a for a in args),
        torch.cuda.current_stream(),
    )


class TokparLayerBaseline(MonoLayerBaseline):
    """vLLM's runner's K1 and K2 on every row (deepseek_v41_mono_layer's baseline)."""


class TokparFrontBaseline(MonoLayerBaseline):
    def setup(self):
        super().setup()
        self.unread = {}

    def _unread(self, device, rows, width):
        """K1's operands an index source's K1 does not read (its window, top-k, table and requests: K2 builds the
        key table), as forward hands them: zeros, made at a width's first call."""
        key = (device, rows)
        if key not in self.unread:
            z = torch.zeros
            self.unread[key] = (
                z(rows, 1, width, dtype=torch.int32, device=device),
                z(rows, dtype=torch.int32, device=device),
                z(1, 1, dtype=torch.int32, device=device),
                torch.full((rows, 512), -1, dtype=torch.int32, device=device),
                z(rows, dtype=torch.int32, device=device),
            )
        return self.unread[key]

    def _wq_b(self, device, tp_size):
        """wq_b and its scale codes, row-major (this rank's heads), which vLLM's K1 reads and the token-parallel
        front leaves to the back: zeros, made at a device's first call."""
        key = (device, "wq_b")
        if key not in self.unread:
            rows = 64 // tp_size * 512
            self.unread[key] = (
                torch.zeros(rows, Q_RANK, dtype=torch.float8_e4m3fn, device=device),
                torch.zeros(rows // 32, Q_RANK // 32, dtype=torch.uint8, device=device),
            )
        return self.unread[key]

    def baseline(
        self,
        *,
        x,
        residual,
        post,
        comb,
        pre,
        positions,
        slots,
        swa_cache,
        hc_fn,
        hc_scale,
        hc_base,
        norm_weight,
        wqkv,
        wqkv_scale,
        q_norm_weight,
        kv_norm_weight,
        cos_sin,
        fold=True,
        tp_size=4,
        layout="row_major",
        residual_mid=None,
        post_mid=None,
        comb_mid=None,
        pre_mid=None,
        normed=None,
        qr=None,
    ):
        """vLLM's index source K1 (``forward`` with ``select``, up to the selection) on every row, wq_b too: the
        runner's own hand-off buffers (the output buffers are not written); the rows' records written into
        swa_cache. wqkv row-major again where it comes preshuffled."""
        if layout == "preshuffled":
            wqkv = self._row_major(wqkv)
        wqb, wqb_scale = self._wq_b(x.device, tp_size)
        rows = x.shape[0]
        runner = self._runner(x.device, *_TARGET)
        k1, _, build = runner.kernels(rows, 2, fold, True)
        scratch = runner.scratch(rows, build.tuned, build.tuned_front)
        kb = runner._k1_sets[0]
        window, lens, table, topk, requests = self._unread(x.device, rows, runner.swa_width)
        swa = swa_cache.squeeze(2)
        _launch(
            k1, residual, x, post, comb, pre, hc_fn, hc_scale, hc_base, norm_weight,
            kb["res_mid"], kb["post_a"], kb["comb_a"], kb["pre_a"],
            wqkv, wqkv_scale, q_norm_weight, kv_norm_weight, wqb, wqb_scale, cos_sin, positions, slots,
            swa, swa.stride(0), swa.shape[1], kb["q"], window, lens, 1, table, 0, topk, requests,
            kb["kt"], kb["klen"], kb["normed"], kb["qr"], scratch, runner.epoch, 0,
        )  # fmt: skip
        return {
            "residual_mid": kb["res_mid"][:rows],
            "post_mid": kb["post_a"][:rows],
            "comb_mid": kb["comb_a"][:rows],
            "pre_mid": kb["pre_a"][:rows],
            "normed": kb["normed"][:rows],
            "qr": kb["qr"][:rows],
        }


class TokparBackBaseline(MonoLayerBaseline):
    def baseline(
        self,
        *,
        qr,
        residual_mid,
        post_mid,
        comb_mid,
        pre_mid,
        positions,
        slots,
        window_slots,
        window_lens,
        token_to_req,
        wqb,
        wqb_scale,
        cos_sin,
        sink,
        woa,
        woa_scale,
        wob,
        wob_scale,
        ffn_hc_fn,
        ffn_hc_scale,
        ffn_hc_base,
        ffn_norm_weight,
        router_weight,
        correction_bias,
        w13,
        w13_scale,
        w2,
        w2_scale,
        shared_gate_up,
        shared_gate_up_scale,
        shared_down,
        shared_down_scale,
        swa_cache,
        topk_indices,
        comp_cache,
        comp_block_table,
        ratio=2,
        topk=6,
        tp_size=4,
        layout="row_major",
        out=None,
        residual_out=None,
        post_out=None,
        comb_out=None,
        pre_out=None,
    ):
        """vLLM's index source K2 (``forward`` with ``select``, past the selection) on every row, its key table built
        from topk_indices, on the q of its K1 (the runner's hand-off buffer; vLLM's K1 ran wq_b): (out,
        residual_out, post_out, comb_out, pre_out) in the runner's fresh tensors. wob row-major again where it comes
        preshuffled."""
        if layout == "preshuffled":
            wob = self._row_major(wob)
        rows = qr.shape[0]
        runner = self._runner(qr.device, router_weight.shape[0], topk, window_slots.shape[1])
        _, k2, build = runner.kernels(rows, ratio, True, True)
        scratch = runner.scratch(rows, build.tuned, build.tuned_front)
        kb = runner._k1_sets[0]
        outs = runner._outs(rows, residual_mid)
        swa, comp = swa_cache.squeeze(2), comp_cache.squeeze(2)
        _launch(
            k2, kb["q"], swa, swa.stride(0), swa.shape[1], comp, comp.stride(0), comp.shape[1], kb["kt"], kb["klen"],
            slots, window_slots, window_lens, token_to_req, topk_indices, comp_block_table,
            comp_block_table.stride(0), positions, sink, runner._qk_scale, cos_sin, woa, woa_scale, wob, wob_scale,
            runner._zero_rec, residual_mid, post_mid, comb_mid, pre_mid, ffn_hc_fn, ffn_hc_scale, ffn_hc_base,
            ffn_norm_weight, *outs[1:], router_weight, correction_bias, w13, w13_scale, w2, w2_scale,
            shared_gate_up, shared_gate_up_scale, shared_down, shared_down_scale, outs[0], scratch,
            runner.peer.local, runner.peer.addresses, runner.rank, runner.epoch, 0,
        )  # fmt: skip
        names = ("out", "residual_out", "post_out", "comb_out", "pre_out")
        return dict(zip(names, outs, strict=True))


class RowGatherBaseline(DistOpBaseline):
    def baseline(self, *, hidden, aux_0, aux_1, aux_2, tp_size=4, rows=None):
        """The four tensors' own rows stacked, gathered by one all_gather_into_tensor, put in their places."""
        n_tokens, width = hidden.shape
        own = own_rows(n_tokens, tp_size, dist.get_rank())
        mine = torch.stack([t[own] for t in (hidden, aux_0, aux_1, aux_2)])
        gathered = mine.new_empty(tp_size, *mine.shape)
        dist.all_gather_into_tensor(gathered, mine)
        return {"rows": gathered.transpose(0, 1).reshape(SLABS, n_tokens, width)}
