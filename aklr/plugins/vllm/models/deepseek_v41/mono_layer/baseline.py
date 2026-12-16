# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM runs for the layer in a decode step with ``--monokernel``: its mono decode runner's K1 and K2
(``DSV41MonoLayer.forward``, ``models/deepseek_v41/amd/mono/runner.py``) on the layer's tensors, a runner a rank for
each kind of layer (the target's 384 experts, top-6 and 128-wide window; the DSpark draft's 128 experts, top-3 and
192-wide window), its peer memory exchanged over a gloo group of torch.distributed's default group's ranks.

The op is validated on idle cards, every card of the group: both launches need each card's every compute unit at
once, and another process's work on a card is in both timings."""

import weakref

import torch
import torch.distributed as dist

from aklr.core.contract.baseline import DistOpBaseline

__all__ = ["MonoLayerBaseline"]


class MonoLayerBaseline(DistOpBaseline):
    def setup(self):
        """The gloo group the runners trade their peer memory handles over: every rank's, before its first call."""
        self.group = dist.new_group(backend="gloo")
        self.runners = {}
        self.row_major = {}

    def _row_major(self, weight):
        """``weight``, in aiter's (16, 16) preshuffle, row-major as vLLM's runner takes it (vLLM's linears keep
        both): made at the weight's first call, which the clock makes outside its timed calls, and kept while the
        weight lives."""
        key = id(weight)
        if key not in self.row_major:
            rows, cols = weight.shape
            vector = 16 // weight.element_size()  # elements per 16-byte load
            tiles = weight.view(rows // 16, cols // 32, 32 // vector, 16, vector)
            self.row_major[key] = tiles.permute(0, 3, 1, 2, 4).reshape(rows, cols)
            weakref.finalize(weight, self.row_major.pop, key, None)
        return self.row_major[key]

    def _runner(self, device, experts, topk, swa_width):
        """vLLM's runner of this kind of layer on ``device``, made at its first call (every rank's together)."""
        key = (device, experts, topk, swa_width)
        if key not in self.runners:
            try:
                from vllm.models.deepseek_v41.amd.mono.runner import DSV41MonoLayer
            except ImportError as e:
                raise NotImplementedError("vLLM's mono decode needs vLLM") from e
            self.runners[key] = DSV41MonoLayer(
                dist.get_world_size(),
                dist.get_rank(),
                self.group,
                device,
                experts=experts,
                topk=topk,
                # the DSpark draft's runner takes one FP4 group an ug task (vLLM's draft model)
                ug_groups=1 if experts <= 128 else 2,
                swa_width=swa_width,
            )
        return self.runners[key]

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
        window_slots,
        window_lens,
        token_to_req,
        topk_indices,
        comp_block_table,
        hc_fn,
        hc_scale,
        hc_base,
        norm_weight,
        wqkv,
        wqkv_scale,
        q_norm_weight,
        kv_norm_weight,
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
        comp_cache=None,
        aux=None,
        x_partial=False,
        out_partial=False,
        shard_in=False,
        shard_out=False,
        ratio=2,
        fold=True,
        topk=6,
        tp_size=4,
        capture=False,
        layout="row_major",
        out=None,
        residual_out=None,
        post_out=None,
        comb_out=None,
        pre_out=None,
        select=None,
    ):
        """vLLM's (out, residual_out, post_out, comb_out, pre_out), the runner's own tensors as vLLM takes them (the
        output buffers are not written); the rows' records written into swa_cache. The routed experts as vLLM's
        loader leaves them (``layout`` moe_shuffled); wqkv, wqb and wob row-major again where they come
        preshuffled (``layout`` preshuffled). The hand-off flags change nothing: vLLM's runner sums every
        layer's MoE output over the group in the layer's last launch, and the next layer takes the sum whole.
        ``select(normed, qr)``: an index source's selection into topk_indices between the launches. ``capture``:
        vLLM's capture of a DSpark target layer's input into ``aux`` before the launches (``DeepseekV4Model.
        _run_layers``: the owed post's streams, then their mean)."""
        from vllm.models.deepseek_v41.amd.mono.runner import AttnWeights, MonoLayerWeights

        if capture:
            from vllm.model_executor.kernels.mhc import mhc_post_aiter

            torch.mean(mhc_post_aiter(x, residual, post, comb) if fold else residual, dim=1, out=aux)

        if layout == "preshuffled":
            wqkv, wqb, wob = (self._row_major(w) for w in (wqkv, wqb, wob))
        swa_width = window_slots.shape[1]
        runner = self._runner(x.device, router_weight.shape[0], topk, swa_width)
        attn = AttnWeights(
            0, wqkv, wqkv_scale, q_norm_weight, kv_norm_weight, wqb, wqb_scale, woa, woa_scale, wob, wob_scale,
            sink, cos_sin, ratio,
        )  # fmt: skip
        weights = MonoLayerWeights(
            attn, hc_fn, hc_scale, hc_base, norm_weight, ffn_hc_fn, ffn_hc_scale, ffn_hc_base, ffn_norm_weight,
            router_weight, correction_bias, w13, w13_scale, w2, w2_scale, shared_gate_up, shared_gate_up_scale,
            shared_down, shared_down_scale,
        )  # fmt: skip
        outs = runner.forward(
            weights,
            x,
            residual,
            post,
            comb,
            pre,
            positions,
            slots,
            swa_cache.squeeze(2),
            window_slots.unsqueeze(1),
            window_lens,
            token_to_req,
            topk_indices if ratio else None,
            None if comp_cache is None else comp_cache.squeeze(2),
            comp_block_table if ratio else None,
            fold=fold,
            select=select,
        )
        names = ("out", "residual_out", "post_out", "comb_out", "pre_out")
        return dict(zip(names, outs, strict=True))
