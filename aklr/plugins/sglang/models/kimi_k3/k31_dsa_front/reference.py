# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""kimik3_dsa_front: the layer's front in float32, each hand-off of SGLang's rounded once to the dtype SGLang holds it
in: the attention residual's read, fused_qkv_a, the q_a and kv_a norms, this rank's heads of q_b and their absorb, the
indexer's [wk | weights_proj] and wq_b GEMMs and what follows them (dsa_indexer's NoPE tail), and g_proj. SGLang's own
fused_qkv_a, [wk | weights_proj] and g_proj GEMMs round more than once. The query's heads come from the ranks that own
them, each from its own call."""

import torch

from aklr.core.contract.reference import DistOpReference
from aklr.core.contract.semantics import rounded_to_bfloat16
from aklr.plugins.sglang.layers.dsa_indexer.reference import (
    FP8_MAX,
    HEAD_DIM,
    fp8_scales,
    k_norm,
    restated_scale_steps,
    stored_index_cache,
)

__all__ = ["KimiK3DsaFrontReference", "local_slots"]


def _rms_norm(x, weight, eps):
    return rounded_to_bfloat16(x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight.float())


def _mixed(call):
    """(x, the layer's normed input, bf16): the rows bank[:, :n_blocks] and the prefix, scored, mixed, normed."""
    prefix = call["prefix"].float()
    rows = torch.cat((call["bank"][:, : call["n_blocks"]].float(), prefix[:, None]), dim=1)
    score_weight = call["res_norm_weight"].float() * call["res_proj_weight"].float()
    scores = (rows @ score_weight) * torch.rsqrt(rows.square().mean(-1) + call["eps"])
    mix = (torch.softmax(scores, dim=-1)[..., None] * rows).sum(dim=1)
    return _rms_norm(mix, call["in_norm_weight"], call["eps"])


def local_slots(out_cache_loc, world, rank):
    """(this rank's rows, their local index-K slots): a widened slot s is rank s % world's, at its row s // world;
    slot 0, SGLang's graph padding, is no rank's."""
    owned = (out_cache_loc > 0) & (out_cache_loc % world == rank)
    return owned, out_cache_loc[owned] // world


def _front(call) -> dict:
    """One rank's call: its heads' query, the latent rows and the indexer's GEMM outputs; float32 at bf16 values."""
    heads, kv_lora, nope = call["kc_weight"].shape
    q_lora = call["q_a_norm_weight"].shape[0]
    x = _mixed(call)
    latent = rounded_to_bfloat16(x @ call["qkv_a_weight"].float().T)
    q_latent = _rms_norm(latent[:, :q_lora], call["q_a_norm_weight"], call["eps"])
    q_b = rounded_to_bfloat16(q_latent @ call["q_b_weight"].float().T).view(x.shape[0], heads, -1)
    absorbed = rounded_to_bfloat16(torch.einsum("thn,hkn->thk", q_b[..., :nope], call["kc_weight"].float()))
    return {
        "q_nope": absorbed,
        "q_pe": q_b[..., nope:],
        "q_latent": q_latent,
        "x": x,
        "k_nope": _rms_norm(latent[:, q_lora : q_lora + kv_lora], call["kv_a_norm_weight"], call["eps"]),
        "k_pe": latent[:, q_lora + kv_lora :],
        "gate": rounded_to_bfloat16(x @ call["g_weight"].float().T),
        "key_gate": rounded_to_bfloat16(x @ call["k_gate_weight"].float().T),
        "query": rounded_to_bfloat16(q_latent @ call["wq_b_weight"].float().T),
    }


class KimiK3DsaFrontReference(DistOpReference):
    def reference(self, calls, rank):
        """q_nope and q_pe over every rank's heads (each from its own call), then ``rank``'s other rows, its indexer
        query and head weights, its keys in the index-K cache, and the slots it wrote, for check."""
        fronts = [_front(c) for c in calls]
        own, call = fronts[rank], calls[rank]
        dtype = call["prefix"].dtype
        rows = call["prefix"].shape[0]
        heads = own["key_gate"].shape[1] - HEAD_DIM
        key = k_norm(
            own["key_gate"][:, :HEAD_DIM], call["k_norm_weight"], call["k_norm_bias"], call["k_norm_eps"]
        )
        owned, slots = local_slots(call["out_cache_loc"], len(calls), rank)
        query = own["query"].view(rows, heads, HEAD_DIM)
        scales = fp8_scales(query)
        gate = rounded_to_bfloat16(own["key_gate"][:, HEAD_DIM:] * heads**-0.5)
        out = {name: own[name].to(dtype) for name in ("q_latent", "x", "k_nope", "k_pe", "gate")}
        bank = call["bank"].clone()
        if call["write_bank"]:
            bank[:, call["n_blocks"]] = call["prefix"]
        return {
            "bank": bank,
            "q_nope": torch.cat([f["q_nope"] for f in fronts], dim=1).to(dtype),
            "q_pe": torch.cat([f["q_pe"] for f in fronts], dim=1).to(dtype),
            **out,
            "q_fp8": (query / scales[..., None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn),
            "head_weights": gate * scales * HEAD_DIM**-0.5,
            "index_k_cache": stored_index_cache(
                call["index_k_cache"], slots, key[owned], fp8_scales(key)[owned]
            ),
            "written_slots": slots,
        }

    def check(self, outputs, expected, schema):
        """``OpReference.check``, a key stored at twice or half the reference's scale restated at it (dsa_indexer's
        check: another summation order can carry a key's amax across a power of two times 448)."""
        cache = restated_scale_steps(
            outputs["index_k_cache"], expected["index_k_cache"], expected["written_slots"]
        )
        return super().check({**outputs, "index_k_cache": cache}, expected, schema)
