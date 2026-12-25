# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the contracts say, in torch, in float32: nothing rounded in between but what a contract rounds.

kimik3_post_attn: every rank's call is on the calling rank's device; the group's sums run in rank
order, as the TP group's all-reduces leave them on every rank.

A TP group holds the stream, the bank and the router, latent-down and latent-up weights alike on
every rank, and the launch has each rank compute its 1 / tp_size of those projections' rows and take
the rest from the ranks that computed them. So the reference takes each share from its rank's call:
on ranks that hold them alike it is sglang's layer, where every rank computes them whole.

kimik3_kda_front: the attention side's read (attn_res), the three projections each rounded to bf16, the
chain verify in ReplaySSM ring mode (kda_chain_verify_ring) and the gated output norm; the convolution's
state takes each live request's last three inputs, as sglang 0.5.23's convolution leaves it.

kimik3_mla_front: the attention side's read (attn_res), each projection and norm rounded to bf16, every packed
value rounded to bf16 before its float8 cast; the packed query's heads come from the ranks that own them, each
from its own call, as the launch takes them."""

import torch

from aklr.core.contract.reference import DistOpReference, OpReference
from aklr.core.contract.semantics import rounded_to_bfloat16
from aklr.plugins.aiter.provider.fused_moe.reference import FusedMoeReference
from aklr.plugins.sglang.layers.attn_residual.reference import AddAttnResReference, AttnResReference
from aklr.plugins.sglang.layers.kda_backend_hip.reference import HEAD_DIM, KdaChainVerifyRingReference

__all__ = [
    "ACT_BITS",
    "HEAD_DIM",
    "Kimik3KdaFrontReference",
    "Kimik3MlaFrontReference",
    "Kimik3PostAttnReference",
    "share",
]

# the routed experts' linears take their inputs in MXFP8 per 1 x 32, aiter's a8w4 arithmetic, as sglang's own
# experts under AITER_SITUV2_A8W4
ACT_BITS = 8
_SITU_BETA, _SITU_LINEAR_BETA = 4.0, 25.0
# the states' entries as words, to hold the ones a call does not write as they were
_WORDS = {torch.bfloat16: torch.int16, torch.float32: torch.int32}
_RINGS = ("ring_v", "ring_k", "ring_g", "ring_beta")


def share(rank: int, tp_size: int, rows: int) -> slice:
    """Rank ``rank``'s rows of a projection of ``rows`` rows that the group splits."""
    return slice(rank * rows // tp_size, (rank + 1) * rows // tp_size)


def _rms_norm(x, weight, eps):
    return x * (x.square().mean(dim=-1, keepdim=True) + eps).rsqrt() * weight.float()


def _seam(call, attention):
    """(p, x): the rank's stream with the attention's output on it, rounded to bf16, and the MoE's
    input, the bank's rows and p mixed and normalized (add_attn_res; a new block's prefix is empty)."""
    prefix = torch.zeros_like(call["prefix"]) if call["new_block"] else call["prefix"]
    seam = AddAttnResReference().reference(
        prefix=prefix,
        addend=attention.to(prefix.dtype),
        bank=call["bank"],
        score_weight=call["res_proj_weight"].float() * call["res_norm_weight"].float(),
        norm_weight=call["post_norm_weight"],
        score_eps=call["eps"],
        norm_eps=call["eps"],
        n_valid_rows=call["n_blocks"],
        write_bank=False,
    )
    return seam["prefix_out"].float(), seam["normalized"].float()


def _group_front(calls, xs):
    """The router's logits, in float32, and the latent input, rounded to bf16: each rank's share of their
    rows from its own x and weights."""
    ranks = range(len(calls))
    logits = torch.cat(
        [
            xs[q] @ c["router_weight"].float()[share(q, len(calls), c["router_weight"].shape[0])].T
            for q, c in zip(ranks, calls)
        ],
        dim=-1,
    )
    latent_in = torch.cat(
        [
            xs[q] @ c["latent_down_weight"].float()[share(q, len(calls), c["latent_down_weight"].shape[0])].T
            for q, c in zip(ranks, calls)
        ],
        dim=-1,
    )
    return logits, rounded_to_bfloat16(latent_in)


def _situ(gate, up):
    return (
        _SITU_BETA
        * torch.tanh(gate / _SITU_BETA)
        * torch.sigmoid(gate)
        * (_SITU_LINEAR_BETA * torch.tanh(up / _SITU_LINEAR_BETA))
    )


def _partials(call, x, logits, latent_in):
    """The rank's (latent, shared) partial sums, rounded to bf16: its experts' slice on the group's
    logits and latent input by its own correction_bias (aiter's fused_moe, SiTUv2, gate and up rows
    apart), its shared experts' on its own x."""
    gate, up = (x @ call["shared_gate_up_weight"].float().T).chunk(2, dim=-1)
    shared = rounded_to_bfloat16(_situ(gate, up)) @ call["shared_down_weight"].float().T
    scores = logits.sigmoid()
    ids = (scores + call["correction_bias"].float()).topk(call["topk"], dim=-1, sorted=True).indices
    weights = scores.gather(-1, ids)
    latent = FusedMoeReference().reference(
        hidden_states=latent_in.to(call["prefix"].dtype),
        w1=call["w1"],
        w2=call["w2"],
        topk_weights=weights / weights.sum(dim=-1, keepdim=True),
        topk_ids=ids,
        w1_scale=call["w1_scale"],
        w2_scale=call["w2_scale"],
        activation="situv2",
        doweight_stage1=False,
        gate_mode="separated",
        act_quant=ACT_BITS,
        beta=_SITU_BETA,
        linear_beta=_SITU_LINEAR_BETA,
    )["out"]
    return latent.float(), rounded_to_bfloat16(shared)


class Kimik3PostAttnReference(DistOpReference):
    def reference(self, calls, rank):
        """out: ``rank``'s stream after the attention's output, plus the MoE's output."""
        attention = rounded_to_bfloat16(
            sum(rounded_to_bfloat16(c["core"].float() @ c["o_weight"].float().T) for c in calls)
        )
        seams = [_seam(c, attention) for c in calls]
        xs = [x for _, x in seams]
        logits, latent_in = _group_front(calls, xs)
        partials = [_partials(c, x, logits, latent_in) for c, x in zip(calls, xs)]
        latent = rounded_to_bfloat16(sum(latent for latent, _ in partials))
        shared = rounded_to_bfloat16(sum(shared for _, shared in partials))
        # as sglang's latent tail (the rounding points of K3's latent tail kernel): the
        # latent times its norm weight, rounded to bf16, into latent_up; the product rescaled by the latent's
        # inverse RMS and rounded on its own, each rank on its rows
        z = latent.float()
        up = torch.cat(
            [
                rounded_to_bfloat16(
                    (
                        rounded_to_bfloat16(z * c["latent_norm_weight"].float())
                        @ c["latent_up_weight"]
                        .float()[share(q, len(calls), c["latent_up_weight"].shape[0])]
                        .T
                    )
                    * (z.square().mean(dim=-1, keepdim=True) + c["eps"]).rsqrt()
                )
                for q, c in enumerate(calls)
            ],
            dim=-1,
        )
        out = rounded_to_bfloat16(up) + shared + seams[rank][0]
        return {"out": out.to(calls[rank]["prefix"].dtype)}


class Kimik3KdaFrontReference(OpReference):
    def reference(
        self,
        *,
        prefix,
        bank,
        res_proj_weight,
        res_norm_weight,
        in_norm_weight,
        qkvg_weight,
        bfa_weight,
        fb_weight,
        conv_weight,
        conv_state,
        cache_indices,
        conv_window,
        window_indices,
        a_log,
        dt_bias,
        ssm_state,
        ring_v,
        ring_k,
        ring_g,
        ring_beta,
        onorm_weight,
        n_blocks,
        write_bank,
        eps,
        scale,
        lower_bound,
        **_,
    ):
        """core, then the bank, the convolution's state and windows and the rings as the call leaves them."""
        heads = a_log.shape[0]
        proj = heads * HEAD_DIM
        seam = AttnResReference().reference(
            prefix=prefix,
            bank=bank,
            score_weight=res_proj_weight.float() * res_norm_weight.float(),
            norm_weight=in_norm_weight,
            score_eps=eps,
            norm_eps=eps,
            n_valid_rows=n_blocks,
            write_bank=write_bank,
        )
        x = seam["normalized"].float()
        qkvg = rounded_to_bfloat16(x @ qkvg_weight.float().T)
        mixed, gate = qkvg[:, : 3 * proj], qkvg[:, 3 * proj :]
        bfa = rounded_to_bfloat16(x @ bfa_weight.float().T)
        f_a, b = bfa[:, :HEAD_DIM], bfa[:, HEAD_DIM : HEAD_DIM + heads]
        a = rounded_to_bfloat16(f_a @ fb_weight.float().T).view(-1, heads, HEAD_DIM)
        chain = KdaChainVerifyRingReference().reference(
            mixed_qkv=mixed.to(prefix.dtype),
            conv_weight=conv_weight,
            conv_state=conv_state,
            cache_indices=cache_indices,
            conv_window=conv_window,
            window_indices=window_indices,
            a=a.to(prefix.dtype),
            b=b.to(prefix.dtype),
            a_log=a_log,
            dt_bias=dt_bias,
            ssm_state=ssm_state,
            ring_v=ring_v,
            ring_k=ring_k,
            ring_g=ring_g,
            ring_beta=ring_beta,
            scale=scale,
            lower_bound=lower_bound,
        )
        out = chain.pop("output").float()
        core = (_rms_norm(out, onorm_weight, eps) * torch.sigmoid(gate.view(-1, heads, HEAD_DIM))).flatten(1)
        # a live request's slot: its last three convolution inputs, the state's rows before its tokens
        steps = conv_window.shape[1]
        state = conv_state.clone()
        slots, lines = cache_indices.tolist(), window_indices.tolist()
        written_slots = torch.zeros(conv_state.shape[0], dtype=torch.bool, device=conv_state.device)
        written_lines = torch.zeros(conv_window.shape[0], dtype=torch.bool, device=conv_window.device)
        for r, (slot, line) in enumerate(zip(slots, lines, strict=True)):
            if slot >= 0:
                inputs = torch.cat(
                    (conv_state[slot], mixed[r * steps : (r + 1) * steps].to(conv_state.dtype))
                )
                state[slot] = inputs[-3:]
                written_slots[slot] = written_lines[line] = True
        return {
            "core": core.to(prefix.dtype),
            "bank": seam["bank"],
            "conv_state": state,
            **chain,
            "written_slots": written_slots,
            "written_lines": written_lines,
        }

    @staticmethod
    def written(name, expected):
        """Which entries of state ``name`` the call writes, a flag an entry, from the reference's ``expected``:
        a live request's slot of conv_state, its line of conv_window, rows 0 to n_verify_tokens - 1 of its slot
        of each ring. None for a tensor the call writes whole."""
        slots, lines = expected["written_slots"], expected["written_lines"]
        shape = expected[name].shape
        if name == "conv_state":
            return slots.view(-1, 1, 1).expand(shape)
        if name == "conv_window":
            return lines.view(-1, 1, 1, 1).expand(shape)
        if name not in _RINGS:
            return None
        rows = torch.zeros(shape, dtype=torch.bool, device=slots.device)
        rows[slots, :, : expected["conv_window"].shape[1]] = True
        return rows

    def check(self, outputs, expected, schema):
        """Each tensor under its bound; a state's (``written``) over the entries the call writes only, and every
        other entry word for word as it was: over the whole pool the untouched entries would dilute the bound."""
        failures = {}
        for name, spec in schema.tensors().items():
            if not spec.error_bounds:
                continue
            actual, wanted = outputs[name], expected[name]
            written = self.written(name, expected)
            if written is not None:
                kept, words = ~written, _WORDS[actual.dtype]
                changed = int((actual[kept].view(words) != wanted[kept].view(words)).sum())
                if changed:
                    failures[name] = f"{changed} of the {int(kept.sum())} entries no token writes changed"
                    continue
                if not written.any():
                    continue
                actual, wanted = actual[written], wanted[written]
            is_passed, why = spec.error_bounds[0][1].compare(actual, wanted)
            if not is_passed:
                failures[name] = why
        return failures


def _mla_front(call):
    """One rank's call: (its heads' packed query [n_tokens, n_heads, packed_dim], k_nope, the rope columns, the
    gate, the bank as the call leaves it), in float32 at bf16 values."""
    heads, kv_lora, nope = call["kc_weight"].shape
    q_lora = call["q_a_norm_weight"].shape[0]
    seam = AttnResReference().reference(
        prefix=call["prefix"],
        bank=call["bank"],
        score_weight=call["res_proj_weight"].float() * call["res_norm_weight"].float(),
        norm_weight=call["in_norm_weight"],
        score_eps=call["eps"],
        norm_eps=call["eps"],
        n_valid_rows=call["n_blocks"],
        write_bank=call["write_bank"],
    )
    x = seam["normalized"].float()
    latent = rounded_to_bfloat16(x @ call["qkv_a_weight"].float().T)
    q_lat = rounded_to_bfloat16(_rms_norm(latent[:, :q_lora], call["q_a_norm_weight"], call["eps"]))
    k_nope = rounded_to_bfloat16(
        _rms_norm(latent[:, q_lora : q_lora + kv_lora], call["kv_a_norm_weight"], call["eps"])
    )
    q = rounded_to_bfloat16(q_lat @ call["q_b_weight"].float().T).view(x.shape[0], heads, -1)
    absorbed = rounded_to_bfloat16(torch.einsum("thn,hkn->thk", q[..., :nope], call["kc_weight"].float()))
    packed = torch.cat([absorbed, q[..., nope:]], dim=-1)
    gate = rounded_to_bfloat16(x @ call["g_weight"].float().T)
    return packed, k_nope, latent[:, q_lora + kv_lora :], gate, seam["bank"]


class Kimik3MlaFrontReference(DistOpReference):
    def reference(self, calls, rank):
        """q_packed (every rank's heads, each from its own call), then ``rank``'s k_nope8, k_pe8, gate and bank."""
        fronts = [_mla_front(c) for c in calls]
        group = torch.cat([packed for packed, *_ in fronts], dim=1)
        call = calls[rank]
        kernel_heads = call["q_packed"].shape[1]
        heads = torch.arange(kernel_heads, device=group.device) % group.shape[1]
        _, k_nope, k_pe, gate, bank = fronts[rank]
        fp8 = call["q_packed"].dtype
        return {
            "q_packed": group[:, heads].to(fp8),
            "k_nope8": k_nope.to(fp8),
            "k_pe8": k_pe.to(fp8),
            "gate": gate.to(call["prefix"].dtype),
            "bank": bank,
        }
