# Created by OpenAI
"""Sequential mathematical oracle; deliberately independent of the Gluon kernels.

Inputs use contiguous Q/K/V/Z and B/A projections. An FP32 recurrence provides the
numerical oracle; BF16 interfaces and the FP8 quantization boundary are explicit.
This implementation is for correctness and must not be used as a speed baseline.
"""

import itertools

import torch
import torch.nn.functional as F

from aklr.core.contract.reference import OpReference
from aklr.core.contract.semantics import SqnrBound

__all__ = [
    "MROPE_SECTION",
    "ROTARY_DIM",
    "GatedAttentionBf16CacheReference",
    "GatedAttentionGroupFp8QuantReference",
    "GatedAttentionReference",
    "GdnDecodeGroupFp8QuantReference",
    "GdnDecodeReference",
    "GdnPrefillCoreReference",
    "GdnPrefillGroupFp8QuantReference",
    "GdnPrefillReference",
    "GdnReplayCommitReference",
    "GdnPrefillSigmoidGateReference",
    "GdnReplayVerifyTokenFp8QuantReference",
    "GdnSigmoidNormTokenFp8QuantReference",
    "GdnVerifyGroupFp8QuantReference",
    "GdnVerifyReference",
    "GdnVerifyTokenFp8QuantReference",
]

# A full-attention head's rotary part: NeoX RoPE on its first 64 channels, whose 32
# frequencies Qwen3.5's interleaved mRoPE splits over the temporal, height and width positions
ROTARY_DIM = 64
MROPE_SECTION = (11, 11, 10)


def _prefill(
    projected_qkvz,
    projected_ba,
    conv_state,
    delta_state,
    cache_indices,
    cu_seqlens,
    has_initial_state,
    conv_weight,
    conv_bias,
    a_log,
    dt_bias,
    norm_weight,
    *,
    scale,
    eps=1e-6,
    gate_activation=F.silu,
    **_,
):
    slots, heads, value_dim, key_dim = delta_state.shape
    channels = conv_state.shape[1]
    key_heads = (channels - heads * value_dim) // (2 * key_dim)
    if heads % key_heads or norm_weight.numel() != value_dim:
        raise ValueError("unsupported head dimensions")
    rows = projected_qkvz.shape[0]
    starts = cu_seqlens.cpu().tolist()
    indices = cache_indices.cpu().tolist()
    initial = has_initial_state.cpu().tolist()
    if (
        len(starts) != len(indices) + 1
        or len(initial) != len(indices)
        or starts[0] != 0
        or starts[-1] != rows
        or any(a >= b for a, b in itertools.pairwise(starts))
        or len(set(indices)) != len(indices)
        or any(i < 0 or i >= slots for i in indices)
    ):
        raise ValueError("invalid sequence or state-slot metadata")
    conv_result, state_result = conv_state.clone(), delta_state.clone()
    output = torch.empty((rows, heads, value_dim), dtype=torch.bfloat16, device=projected_qkvz.device)
    ratio = heads // key_heads
    q_width, k_width = key_heads * key_dim, key_heads * key_dim
    taps = conv_weight.shape[1]
    if conv_state.shape[2] != taps - 1:
        raise ValueError("convolution history and taps disagree")
    for seq, slot in enumerate(indices):
        history = conv_state[slot].clone() if initial[seq] else torch.zeros_like(conv_state[slot])
        state = (
            delta_state[slot].float()
            if initial[seq]
            else torch.zeros_like(delta_state[slot], dtype=torch.float32)
        )
        for token in range(starts[seq], starts[seq + 1]):
            raw = projected_qkvz[token, :channels]
            window = torch.cat((history, raw[:, None]), dim=1)
            conv = (window.float() * conv_weight.float()).sum(dim=1) + conv_bias.float()
            activated = F.silu(conv).to(torch.bfloat16)
            history = window[:, 1:]
            q = activated[:q_width].reshape(key_heads, key_dim).float()
            k = activated[q_width : q_width + k_width].reshape(key_heads, key_dim).float()
            q = (q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)).to(torch.bfloat16).float()
            k = (k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)).to(torch.bfloat16).float()
            q, k = q.repeat_interleave(ratio, 0), k.repeat_interleave(ratio, 0)
            v = activated[q_width + k_width :].reshape(heads, value_dim).float()
            b, a = projected_ba[token].float().split(heads)
            beta = b.sigmoid().to(torch.bfloat16).float()
            decay = torch.exp(-torch.exp(a_log.float()) * F.softplus(a + dt_bias.float()))
            state = state * decay[:, None, None]
            prediction = (state * k[:, None, :]).sum(dim=-1)
            update = (v - prediction) * beta[:, None]
            state = state + update[:, :, None] * k[:, None, :]
            core = ((state * q[:, None, :]).sum(dim=-1) * scale).to(torch.bfloat16).float()
            gate = projected_qkvz[token, channels:].reshape(heads, value_dim).float()
            normalized = core * torch.rsqrt(core.square().mean(-1, keepdim=True) + eps)
            output[token] = (normalized * norm_weight.float() * gate_activation(gate)).to(torch.bfloat16)
        conv_result[slot] = history
        state_result[slot] = state.to(state_result.dtype)
    scales = output.float().abs().amax(dim=-1).clamp_min(1e-10) / 448.0
    values = (output.float() / scales[..., None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return output, conv_result, state_result, values.reshape(rows, -1), scales


def _decode(
    projected_qkvz,
    projected_ba,
    conv_state,
    delta_state,
    cache_indices,
    conv_weight,
    a_log,
    dt_bias,
    norm_weight,
    *,
    scale,
    eps=1e-6,
    **_,
):
    """One decode token per row, in float32 between the BF16 and FP8 rounding points.

    Rounding points: each convolution tap's product to BF16, summed in FP32 oldest
    tap first (as SGLang's decode convolution does); the SiLU convolution output, beta
    and the core output to BF16 (the tensors SGLang keeps between its decode
    kernels); the gated RMS-normalized output to BF16, then the per-head E4M3FN
    values. A row with cache index -1 is padding: its core output is zero and no
    state changes.
    """
    slots, heads, value_dim, key_dim = delta_state.shape
    channels = conv_state.shape[1]
    key_heads = (channels - heads * value_dim) // (2 * key_dim)
    if heads % key_heads or norm_weight.numel() != value_dim:
        raise ValueError("unsupported head dimensions")
    if conv_state.shape[2] != conv_weight.shape[1] - 1:
        raise ValueError("convolution history and taps disagree")
    rows = projected_qkvz.shape[0]
    indices = cache_indices.tolist()
    live = [i for i in indices if i != -1]
    if len(indices) != rows or len(set(live)) != len(live) or any(i < -1 or i >= slots for i in indices):
        raise ValueError("invalid state-slot metadata")
    conv_result, state_result = conv_state.clone(), delta_state.clone()
    core = torch.zeros((rows, heads, value_dim), dtype=torch.float32, device=projected_qkvz.device)
    ratio, width = heads // key_heads, key_heads * key_dim
    for row, slot in enumerate(indices):
        if slot == -1:
            continue
        window = torch.cat((conv_state[slot], projected_qkvz[row, :channels, None]), 1)
        # each tap's product rounds to BF16; FP32 sums them, the oldest tap first
        taps = (window.float() * conv_weight.float()).to(torch.bfloat16).float()
        conv = ((taps[:, 0] + taps[:, 1]) + taps[:, 2]) + taps[:, 3]
        activated = F.silu(conv.float()).to(torch.bfloat16).float()
        conv_result[slot] = window[:, 1:]
        q = activated[:width].reshape(key_heads, key_dim)
        k = activated[width : 2 * width].reshape(key_heads, key_dim)
        q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) * scale
        k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
        q, k = q.repeat_interleave(ratio, 0), k.repeat_interleave(ratio, 0)
        v = activated[2 * width :].reshape(heads, value_dim)
        b, a = projected_ba[row].float().split(heads)
        beta = b.sigmoid().to(torch.bfloat16).float()
        decay = torch.exp(-torch.exp(a_log.float()) * F.softplus(a + dt_bias.float()))
        state = delta_state[slot].float() * decay[:, None, None]
        update = (v - (state * k[:, None, :]).sum(dim=-1)) * beta[:, None]
        state = state + update[:, :, None] * k[:, None, :]
        core[row] = (state * q[:, None, :]).sum(dim=-1).to(torch.bfloat16).float()
        state_result[slot] = state.float()
    gate = projected_qkvz[:, channels:].reshape(rows, heads, value_dim).float()
    normalized = core * torch.rsqrt(core.square().mean(-1, keepdim=True) + eps)
    normalized = (normalized * norm_weight.float() * F.silu(gate)).to(torch.bfloat16)
    scales = normalized.float().abs().amax(dim=-1).clamp_min(1e-10) / 448.0
    values = (normalized.float() / scales[..., None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return normalized, conv_result, state_result, values.reshape(rows, -1), scales


class GdnPrefillGroupFp8QuantReference(OpReference):
    def reference(self, **call):
        """The recurrence (_prefill); the BF16 output and its FP8 values and scales, then both
        final state pools."""
        normalized, conv_state, delta_state, values, scales = _prefill(**call)
        return {
            "normalized": normalized,
            "values": values,
            "scales": scales,
            "conv_state": conv_state,
            "delta_state": delta_state,
        }


class GdnPrefillReference(OpReference):
    def reference(self, **call):
        """The recurrence (_prefill); the BF16 output, then both final state pools."""
        normalized, conv_state, delta_state, _, _ = _prefill(**call)
        return {"normalized": normalized, "conv_state": conv_state, "delta_state": delta_state}


class GdnPrefillSigmoidGateReference(OpReference):
    def reference(self, **call):
        """The recurrence (_prefill) from a BF16 state pool, carried in FP32 over a sequence and
        rounded to BF16 where it is written back, with the sigmoid of Z as the output gate; the
        BF16 output, then both final state pools."""
        normalized, conv_state, delta_state, _, _ = _prefill(**call, gate_activation=torch.sigmoid)
        return {"normalized": normalized, "conv_state": conv_state, "delta_state": delta_state}


class GdnDecodeGroupFp8QuantReference(OpReference):
    def reference(self, **call):
        """The decode (_decode); the FP8 values and scales, then both final state pools."""
        _, conv_state, delta_state, values, scales = _decode(**call)
        return {"values": values, "scales": scales, "conv_state": conv_state, "delta_state": delta_state}


class GdnDecodeReference(OpReference):
    def reference(self, **call):
        """The decode (_decode); the BF16 output, then both final state pools."""
        normalized, conv_state, delta_state, _, _ = _decode(**call)
        return {"normalized": normalized, "conv_state": conv_state, "delta_state": delta_state}


class GdnReplayCommitReference(OpReference):
    def reference(
        self,
        *,
        checkpoint,
        ring_d,
        ring_d_lo,
        ring_k,
        ring_k_lo,
        ring_g,
        state_indices,
        replay_indices,
        write_pos,
        cache_base,
        is_flush,
        accept_lens,
        track_indices,
        track_steps,
        **_,
    ):
        """Each request walks its records from its checkpoint in FP64, all layers and heads at once; the fold
        and the track snapshot store the state after their record counts, rounded to BF16."""
        ring_len = ring_g.shape[-1]
        group = ring_d.shape[2] // ring_k.shape[2]
        out = checkpoint.clone()
        folded = torch.zeros(state_indices.shape, dtype=torch.int32, device=checkpoint.device)
        for i, slot in enumerate(state_indices.tolist()):
            if slot < 0:
                continue
            row = int(replay_indices[i])
            records, base = int(write_pos[row]), int(cache_base[row])
            stores = {}
            if int(is_flush[row]) != 0:
                stores.setdefault(min(records, ring_len), []).append(slot)
                folded[i] = min(records, ring_len)
            if int(track_steps[i]) >= 0 and int(track_indices[i]) >= 0:
                j = min(max(records - int(accept_lens[i]) + int(track_steps[i]) + 1, 0), ring_len)
                stores.setdefault(j, []).append(int(track_indices[i]))
            if not stores:
                continue
            state = checkpoint[:, slot].double()
            for j in range(max(stores) + 1):
                for target in stores.get(j, ()):
                    out[:, target] = state.to(out.dtype)
                if j == max(stores):
                    break
                p = (base + j) % ring_len
                decay = torch.exp(ring_g[:, row, :, p].double())
                # the high and low BF16 parts summed in FP32, as the contract states
                update = (ring_d[:, row, :, p].float() + ring_d_lo[:, row, :, p].float()).double()
                key = (
                    (ring_k[:, row, :, p].float() + ring_k_lo[:, row, :, p].float())
                    .double()
                    .repeat_interleave(group, 1)
                )
                state = state * decay[..., None, None] + update[..., :, None] * key[..., None, :]
        return {"folded": folded, "checkpoint": out}


def _verify(
    projected_qkvz,
    projected_ba,
    conv_state,
    delta_state,
    cache_indices,
    inter_indices,
    inter_ssm,
    inter_conv,
    conv_weight,
    a_log,
    dt_bias,
    norm_weight,
    *,
    scale,
    eps=1e-6,
    draft_tokens=4,
    **_,
):
    """A draft chain per request, in float32 between the BF16 and FP8 rounding points.

    Rounding points as decode's, but beta is not rounded and the state stays unrounded
    along the chain (sglang's verify kernel keeps it in FP32): only its copy after each
    draft token rounds, to inter_ssm's dtype. A request with cache index -1 is padding:
    its core output is zero and no state or buffer row changes.
    """
    slots, heads, value_dim, key_dim = delta_state.shape
    channels = conv_state.shape[1]
    key_heads = (channels - heads * value_dim) // (2 * key_dim)
    if heads % key_heads or norm_weight.numel() != value_dim:
        raise ValueError("unsupported head dimensions")
    if conv_state.shape[2] != conv_weight.shape[1] - 1 or inter_conv.shape[2] != draft_tokens + 2:
        raise ValueError("convolution history and taps disagree")
    rows = projected_qkvz.shape[0]
    indices, buffer_rows = cache_indices.tolist(), inter_indices.tolist()
    live = [i for i in indices if i != -1]
    if (
        rows != draft_tokens * len(indices)
        or len(set(live)) != len(live)
        or any(i < -1 or i >= slots for i in indices)
        or len(set(buffer_rows)) != len(buffer_rows)
        or inter_ssm.shape[1] < draft_tokens
    ):
        raise ValueError("invalid state-slot metadata")
    conv_result, ssm_result, window_result = conv_state.clone(), inter_ssm.clone(), inter_conv.clone()
    core = torch.zeros((rows, heads, value_dim), dtype=torch.float32, device=projected_qkvz.device)
    ratio, width = heads // key_heads, key_heads * key_dim
    for request, (slot, buffer_row) in enumerate(zip(indices, buffer_rows, strict=True)):
        if slot == -1:
            continue
        first = request * draft_tokens
        window = torch.cat((conv_state[slot], projected_qkvz[first : first + draft_tokens, :channels].T), 1)
        window_result[buffer_row] = window[:, 1:]
        conv_result[slot] = window[:, -3:]
        state = delta_state[slot].float()
        for step in range(draft_tokens):
            row = first + step
            # each tap's product rounds to BF16; FP32 sums them, the oldest tap first
            taps = (window[:, step : step + 4].float() * conv_weight.float()).to(torch.bfloat16).float()
            conv = ((taps[:, 0] + taps[:, 1]) + taps[:, 2]) + taps[:, 3]
            activated = F.silu(conv.float()).to(torch.bfloat16).float()
            q = activated[:width].reshape(key_heads, key_dim)
            k = activated[width : 2 * width].reshape(key_heads, key_dim)
            q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) * scale
            k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
            q, k = q.repeat_interleave(ratio, 0), k.repeat_interleave(ratio, 0)
            v = activated[2 * width :].reshape(heads, value_dim)
            b, a = projected_ba[row].float().split(heads)
            decay = torch.exp(-torch.exp(a_log.float()) * F.softplus(a + dt_bias.float()))
            state = state * decay[:, None, None]
            update = (v - (state * k[:, None, :]).sum(dim=-1)) * b.sigmoid()[:, None]
            state = state + update[:, :, None] * k[:, None, :]
            core[row] = (state * q[:, None, :]).sum(dim=-1).to(torch.bfloat16).float()
            ssm_result[buffer_row, step] = state.to(inter_ssm.dtype)
    gate = projected_qkvz[:, channels:].reshape(rows, heads, value_dim).float()
    normalized = core * torch.rsqrt(core.square().mean(-1, keepdim=True) + eps)
    normalized = (normalized * norm_weight.float() * F.silu(gate)).to(torch.bfloat16)
    return normalized, conv_result, ssm_result, window_result


def _fp8_rows(normalized, groups):
    """E4M3FN values and FP32 scales of BF16 ``normalized`` [rows, heads, dim], one scale per
    ``groups`` of each row (per head: heads; per row: 1)."""
    rows = normalized.shape[0]
    grouped = normalized.float().reshape(rows, groups, -1)
    scales = grouped.abs().amax(dim=-1).clamp_min(1e-10) / 448.0
    values = (grouped / scales[..., None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return values.reshape(rows, -1), scales


class GdnVerifyGroupFp8QuantReference(OpReference):
    def reference(self, **call):
        """The verify (_verify); the per-head FP8 values and scales, then the changed state and
        buffers."""
        normalized, conv_state, inter_ssm, inter_conv = _verify(**call)
        values, scales = _fp8_rows(normalized, normalized.shape[1])
        return {
            "values": values,
            "scales": scales,
            "conv_state": conv_state,
            "inter_ssm": inter_ssm,
            "inter_conv": inter_conv,
        }


class GdnVerifyTokenFp8QuantReference(OpReference):
    def reference(self, **call):
        """The verify (_verify); the per-row FP8 values and scales, then the changed state and
        buffers."""
        normalized, conv_state, inter_ssm, inter_conv = _verify(**call)
        values, scales = _fp8_rows(normalized, 1)
        return {
            "values": values,
            "scales": scales,
            "conv_state": conv_state,
            "inter_ssm": inter_ssm,
            "inter_conv": inter_conv,
        }


class GdnVerifyReference(OpReference):
    def reference(self, **call):
        """The verify (_verify); the BF16 output, then the changed state and buffers."""
        normalized, conv_state, inter_ssm, inter_conv = _verify(**call)
        return {
            "normalized": normalized,
            "conv_state": conv_state,
            "inter_ssm": inter_ssm,
            "inter_conv": inter_conv,
        }


class GdnPrefillCoreReference(OpReference):
    def reference(
        self,
        *,
        projected_qkvz,
        projected_ba,
        conv_state,
        delta_state,
        cache_indices,
        cu_seqlens,
        has_initial_state,
        track_chunk_idx,
        track_state,
        conv_weight,
        a_log,
        dt_bias,
        scale,
        **_,
    ):
        """Token by token in FP32 between the BF16 rounding points: the convolution's SiLU output,
        the normalized Q and K, beta and the core output. The FP32 state before chunk
        track_chunk_idx of a sequence (64 tokens a chunk) is its snapshot."""
        _, heads, value_dim, key_dim = delta_state.shape
        channels = conv_state.shape[1]
        key_heads = (channels - heads * value_dim) // (2 * key_dim)
        rows = projected_qkvz.shape[0]
        starts, indices = cu_seqlens.tolist(), cache_indices.tolist()
        initial, track = has_initial_state.tolist(), track_chunk_idx.tolist()
        conv_result, state_result, track_result = conv_state.clone(), delta_state.clone(), track_state.clone()
        core = torch.empty((rows, heads, value_dim), dtype=torch.bfloat16, device=projected_qkvz.device)
        ratio, width = heads // key_heads, key_heads * key_dim
        weight, decay_rate = conv_weight.float(), torch.exp(a_log.float())
        for seq, slot in enumerate(indices):
            history = (
                conv_state[slot].float()
                if initial[seq]
                else conv_state.new_zeros(conv_state[slot].shape).float()
            )
            state = (
                delta_state[slot].float()
                if initial[seq]
                else torch.zeros_like(delta_state[slot], dtype=torch.float32)
            )
            for token in range(starts[seq], starts[seq + 1]):
                local = token - starts[seq]
                if local % 64 == 0 and local // 64 == track[seq]:
                    track_result[seq] = state
                window = torch.cat((history, projected_qkvz[token, :channels, None].float()), dim=1)
                activated = F.silu((window * weight).sum(dim=1)).to(torch.bfloat16).float()
                history = window[:, 1:]
                q = activated[:width].reshape(key_heads, key_dim)
                k = activated[width : 2 * width].reshape(key_heads, key_dim)
                q = (q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)).to(torch.bfloat16).float()
                k = (k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)).to(torch.bfloat16).float()
                q, k = q.repeat_interleave(ratio, 0), k.repeat_interleave(ratio, 0)
                v = activated[2 * width :].reshape(heads, value_dim)
                b, a = projected_ba[token].float().split(heads)
                beta = b.sigmoid().to(torch.bfloat16).float()
                state = state * torch.exp(-decay_rate * F.softplus(a + dt_bias.float()))[:, None, None]
                update = (v - (state * k[:, None, :]).sum(dim=-1)) * beta[:, None]
                state = state + update[:, :, None] * k[:, None, :]
                core[token] = ((state * q[:, None, :]).sum(dim=-1) * scale).to(torch.bfloat16)
            conv_result[slot] = history.to(conv_state.dtype)
            state_result[slot] = state.to(delta_state.dtype)
        return {
            "core": core,
            "conv_state": conv_result,
            "delta_state": state_result,
            "track_state": track_result,
        }


class GdnSigmoidNormTokenFp8QuantReference(OpReference):
    def reference(self, *, core, gate, norm_weight, eps=1e-6, **_):
        """Each head RMS-normalized in FP32, times norm_weight and sigmoid(gate), rounded to BF16,
        then one E4M3FN scale per row."""
        x = core.float()
        normalized = (
            x
            * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
            * norm_weight.float()
            * gate.float().sigmoid()
        )
        values, scales = _fp8_rows(normalized.to(torch.bfloat16), 1)
        return {"values": values, "scales": scales}


def _split(x, dtype):
    """FP32 ``x`` as a high part in ``dtype`` and the low part (the rest) in ``dtype``."""
    high = x.to(dtype)
    return high, (x - high.float()).to(dtype)


# A ring record's high + low sum, over the positions a call writes, against the reference's. The two
# BF16 parts hold the FP32 record to 2**-16 of it (105 dB, whichever way the high part rounds), and
# sglang's commit folds their sum into the checkpoint; a record whose low part is not written keeps
# BF16 alone, 55.7 dB at any size, which the parts' own bounds pass. Another correct kernel's sums
# differ by its FP32 summation order (above 100 dB) and, where its SiLU rounds a channel to the
# next BF16 value, by that step in one key or value (about 80 dB when it falls on a single request).
_RING_RECORD_SNR = SqnrBound(min_sqnr_db=70.0)


class GdnReplayVerifyTokenFp8QuantReference(OpReference):
    def check(self, outputs, expected, schema):
        """``OpReference.check``, and each written ring record's high + low sum (updates, keys)
        against the reference's under ``_RING_RECORD_SNR``: the parts' own bounds allow a high
        part one BF16 ulp from the reference's with the low part making up for it, and so cannot
        tell a low part that was never written."""
        failures = super().check(outputs, expected, schema)
        written = expected["ring_written"]
        for high, low in (("ring_d", "ring_d_lo"), ("ring_k", "ring_k_lo")):
            rows = written[:, None, :, None].expand_as(expected[high])
            actual = outputs[high].float() + outputs[low].float()
            wanted = expected[high].float() + expected[low].float()
            is_within, detail = _RING_RECORD_SNR.compare(actual[rows], wanted[rows])
            if not is_within:
                failures[f"{high} + {low}"] = detail
        return failures

    def reference(
        self,
        *,
        projected_qkvz,
        projected_ba,
        conv_state,
        delta_state,
        cache_indices,
        replay_indices,
        inter_indices,
        inter_conv,
        ring_d,
        ring_d_lo,
        ring_k,
        ring_k_lo,
        ring_g,
        write_pos,
        cache_base,
        conv_weight,
        a_log,
        dt_bias,
        norm_weight,
        scale,
        eps=1e-6,
        draft_tokens=4,
        **_,
    ):
        """A draft chain per request against the ReplaySSM ring, in FP32 between the rounding points.

        The request's checkpoint (its delta_state slot, unchanged) is first advanced over the
        ring's committed history: write_pos records from cache_base on, each decaying the state
        by exp(g) and adding d k^T, d and k being the sum of their high and low parts. Then each
        draft token applies the gated delta rule as the decode reference does (conv, SiLU and
        L2 norms with their BF16 rounding points), with an unrounded FP32 state; its update
        u = beta (v - e^g h k) and the normalized key are written to the ring at position
        (cache_base + write_pos + t) mod ring_len while write_pos + t < ring_len, split into
        high and low BF16 parts, and its g in FP32. The core rounds to BF16, is gated
        RMS-normalized with norm_weight and sigmoid of the row's Z, rounded to BF16 and
        quantized per row to E4M3FN. A request whose cache index is -1 is padding: zero
        core, no state, window or ring change. ``ring_written`` holds the (ring row, position)
        pairs written, for ``check``.
        """
        slots, heads, value_dim, key_dim = delta_state.shape
        channels = conv_state.shape[1]
        key_heads = (channels - heads * value_dim) // (2 * key_dim)
        ring_len = ring_g.shape[-1]
        rows = projected_qkvz.shape[0]
        indices = cache_indices.tolist()
        live = [i for i in indices if i != -1]
        # a padding request names no row of its own (sglang zero-fills its request slot)
        live_rings = [r for r, i in zip(replay_indices.tolist(), indices) if i != -1]
        live_windows = [r for r, i in zip(inter_indices.tolist(), indices) if i != -1]
        if (
            rows != draft_tokens * len(indices)
            or len(set(live)) != len(live)
            or any(i < -1 or i >= slots for i in indices)
            or len(set(live_rings)) != len(live_rings)
            or len(set(live_windows)) != len(live_windows)
            or heads % key_heads
        ):
            raise ValueError("invalid state-slot metadata")
        conv_result, window_result = conv_state.clone(), inter_conv.clone()
        d_full = ring_d.float() + ring_d_lo.float()
        k_full = ring_k.float() + ring_k_lo.float()
        d_hi, d_lo, k_hi, k_lo, g_out = (
            ring_d.clone(),
            ring_d_lo.clone(),
            ring_k.clone(),
            ring_k_lo.clone(),
            ring_g.clone(),
        )
        core = torch.zeros((rows, heads, value_dim), dtype=torch.float32, device=projected_qkvz.device)
        written = torch.zeros((ring_g.shape[0], ring_len), dtype=torch.bool, device=ring_g.device)
        ratio, width = heads // key_heads, key_heads * key_dim
        for request, (slot, ridx, wrow) in enumerate(
            zip(indices, replay_indices.tolist(), inter_indices.tolist(), strict=True)
        ):
            if slot == -1:
                continue
            first = request * draft_tokens
            window = torch.cat(
                (conv_state[slot], projected_qkvz[first : first + draft_tokens, :channels].T), 1
            )
            window_result[wrow] = window[:, 1:]
            conv_result[slot] = window[:, -3:]
            state = delta_state[slot].float()
            wp, base = int(write_pos[ridx]), int(cache_base[ridx])
            for c in range(wp):
                p = (base + c) % ring_len
                kc = k_full[ridx, :, p].repeat_interleave(ratio, 0)
                state = state * torch.exp(ring_g[ridx, :, p].float())[:, None, None]
                state = state + d_full[ridx, :, p][:, :, None] * kc[:, None, :]
            for step in range(draft_tokens):
                row = first + step
                taps = (window[:, step : step + 4].float() * conv_weight.float()).to(torch.bfloat16).float()
                conv = ((taps[:, 0] + taps[:, 1]) + taps[:, 2]) + taps[:, 3]
                activated = F.silu(conv).to(torch.bfloat16).float()
                q = activated[:width].reshape(key_heads, key_dim)
                k = activated[width : 2 * width].reshape(key_heads, key_dim)
                q = q / torch.sqrt(q.square().sum(-1, keepdim=True) + 1e-6) * scale
                k = k / torch.sqrt(k.square().sum(-1, keepdim=True) + 1e-6)
                qh, kh = q.repeat_interleave(ratio, 0), k.repeat_interleave(ratio, 0)
                v = activated[2 * width :].reshape(heads, value_dim)
                b, a = projected_ba[row].float().split(heads)
                g = -torch.exp(a_log.float()) * F.softplus(a + dt_bias.float())
                state = state * torch.exp(g)[:, None, None]
                update = (v - (state * kh[:, None, :]).sum(dim=-1)) * b.sigmoid()[:, None]
                state = state + update[:, :, None] * kh[:, None, :]
                core[row] = (state * qh[:, None, :]).sum(dim=-1).to(torch.bfloat16).float()
                if wp + step < ring_len:
                    p = (base + wp + step) % ring_len
                    d_hi[ridx, :, p], d_lo[ridx, :, p] = _split(update, ring_d.dtype)
                    k_hi[ridx, :, p], k_lo[ridx, :, p] = _split(k, ring_k.dtype)
                    g_out[ridx, :, p] = g
                    written[ridx, p] = True
        gate = (
            projected_qkvz[:, channels : channels + heads * value_dim].reshape(rows, heads, value_dim).float()
        )
        normalized = core * torch.rsqrt(core.square().mean(-1, keepdim=True) + eps)
        normalized = (normalized * norm_weight.float() * gate.sigmoid()).to(torch.bfloat16)
        values, scales = _fp8_rows(normalized, 1)
        return {
            "values": values,
            "scales": scales,
            "conv_state": conv_result,
            "inter_conv": window_result,
            "ring_d": d_hi,
            "ring_d_lo": d_lo,
            "ring_k": k_hi,
            "ring_k_lo": k_lo,
            "ring_g": g_out,
            # for check: the (ring row, position) pairs this call writes
            "ring_written": written,
        }


def _rounded(x, dtype):
    """``x`` rounded to ``dtype``, kept in its own float dtype."""
    return x.to(dtype).to(x.dtype)


def _mrope_axes(device):
    """Which of positions' rows each rotary frequency reads: interleaved mRoPE gives
    frequency f the height row when f % 3 == 1 and f < 3 * sections[1], the width row
    when f % 3 == 2 and f < 3 * sections[2], else the temporal row."""
    _, height, width = MROPE_SECTION
    axes = [
        1 if f % 3 == 1 and f < 3 * height else 2 if f % 3 == 2 and f < 3 * width else 0
        for f in range(ROTARY_DIM // 2)
    ]
    return torch.tensor(axes, device=device)


def _gemma_norm_rope(x, weight, eps, cos, sin):
    """Per-head RMSNorm with weight 1 + weight, rounded to BF16, then NeoX RoPE on the
    first ROTARY_DIM channels, rounded to BF16; ``x`` (rows, heads, head_dim), ``cos`` and
    ``sin`` (rows, ROTARY_DIM // 2)."""
    normalized = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * (1 + weight)
    normalized = _rounded(normalized, torch.bfloat16)
    half = ROTARY_DIM // 2
    first, second = normalized[..., :half], normalized[..., half:ROTARY_DIM]
    cos, sin = cos[:, None, :], sin[:, None, :]
    rotated = torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)
    return torch.cat((_rounded(rotated, torch.bfloat16), normalized[..., ROTARY_DIM:]), dim=-1)


# prefill query rows a reference step attends at once: bounds its FP32 score block
_QUERY_BLOCK = 256


def _gated_attention(
    *,
    projected_qkv,
    q_norm_weight,
    k_norm_weight,
    positions,
    cos_sin_cache,
    cache_locations,
    key_cache,
    value_cache,
    eps,
    scale,
    kv_indptr=None,
    kv_indices=None,
    cu_seqlens=None,
    padding_slot=None,
    **_,
):
    """The gated attention (decode, or prefill without kv_indptr) in float32: each query
    head's attention output rounded to BF16 times sigmoid of its gate, before that product's
    own rounding, as (rows, heads, head_dim); then both pools as the call leaves them.

    Rounding points: the normalized and the rotated Q and K to BF16 (the tensors sglang
    keeps between its kernels), the keys and values to the pools' dtype (E4M3FN; a BF16 pool
    holds them as they are), and the attention output to BF16. Rows write their slots before
    any row attends; a row at ``padding_slot`` writes nothing and attends as any row.
    """
    qkv_dim, (kv_heads, head_dim) = projected_qkv.shape[1], key_cache.shape[1:]
    kv_width = kv_heads * head_dim
    heads = (qkv_dim - 2 * kv_width) // (2 * head_dim)
    width = heads * head_dim
    qkv = projected_qkv.float()
    rows, device = qkv.shape[0], qkv.device
    query_gate = qkv[:, : 2 * width].reshape(rows, heads, 2, head_dim)
    keys = qkv[:, 2 * width : 2 * width + kv_width].reshape(rows, kv_heads, head_dim)
    values = qkv[:, 2 * width + kv_width :].reshape(rows, kv_heads, head_dim)

    table = cos_sin_cache.float()
    frequencies = torch.arange(ROTARY_DIM // 2, device=device)
    rotary_positions = positions.index_select(0, _mrope_axes(device)).T
    cos = table[rotary_positions, frequencies]
    sin = table[rotary_positions, frequencies + ROTARY_DIM // 2]
    query = _gemma_norm_rope(query_gate[:, :, 0], q_norm_weight.float(), eps, cos, sin)
    keys = _gemma_norm_rope(keys, k_norm_weight.float(), eps, cos, sin)

    # .float() may return its input itself: the pools are written in copies
    pool_dtype = key_cache.dtype
    key_cache = key_cache.float().clone()
    value_cache = value_cache.float().clone()
    writes = slice(None) if padding_slot is None else cache_locations != padding_slot
    key_cache[cache_locations[writes]] = _rounded(keys, pool_dtype)[writes]
    value_cache[cache_locations[writes]] = _rounded(values, pool_dtype)[writes]

    group = heads // kv_heads
    attention = torch.empty((rows, kv_heads, group, head_dim), dtype=qkv.dtype, device=device)
    if kv_indptr is not None:
        starts, indices = kv_indptr.tolist(), kv_indices
        for row in range(rows):
            read = indices[starts[row] : starts[row + 1]]
            q = query[row].reshape(kv_heads, group, head_dim)
            scores = torch.einsum("kgd,tkd->kgt", q, key_cache[read]) * scale
            attention[row] = torch.einsum("kgt,tkd->kgd", scores.softmax(-1), value_cache[read])
    else:
        # prefill: each row reads its sequence's slots up to its own, in blocks of query rows
        starts = cu_seqlens.tolist()
        for begin, end in itertools.pairwise(starts):
            read = cache_locations[begin:end]
            keys, values = key_cache[read], value_cache[read]
            for first in range(begin, end, _QUERY_BLOCK):
                last = min(first + _QUERY_BLOCK, end)
                q = query[first:last].reshape(-1, kv_heads, group, head_dim)
                scores = torch.einsum("rkgd,tkd->rkgt", q, keys[: last - begin]) * scale
                causal = torch.arange(first - begin, last - begin, device=device)[:, None] >= torch.arange(
                    last - begin, device=device
                )
                scores = scores.masked_fill(~causal[:, None, None, :], float("-inf"))
                attention[first:last] = torch.einsum(
                    "rkgt,tkd->rkgd", scores.softmax(-1), values[: last - begin]
                )
    attention = _rounded(attention.reshape(rows, heads, head_dim), torch.bfloat16)
    return (
        attention * torch.sigmoid(query_gate[:, :, 1]),
        key_cache.to(pool_dtype),
        value_cache.to(pool_dtype),
    )


class GatedAttentionGroupFp8QuantReference(OpReference):
    def reference(self, **call):
        """The gated attention (_gated_attention), decode or prefill, in float32; the grouped FP8
        values and scales, then both pools as the call leaves them.

        Rounding points: the normalized and the rotated Q and K to BF16 (the tensors sglang
        keeps between its kernels), the keys and values to E4M3FN in the pools, the attention
        output and the gated output to BF16, the values to E4M3FN. Rows write their slots before
        any row attends.
        """
        product, key_cache, value_cache = _gated_attention(**call)
        gated = _rounded(product, torch.bfloat16)
        rows = gated.shape[0]
        groups = gated.reshape(rows, -1, 128)
        scales = groups.abs().amax(-1).clamp_min(1e-10) / 448.0
        quantized = (groups / scales[..., None]).clamp(-448.0, 448.0).reshape(gated.shape)
        return {
            "values": quantized.to(torch.float8_e4m3fn),
            "scales": scales,
            "key_cache": key_cache,
            "value_cache": value_cache,
        }


class GatedAttentionReference(OpReference):
    # the pools' slot whose rows write nothing; None: every row writes its slot
    padding_slot = None

    def reference(self, **call):
        """The gated attention (_gated_attention), decode or prefill, in float32; the gated output,
        each row's heads side by side, then both pools as the call leaves them.

        Rounding points: the normalized and the rotated Q and K to BF16 (the tensors sglang
        keeps between its kernels), the keys and values to the pools' dtype (E4M3FN or BF16), the
        attention output and the gated output to BF16. Rows write their slots before any row
        attends.
        """
        product, key_cache, value_cache = _gated_attention(**call, padding_slot=self.padding_slot)
        return {
            "gated": product.reshape(product.shape[0], -1).to(torch.bfloat16),
            "key_cache": key_cache,
            "value_cache": value_cache,
        }


class GatedAttentionBf16CacheReference(GatedAttentionReference):
    """The gated decode on BF16 pools, whose slot 0 is sglang's padding slot: a row there (a CUDA
    graph's padding row) writes nothing, as sglang's store on these pools skips it, and both pools
    keep that slot. Such a row attends the slots kv_indices lists for it as any row does."""

    padding_slot = 0
