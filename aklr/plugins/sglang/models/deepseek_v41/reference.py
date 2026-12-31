# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.contract.reference import DistOpReference, OpReference

__all__ = [
    "DRAFT_HIDDEN",
    "DRAFT_KV",
    "DRAFT_STAGES",
    "RECORD",
    "DraftBlockMetadataReference",
    "DraftCommitReference",
    "DraftHeadReference",
    "DraftInjectReference",
    "HcBoundaryReference",
    "HcSinkhornReference",
    "VerifyMetadataReference",
    "WoAMxfp8Reference",
]


class HcBoundaryReference(OpReference):
    def reference(self, *, residual, pre_prev, hc_fn, part_mix, x=None, post=None, comb=None, **_):
        """The post's multiplies and adds are float32 in the stated order (separate torch ops round each); the
        collapse sums in copy order in float32; the partials are exact per slice, rounded once to float32."""
        out = {}
        copies = residual.float()
        if x is not None:
            xf = x.float()
            rows = []
            for k in range(copies.shape[1]):
                v = xf * post[:, k : k + 1]
                for j in range(copies.shape[1]):
                    v = v + copies[:, j] * comb[:, j, k : k + 1]
                rows.append(v.to(torch.bfloat16))
            out["residual_out"] = torch.stack(rows, 1)
            copies = out["residual_out"].float()
        y = torch.zeros_like(copies[:, 0])
        for k in range(copies.shape[1]):
            y = y + pre_prev[:, k : k + 1].float() * copies[:, k]
        out["y"] = y.to(torch.bfloat16)
        n_tokens, hc, hidden = copies.shape
        slices = part_mix.shape[0]
        width = hidden // slices
        c = copies.double().reshape(n_tokens, hc, slices, width)
        w = hc_fn.double().reshape(hc_fn.shape[0], hc, slices, width)
        out["part_mix"] = torch.einsum("mksw,nksw->smn", c, w).float()
        out["part_sq"] = c.square().sum((1, 3)).T.contiguous().float()
        return out


class HcSinkhornReference(OpReference):
    def reference(
        self, *, part_mix, part_sq, hc_scale, hc_base, rms_eps=1e-6, hc_eps=1e-6, k, sinkhorn_iters=20, **_
    ):
        """float64 throughout, rounded once to float32."""
        hc = 4
        mix = part_mix.double().sum(0)
        r = torch.rsqrt(part_sq.double().sum(0) / k + rms_eps)[:, None]
        scale, base = hc_scale.double(), hc_base.double()
        pre = torch.sigmoid(mix[:, :hc] * r * scale[0] + base[:hc]) + hc_eps
        post = 2 * torch.sigmoid(mix[:, hc : 2 * hc] * r * scale[1] + base[hc : 2 * hc])
        comb = (mix[:, 2 * hc :] * r * scale[2] + base[2 * hc :]).unflatten(-1, (hc, hc))
        comb = torch.softmax(comb, -1) + hc_eps
        comb = comb / (comb.sum(-2, keepdim=True) + hc_eps)
        for _ in range(sinkhorn_iters - 1):
            comb = comb / (comb.sum(-1, keepdim=True) + hc_eps)
            comb = comb / (comb.sum(-2, keepdim=True) + hc_eps)
        return {"pre": pre.float(), "post": post.float(), "comb": comb.float()}


class WoAMxfp8Reference(OpReference):
    def reference(self, *, o, wo_a, **_):
        """The grouped product in float32, rounded to bf16 as wo_a's output is; then the per-32 fp8
        e4m3 quantization wo_b's operand takes: the scale multiply rounds to float32, its exponent
        rounds upward and is clamped to [1, 254], the codes are the values over that power of two,
        clamped to +-448 and rounded to e4m3."""
        y = torch.einsum("tgd,grd->tgr", o.float(), wo_a.float()).to(torch.bfloat16).float()
        rows = y.shape[0]
        grouped = y.reshape(rows, -1, 32)
        maximum = grouped.abs().amax(-1).clamp_min(1e-10)
        raw = (maximum * (1.0 / 448.0)).contiguous().view(torch.int32)
        exponent = ((raw >> 23) & 0xFF) + ((raw & 0x7FFFFF) != 0).to(torch.int32)
        exponent = exponent.clamp(1, 254)
        scale = (exponent << 23).contiguous().view(torch.float32)
        values = (grouped / scale.unsqueeze(-1)).clamp(-448.0, 448.0)
        quantized = values.to(torch.float8_e4m3fn).reshape(rows, -1)
        return {"quantized": quantized, "scales": exponent.to(torch.uint8)}


# --- DSpark step metadata -------------------------------------------------------------------------------------

PAGE = 256  # a full pool page's positions
SWA_WINDOW = 128


def _step_rows(seq_lens, req_pool_indices, rows_per_request):
    """Each row's casual length (its request's committed tokens and its own place in the block, + 1) and request
    slot."""
    rows = torch.arange(seq_lens.shape[0] * rows_per_request, device=seq_lens.device)
    request = rows // rows_per_request
    casual = seq_lens.long()[request] + rows % rows_per_request + 1
    return casual, req_pool_indices.long()[request]


def _page_table(req_to_token, req):
    """Each row's request slot at every 256th position, floor-divided (a slot is never negative)."""
    return torch.div(req_to_token[req][:, ::PAGE].long(), PAGE, rounding_mode="floor").int()


class VerifyMetadataReference(OpReference):
    def reference(
        self, *, seq_lens, req_pool_indices, out_cache_loc, req_to_token, full_to_swa, sparse_indices,
        rows_per_request=6, **_,
    ):  # fmt: skip
        """The description's tensors in int64, cast to each output's dtype."""
        casual, req = _step_rows(seq_lens, req_pool_indices, rows_per_request)
        topk, loc = sparse_indices.shape[-1], out_cache_loc.long()
        c4, c128, c2 = casual // 4, casual // 128, casual // 2
        values = (
            casual, casual - 1, casual.clamp(max=SWA_WINDOW), c4, c4.clamp(min=1), c128, c128.clamp(min=1),
            casual.clamp(min=1), c2.clamp(min=1), c4.clamp(min=1).clamp(max=topk), c4.clamp(max=topk),
            casual.clamp(min=1).clamp(max=topk), c2.clamp(min=1).clamp(max=topk), full_to_swa[loc],
        )  # fmt: skip
        slots = (
            torch.where(casual % 4 == 0, loc // 4, 0),
            torch.where(casual % 128 == 0, loc // 128, 0),
            loc,
            torch.where(casual % 2 == 0, loc >> 1, -1),
            req,
        )
        # get_swa_page_indices: a position before the request reads -1, which indexes the mapping's last entry
        offsets = casual[:, None] - 1 - torch.arange(SWA_WINDOW, device=casual.device)
        raw = torch.where(offsets < 0, -1, req_to_token[req[:, None], offsets.clamp(min=0)].long())
        page_table = _page_table(req_to_token, req)
        pages, rows = page_table.shape[1], casual.shape[0]
        cols = torch.arange(-(-2 * pages // 64) * 64, device=casual.device)
        c128_pages = page_table.long()[:, (cols // 2).clamp(max=pages - 1)] * 2 + cols % 2
        return {
            "row_values": torch.stack(values).int(),
            "row_slots": torch.stack(slots),
            "sparse_indices": torch.full((5, rows, topk), -1, dtype=torch.int32, device=casual.device),
            "swa_page_indices": full_to_swa[raw].int(),
            "page_table": page_table,
            "page_table_c1": (page_table[:, :, None] * 4 + torch.arange(4, device=casual.device)).int(),
            "page_table_c2": (page_table[:, :, None] * 2 + torch.arange(2, device=casual.device)).int(),
            "c128_page_indices": torch.where(cols < c128[:, None], c128_pages, -1).int(),
        }


class DraftBlockMetadataReference(OpReference):
    def reference(
        self, *, seq_lens, req_pool_indices, out_cache_loc, req_to_token, full_to_swa, rows_per_request=5, **_
    ):
        """The description's tensors in int64, cast to each output's dtype."""
        casual, req = _step_rows(seq_lens, req_pool_indices, rows_per_request)
        rows = torch.arange(casual.shape[0], device=casual.device)
        prefix = casual - 1 - rows % rows_per_request
        window = prefix.clamp(max=SWA_WINDOW)[:, None]
        k = torch.arange(-(-(SWA_WINDOW + rows_per_request) // 64) * 64, device=casual.device)[None, :]
        in_window, in_block = k < window, (k >= window) & (k < window + rows_per_request)
        full = req_to_token[req[:, None], torch.where(in_window, prefix[:, None] - window + k, 0)].long()
        first = rows - rows % rows_per_request
        block = out_cache_loc.long()[(first[:, None] + k - window).clamp(0, casual.shape[0] - 1)]
        swa = torch.where(in_window, full_to_swa[full], torch.where(in_block, full_to_swa[block], -1))
        values = (casual, casual - 1, window[:, 0] + rows_per_request, full_to_swa[out_cache_loc.long()])
        return {
            "row_values": torch.stack(values).int(),
            "swa_page_indices": swa.int(),
            "page_table": _page_table(req_to_token, req),
        }


class DraftHeadReference(OpReference):
    def reference(
        self,
        *,
        seq_lens,
        req_pool_indices,
        out_cache_loc,
        req_to_token,
        full_to_swa,
        input_ids,
        embedding,
        rows_per_request=5,
        **_,
    ):
        """DraftBlockMetadataReference with row_values zero-padded to a 16-byte row stride, and each token's
        embedding row repeated across the four mHC residual streams."""
        meta = DraftBlockMetadataReference().reference(
            seq_lens=seq_lens,
            req_pool_indices=req_pool_indices,
            out_cache_loc=out_cache_loc,
            req_to_token=req_to_token,
            full_to_swa=full_to_swa,
            rows_per_request=rows_per_request,
        )
        pad_cols = (-meta["row_values"].shape[1]) % 4
        row_values = torch.nn.functional.pad(meta["row_values"], (0, pad_cols), value=0)
        streams = (
            torch.nn.functional.embedding(input_ids.long(), embedding)
            .unsqueeze(1)
            .expand(-1, 4, -1)
            .contiguous()
        )
        return {
            "row_values": row_values,
            "swa_page_indices": meta["swa_page_indices"],
            "page_table": meta["page_table"],
            "streams": streams,
        }


# --- DSpark commit KV inject ----------------------------------------------------------------------------------

RECORD = 584  # a V4 record's bytes: 576 of data, then 8 of scales
DRAFT_STAGES = 3  # DeepSeek-V4.1-Flash's DSpark draft's (dspark_target_layer_ids)
DATA = RECORD - 8  # a record's data: 448 E4M3 nope values, then 64 bf16 rope values
NOPE = 448  # a record's dims RoPE leaves
DRAFT_HIDDEN = 5120  # DeepSeek-V4.1-Flash's hidden size
DRAFT_KV = 512  # a stage's wkv output


def _ceil_exp(x):
    """The biased exponent of the least power of two >= x (float32, >= 0), as the kernels take an
    E8M0 code; a subnormal's is 1."""
    bits = x.contiguous().view(torch.int32)
    return ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).int()


def _pow2(code):
    """2^(code - 127): an E8M0 code's scale."""
    return torch.exp2(code.float() - 127)


def _rms_norm(x, weight, eps):
    return x * (x.square().mean(-1, keepdim=True) + eps).rsqrt() * weight.float()


def _rope(x, cos, sin):
    """GPT-J style: each pair 2i, 2i + 1 turned by cos[i], sin[i]."""
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


def _record_values(cache, slots):
    """[len(slots), 512] float32: the V4 records at slots (each >= 0) decoded, E4M3 times its
    64-block's E8M0 scale, then the bf16 rope values. A page holds its records' data, then their
    scales."""
    pages, page = cache.shape[:2]
    flat = cache.reshape(pages, page * RECORD)
    slots = slots.long()
    at, off = (slots // page)[:, None], (slots % page)[:, None]
    data = flat[at, off * DATA + torch.arange(DATA, device=flat.device)]
    codes = flat[at, page * DATA + off * 8 + torch.arange(7, device=flat.device)]
    nope = data[:, :NOPE].view(torch.float8_e4m3fn).float() * _pow2(codes).repeat_interleave(64, -1)
    return torch.cat((nope, data[:, NOPE:].contiguous().view(torch.bfloat16).float()), dim=-1)


def _write_records(cache, slots, values):
    """Each row's V4 record of values [rows, 512] into cache at its slot (-1: none): the nope dims
    E4M3 at a 64-block's E8M0 scale ceil(log2(max(amax, 1e-4) / 448)), the rope dims bf16."""
    keep = slots >= 0
    slots, values = slots[keep].long(), values[keep]
    if not len(slots):
        return
    blocks = values[:, :NOPE].unflatten(-1, (NOPE // 64, 64))
    code = _ceil_exp(blocks.abs().amax(-1, keepdim=True).clamp(min=1e-4) / 448)
    nope = (blocks * _pow2(254 - code)).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
    rope = values[:, NOPE:].to(torch.bfloat16).view(torch.uint8)
    pages, page = cache.shape[:2]
    flat = cache.view(pages, page * RECORD)
    at, off = (slots // page)[:, None], (slots % page)[:, None]
    flat[at, off * DATA + torch.arange(DATA, device=flat.device)] = torch.cat((nope.flatten(1), rope), dim=-1)
    scales = torch.cat(
        (code.squeeze(-1).to(torch.uint8), code.new_zeros(len(slots), 1, dtype=torch.uint8)), -1
    )
    flat[at, page * DATA + off * 8 + torch.arange(8, device=flat.device)] = scales


def _pool_failure(actual, expected, slots):
    """Why actual, a V4 pool after the rows' writes, is not expected, or None: each record at slots
    (-1: none) decoded within an E4M3 step (its rope values a bf16 step) of the reference's, plus
    2^-6 of its block's largest: a bf16 step of the normed input moves every output by up to about
    that much. Every other byte exact."""
    pages, page = expected.shape[:2]
    slots = slots[slots >= 0].long()
    untouched = torch.ones(pages, page * RECORD, dtype=torch.bool, device=expected.device)
    at, off = (slots // page)[:, None], (slots % page)[:, None]
    untouched[at, off * DATA + torch.arange(DATA, device=slots.device)] = False
    untouched[at, page * DATA + off * 8 + torch.arange(8, device=slots.device)] = False
    if not actual.reshape(pages, -1)[untouched].equal(expected.reshape(pages, -1)[untouched]):
        return "a byte no row writes changed"
    if not len(slots):
        return None
    got, want = _record_values(actual, slots), _record_values(expected, slots)
    codes = expected.reshape(pages, -1)[at, page * DATA + off * 8 + torch.arange(7, device=slots.device)]
    error = (got - want).abs()
    block_top = want[:, :NOPE].unflatten(-1, (-1, 64)).abs().amax(-1).repeat_interleave(64, -1)
    nope_ok = error[:, :NOPE] <= 2.0**-3 * want[:, :NOPE].abs() + 2.0**-6 * block_top
    rope_top = want[:, NOPE:].abs().amax(-1, keepdim=True)
    rope_ok = error[:, NOPE:] <= 2.0**-7 * want[:, NOPE:].abs() + 2.0**-6 * rope_top
    ok = torch.cat((nope_ok, rope_ok), dim=-1)
    if ok.all():
        return None
    r, c = (~ok).nonzero()[0].tolist()
    got_codes = actual.reshape(pages, -1)[
        at[r], page * DATA + off[r] * 8 + torch.arange(7, device=slots.device)
    ]
    return (
        f"{int((~ok).sum())} record values past a step of the reference's; the first: slot {int(slots[r])} value "
        f"{c} {float(got[r, c])} for {float(want[r, c])}, codes {got_codes.tolist()} for {codes[r].tolist()}"
    )


class DraftInjectReference(OpReference):
    """Its check: each stage's pool by its decoded records (``_pool_failure``)."""

    def reference(self, **call):
        """Each stage's pool with its committed rows' records, and the slots they wrote (written_slots)."""
        pos, freqs, per = call["positions"].long(), call["freqs"].float(), call["rows_per_request"]
        rows = torch.arange(pos.shape[0], device=pos.device)
        live = (rows % per < call["commit_lens"].long()[rows // per]) & (pos >= 0) & (pos < freqs.shape[0])
        slots = torch.where(live, call["full_to_swa"][call["cache_loc"]], -1)
        pair = freqs[pos.clamp(0, freqs.shape[0] - 1)]
        out = {"written_slots": slots, "swa_slots": slots.int()}
        for s in range(DRAFT_STAGES):
            v = _rms_norm(call[f"kv_{s}"].float(), call[f"kv_norm_weight_{s}"], call["eps"])
            v = torch.cat((v[:, :NOPE], _rope(v[:, NOPE:], pair[:, 0::2], pair[:, 1::2])), dim=-1)
            cache = call[f"swa_cache_{s}"].clone()
            _write_records(cache, slots, v)
            out[f"swa_cache_{s}"] = cache
        return out

    def check(self, outputs, expected, schema):
        pools = [f"swa_cache_{s}" for s in range(DRAFT_STAGES)]
        failures = super().check({**outputs, **{k: expected[k] for k in pools}}, expected, schema)
        for name in pools:
            if why := _pool_failure(outputs[name], expected[name], expected["written_slots"]):
                failures[name] = why
        return failures


def _mxfp8(x):
    """x [..., K] through MXFP8, dequantized: a 32-group's scale 2^e the least power of two >= max(amax, 1e-30) / 448,
    e clamped to E8M0's normal range, its values E4M3 (to nearest even)."""
    groups = x.unflatten(-1, (-1, 32))
    code = _ceil_exp(groups.abs().amax(-1, keepdim=True).clamp(min=1e-30) / 448).clamp(1, 254)
    values = (groups * _pow2(254 - code)).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    return (values * _pow2(code)).flatten(-2)


def _mxfp8_linear(x, weight, codes):
    """x through MXFP8 times an MXFP8 weight, in f32, rounded once to bf16."""
    scale = _pow2(codes).repeat_interleave(32, 0).repeat_interleave(32, 1)
    return (_mxfp8(x.float()) @ (weight.float() * scale).T).to(torch.bfloat16)


def draft_kv(call):
    """deepseek_v41_draft_inject's kv_s: every draft stage's KV of the call's hidden."""
    x = _mxfp8_linear(call["hidden"], call["main_proj"], call["main_proj_scale"]).float()
    x = _rms_norm(x, call["main_norm_weight"], call["main_eps"]).to(torch.bfloat16)
    kv = _mxfp8_linear(x, call["wkv"], call["wkv_scale"])
    return {f"kv_{s}": v for s, v in enumerate(kv.split(DRAFT_KV, -1))}


class DraftCommitReference(DistOpReference):
    """deepseek_v41_draft_inject's reference on the KV this makes of the hidden, and its check."""

    def reference(self, calls, rank):
        call = calls[rank]
        return DraftInjectReference().reference(**{**call, **draft_kv(call)})

    def check(self, outputs, expected, schema):
        return DraftInjectReference().check(outputs, expected, schema)
