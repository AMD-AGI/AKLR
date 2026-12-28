# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""m3_nvfp4_index_topk_decode_cp from its arithmetic.

A page of `index_cache` (`[pages, 128, 72]` bytes, read flat) holds its 128 tokens' E2M1 codes, 64 bytes a token
(the lower nibble the even dim), and then their E4M3 scales, 8 a token (one a 16 dims). A key's dim is
`e4m3_rn_satfinite(e2m1 * scale)`. Row `i` of the call is query row `j = i % 8` of request `r = i // 8`; it sees the
request's first `seq_lens[r] - 8 + j + 1` tokens, which fill its first `nb` logical blocks of 128 (`block_table`
gives each one's page). Block `b < nb` scores the max over its visible tokens of the row's query (E4M3, rank r's
index head on rank r) dotted with their keys, in float32; AITER's sentinels then replace the score of the last
`local_blocks` of the `nb` (1e29) and, where a block is not one of those, of the first `init_blocks` (1e30). The row
keeps its 16 highest (score, block) pairs, a score ordered by its float32 bits as AITER orders them (a NaN below
-inf) and a tie by the larger block, highest first, and -1 past its `nb` blocks.

Which rank scores which block is the kernel's: the answer is the arithmetic on the rank's own head alone.
"""

from aklr.core.contract.reference import DistOpReference

__all__ = ["M3Nvfp4IndexTopkDecodeCpReference"]

_BLOCK = 128  # tokens a page and a logical block
_DIMS = 128
_CODES = _BLOCK * _DIMS // 2  # E2M1 bytes a page
_ROWS = 8  # verify rows a request
_TOPK = 16
_SENTINEL_INIT = 1e30
_SENTINEL_LOCAL = 1e29
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# a swap of two blocks is right where their scores tie within this share of the row's largest finite score: two
# right kernels sum a dot product's 128 products in different orders and precisions. An FP8 MFMA's accumulation
# (vLLM's own kernels') lands up to 2**-14 of a row's largest off the float64 dots, past a float32 sum's bound; a tie
# is four times that
_TIE = 2.0**-12


def _keys(page):
    """One page -> [128 tokens, 128 dims] float32 keys."""
    import torch

    flat = page.reshape(-1).long()
    data = flat[:_CODES].view(_BLOCK, _DIMS // 2)
    codes = torch.stack((data & 15, data >> 4), dim=-1).view(_BLOCK, _DIMS)
    table = torch.tensor(_E2M1, device=page.device)
    values = table[codes & 7] * torch.where(codes >= 8, -1.0, 1.0)
    scales = (
        flat[_CODES : _CODES + _BLOCK * 8].to(torch.uint8).view(torch.float8_e4m3fn).float().view(_BLOCK, 8)
    )
    values = values * scales.repeat_interleave(16, dim=1)
    return values.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()


def _order_key(scores):
    """int64 keys whose order is AITER's on float32 scores: by the score's bits, a NaN below -inf."""
    import torch

    bits = scores.contiguous().view(torch.int32).long()
    key = bits ^ ((bits >> 31) & 0x7FFFFFFF)
    neg_inf = (0xFF800000 ^ 0x7FFFFFFF) - (1 << 32)
    return torch.where(torch.isnan(scores), torch.full_like(key, neg_inf), key)


def _row_scores(q, index_cache, block_table, seq_lens, init_blocks, local_blocks):
    """[1, rows, width] float32 scores of every row's visible blocks (-inf past them), and [rows] blocks a row
    sees."""
    import torch

    rows = q.shape[0]
    width = block_table.shape[1]
    out = torch.full((1, rows, width), float("-inf"), dtype=torch.float32, device=q.device)
    seen = torch.zeros(rows, dtype=torch.long, device=q.device)
    for r in range(rows // _ROWS):
        seq = int(seq_lens[r])
        nblk = min((seq + _BLOCK - 1) // _BLOCK, width)
        # a request of no length (a graph's padding) has no blocks
        keys = torch.cat(
            [_keys(index_cache[int(p)]) for p in block_table[r, :nblk]] or [q.new_empty(0, _DIMS)]
        ).double()
        for j in range(_ROWS):
            i = r * _ROWS + j
            visible = max(seq - _ROWS + j + 1, 0)
            nb = min((visible + _BLOCK - 1) // _BLOCK, width)
            seen[i] = nb
            if nb == 0:
                continue
            dots = (q[i].double() @ keys[:visible].T).float()  # [visible tokens]
            dots = torch.nn.functional.pad(dots, (0, nb * _BLOCK - visible), value=float("-inf"))
            block_max = dots.view(nb, _BLOCK).amax(-1)
            b = torch.arange(nb, device=q.device)
            block_max[b < init_blocks] = _SENTINEL_INIT
            block_max[b >= nb - local_blocks] = _SENTINEL_LOCAL
            out[0, i, :nb] = block_max
    return out, seen


class M3Nvfp4IndexTopkDecodeCpReference(DistOpReference):
    def reference(self, calls, rank):
        """Rank ``rank``'s right answer, from the math on its own call: each dot product in float64 and then
        float32, rounding only where every correct kernel rounds, independent of any kernel, of the other ranks'
        heads and of the baseline; never writes the call's tensors. Returns the blocks, and under
        "topk_idx_scores" the scores check compares a selection's by."""
        import torch

        call = calls[rank]
        q = call["q"].float()
        scores, seen = _row_scores(
            q,
            call["index_cache"],
            call["block_table"],
            call["seq_lens"],
            call.get("init_blocks", 0),
            call.get("local_blocks", 1),
        )
        _, rows, width = scores.shape
        cols = torch.arange(width, device=q.device)
        # (key, block) as one int64 whose order is AITER's: a tie goes to the larger block
        packed = (_order_key(scores) << 32) | cols
        packed = torch.where(cols[None, None, :] < seen[None, :, None], packed, torch.iinfo(torch.int64).min)
        top = packed.topk(min(_TOPK, width), dim=-1).values
        blocks = (top & 0xFFFFFFFF).int()
        live = torch.arange(top.shape[-1], device=q.device)[None, None, :] < seen[None, :, None]
        blocks = torch.where(live, blocks, torch.full_like(blocks, -1))
        if blocks.shape[-1] < _TOPK:
            blocks = torch.nn.functional.pad(blocks, (0, _TOPK - blocks.shape[-1]), value=-1)
        return {"topk_idx": blocks, "topk_idx_scores": scores}

    def check(self, outputs, expected, schema):
        """Each row's selection against the reference's, read through the reference's scores: the same blocks a
        rank, or blocks whose scores tie with them within `_TIE` of the row's largest finite score, and -1 exactly
        where the reference has it. A block a row does not see, or one selected twice, is wrong."""
        import torch

        got, want, scores = (
            outputs["topk_idx"].long(),
            expected["topk_idx"].long(),
            expected["topk_idx_scores"],
        )
        if got.shape != want.shape:
            return {"topk_idx": f"shape {tuple(got.shape)}, expected {tuple(want.shape)}"}
        if not torch.equal(got < 0, want < 0):
            return {"topk_idx": "-1 where the reference selects a block, or a block where it has -1"}
        width = scores.shape[-1]
        if bool(((got >= width) | (got < -1)).any()):
            return {"topk_idx": "a block outside the row's table"}
        sel = got.clamp_min(0)
        live = got >= 0
        got_s = scores.gather(-1, sel).masked_fill(~live, 0.0)
        want_s = scores.gather(-1, want.clamp_min(0)).masked_fill(~live, 0.0)
        if bool((live & torch.isinf(got_s) & (got_s < 0)).any()):
            return {"topk_idx": "a block the row does not see"}
        ordered = got.sort(-1).values  # -1 first: only selected blocks meet their neighbours
        doubled = (ordered.diff(dim=-1) == 0) & (ordered[..., 1:] >= 0)
        if bool(doubled.any()):
            return {"topk_idx": "a block selected twice"}
        finite = scores.masked_fill(~torch.isfinite(scores) | (scores.abs() >= 1e29), 0.0)
        tie = finite.abs().amax(-1, keepdim=True) * _TIE
        off = ((got_s - want_s).abs() > tie) & live
        if bool(off.any()):
            n = int(off.sum())
            return {
                "topk_idx": f"{n} selections off the reference's by more than a tie ({_TIE:g} of a row's largest)"
            }
        return {}
