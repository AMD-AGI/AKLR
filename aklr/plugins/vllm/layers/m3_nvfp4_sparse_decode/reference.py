# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""m3_nvfp4_sparse_decode from its arithmetic.

A page of `kv_cache` (`[pages, 2 Hkv, 128, 72]` bytes, read flat) holds 128 tokens of each KV head's K, then their
V: each side its heads' E2M1 codes (8 KiB a head) and then their E4M3 scales, one a 16 dims (1 KiB a head). K's codes
are token-major (64 bytes a token, the lower nibble the even dim) and its scales swizzled for the kernel's lanes
(`_k_scale_offsets`); V's codes are octets of 8 tokens, a dword a dim and a token a nibble, and its scales are
group-major (`[8 groups, 128 tokens]`). A dim's value is `e4m3_rn_satfinite(e2m1 * scale)` times the side's global
scale (`k_scale`, `v_scale`). Row `i` of the call is query row `i % L` of request `i // L` (L = 8 verify rows a
request); it sits at position `seq_lens[r] - L + i % L` and attends to the tokens of its `topk_idx` blocks (logical
blocks of 128 tokens, -1 none) up to that position, the logical block found through `block_table`; KV head `h`
serves query heads `h * G .. h * G + G - 1`. The output is the softmax-weighted V, as MXFP8: E4M3 values with one
E8M0 scale a 32 dims, of the bf16-rounded rows.
"""

from aklr.core.contract.reference import OpReference

__all__ = ["M3Nvfp4SparseDecodeReference"]

# each MX output pair: its values, its scales, the values a scale
_MX = (("out_q", "out_scale", 32),)

_BLOCK = 128  # tokens a page and a logical block
_DIMS = 128
_DATA = _BLOCK * _DIMS // 2  # E2M1 bytes a head a side
_SCALES = _BLOCK * _DIMS // 16  # E4M3 scale bytes a head a side
_ROWS = 8  # verify rows a request
_SM_SCALE = 0.08838834764831845  # 1 / sqrt(128): every served call's
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _k_scale_offsets(device):
    """[128 tokens, 8 groups]: the byte of each K scale in a head's K scale region."""
    import torch

    tok = torch.arange(_BLOCK, device=device)[:, None]
    grp = torch.arange(_DIMS // 16, device=device)[None, :]
    r = tok % 32
    n = (r // 8) * 4 + r % 4
    return ((((tok // 32) * 4 + grp // 2) * 16 + n) * 2 + (r % 8) // 4) * 2 + grp % 2


def _e2m1(codes):
    import torch

    table = torch.tensor(_E2M1, device=codes.device)
    return table[codes & 7] * torch.where(codes >= 8, -1.0, 1.0)


def _dequant(page, side, head, num_kv_heads, scale):
    """One page's `side` (0 K, 1 V) of KV head `head` -> [128 tokens, 128 dims] float32."""
    import torch

    flat = page.reshape(-1)
    base = side * num_kv_heads * (_DATA + _SCALES)
    data = flat[base + head * _DATA : base + (head + 1) * _DATA].long()
    scales = flat[base + num_kv_heads * _DATA + head * _SCALES :][:_SCALES]
    if side == 0:  # token-major codes, swizzled scales
        codes = torch.stack((data & 15, data >> 4), dim=-1).view(_BLOCK, _DIMS)
        block = scales[_k_scale_offsets(page.device)]
    else:  # an octet of 8 tokens a dword a dim, token p at nibble p; scales [group, token]
        octets = data.view(_BLOCK // 8, _DIMS, 4)
        nibbles = torch.stack((octets & 15, octets >> 4), dim=-1).view(_BLOCK // 8, _DIMS, 8)
        codes = nibbles.permute(0, 2, 1).reshape(_BLOCK, _DIMS)
        block = scales.view(_DIMS // 16, _BLOCK).T
    values = _e2m1(codes) * block.contiguous().view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=1)
    values = values.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return values * scale.float()


def _mx_scales(rows, group):
    """E8M0 exponents of each `group` of `rows`' values: the largest's power of two less E4M3's largest (8)."""
    import torch

    amax = rows.unflatten(-1, (-1, group)).abs().amax(-1)
    exponent = torch.floor(torch.log2(amax.clamp_min(torch.finfo(torch.float32).tiny))) - 8
    return (exponent + 127).clamp(0, 254).where(amax > 0, torch.zeros_like(amax)).to(torch.uint8)


class M3Nvfp4SparseDecodeReference(OpReference):
    def reference(self, *, q, kv_cache, topk_idx, block_table, seq_lens, k_scale, v_scale, **_):
        """The right answer, from the math: float32 throughout, rounding only where every correct kernel rounds,
        independent of any kernel and of the baseline; never writes the call's tensors. For each MX output pair it
        returns the unquantized float32 rows under "<values>_rows" and its own scales of them, which check reads."""
        import torch

        rows, num_heads, head_dim = q.shape
        num_kv_heads = kv_cache.shape[1] // 2
        group = num_heads // num_kv_heads
        out = torch.zeros(rows, num_heads, head_dim, dtype=torch.float32, device=q.device)
        for i in range(rows):
            r, j = divmod(i, _ROWS)
            position = int(seq_lens[r]) - _ROWS + j
            for h in range(num_kv_heads):
                blocks = [int(b) for b in topk_idx[h, i] if int(b) >= 0 and int(b) * _BLOCK <= position]
                if not blocks:
                    continue
                pages = block_table[r, blocks].long()
                tokens = torch.cat(
                    [torch.arange(b * _BLOCK, (b + 1) * _BLOCK, device=q.device) for b in blocks]
                )
                keys = torch.cat([_dequant(kv_cache[p], 0, h, num_kv_heads, k_scale) for p in pages])
                values = torch.cat([_dequant(kv_cache[p], 1, h, num_kv_heads, v_scale) for p in pages])
                heads = q[i, h * group : (h + 1) * group].float()
                scores = heads @ keys.T * _SM_SCALE
                scores = scores.masked_fill(tokens > position, float("-inf"))
                out[i, h * group : (h + 1) * group] = torch.softmax(scores, dim=-1) @ values
        flat = out.reshape(rows, num_heads * head_dim).to(torch.bfloat16).float()
        return {"out_q_rows": flat, "out_scale": _mx_scales(flat, 32)}

    def check(self, outputs, expected, schema):
        """Each MX pair decoded together, its values times two to its scale less 127, a scale a group, against the
        reference's unquantized rows under the values' bound: a store rounds every value, and may move a scale a
        step where a group's largest value sits at a power of two, so neither is compared alone. The scales under
        their own bound, every other tensor as OpReference compares it."""
        from aklr.core.contract.semantics import to_float32

        bounds = {n: s.error_bounds[0][1] for n, s in schema.tensors().items() if s.error_bounds}
        failures = {}
        for values, scales, group in _MX:
            decoded = outputs[values].float()
            exponents = to_float32(outputs[scales].contiguous(), "float8_e8m0")
            decoded = (decoded.unflatten(-1, (-1, group)) * exponents.unsqueeze(-1)).flatten(-2)
            is_passed, why = bounds[values].compare(decoded, expected[f"{values}_rows"])
            if not is_passed:
                failures[values] = f"decoded with its scales: {why}"
            is_passed, why = bounds[scales].compare(outputs[scales].int(), expected[scales].int())
            if not is_passed:
                failures[scales] = why
        paired = {n for values, scales, _ in _MX for n in (values, scales)}
        for name, bound in bounds.items():
            if name not in paired:
                is_passed, why = bound.compare(outputs[name], expected[name])
                if not is_passed:
                    failures[name] = why
        return failures
