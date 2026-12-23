# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""m3_nvfp4_norm_rope_index_topk_decode from its arithmetic.

A row of `qkv` holds, 128 dims a head, the q heads, the k heads, the v heads, the index q heads and the one index k
head. Each q, k, index q and index k head is RMS-normed over its 128 dims (`x * rsqrt(mean(x**2) + eps) * (1 + w)`,
in float32) and its first `rotary_dim` dims rotated NeoX-style by its row's position (`cos_sin_cache[pos]` holds the
cos half and then the sin half), then rounded to bf16. q is that bf16; the index q is it clamped to +-448 and rounded to
E4M3. k and the index k are stored as NVFP4 from their bf16, v from `qkv` as it is: per 16 dims the largest magnitude
over 6, over the side's global scale (`k_scale`, `v_scale`; 1 for the index k), clamped to 448 and rounded to an E4M3
scale, each value divided by the scale times the global scale and rounded to E2M1 (RNE, +-6 at most). The pages
take them at the rows' slots (`page * 128 + offset`, -1 none) in their own layouts: the index page as its 128 tokens'
codes then their scales (as m3_nvfp4_index_topk_decode reads it), the KV page as m3_nvfp4_sparse_decode reads it. Then
m3_nvfp4_index_topk_decode's answer on the index q and the index pages so written.
"""

from aklr.core.contract.reference import OpReference
from aklr.plugins.vllm.layers.m3_nvfp4_index_topk_decode.reference import M3Nvfp4IndexTopkDecodeReference

__all__ = ["M3Nvfp4NormRopeIndexTopkDecodeReference"]

_D = 128
_BLOCK = 128
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _norm_rope(x, w, cos, sin, eps, rotary_dim):
    """[rows, 128] float32 -> normed, rotated, bf16-rounded float32."""
    import torch

    r = torch.rsqrt((x * x).mean(-1, keepdim=True) + eps)
    y = (x * r) * (1.0 + w)
    half = rotary_dim // 2
    a, b = y[:, :half], y[:, half:rotary_dim]
    rot = torch.cat((a * cos - b * sin, b * cos + a * sin, y[:, rotary_dim:]), dim=-1)
    return rot.to(torch.bfloat16).float()


def _nvfp4(x, gs):
    """[rows, 128] float32 -> (codes [rows, 128] int, scale bytes [rows, 8] uint8)."""
    import torch

    g = x.view(x.shape[0], 8, 16)
    sf = torch.clamp((g.abs().amax(-1) / 6.0) / gs, max=448.0)
    byte = sf.to(torch.float8_e4m3fn)
    sv = byte.float()
    quant = torch.where(sv != 0, 1.0 / (gs * sv), torch.zeros_like(sv))
    y = (g * quant[..., None]).clamp(-6.0, 6.0)
    grid = torch.tensor(_E2M1, device=x.device)
    lo = (torch.searchsorted(grid, y.abs().contiguous(), right=True) - 1).clamp(0, 6)
    below, above = y.abs() - grid[lo], grid[lo + 1] - y.abs()
    # nearest, a tie to the even code
    mag = torch.where((above < below) | ((above == below) & (lo % 2 == 1)), lo + 1, lo)
    codes = mag | torch.where(y < 0, 8, 0)
    return codes.view(x.shape[0], _D), byte.view(torch.uint8)


def _k_scale_off(tok, grp):
    """Byte of (token, group) in a head's K scale region of the KV page (its swizzle)."""
    r = tok % 32
    n = (r // 8) * 4 + r % 4
    return ((((tok // 32) * 4 + grp // 2) * 16 + n) * 2 + (r % 8) // 4) * 2 + grp % 2


def _put_kv(page_flat, nkv, h, offset, k, v):
    """The KV page's token `offset` of KV head h: K's codes token-major and its scales swizzled, then on the V side
    its codes 8 tokens a dword a dim and its scales group-major. k, v: (codes, scale bytes)."""
    (kc, ks), (vc, vs) = k, v
    base = h * _BLOCK * 64 + offset * 64
    page_flat[base : base + 64] = (kc[0::2] | (kc[1::2] << 4)).to(page_flat.dtype)
    for g in range(8):
        page_flat[nkv * _BLOCK * 64 + h * _BLOCK * 8 + _k_scale_off(offset, g)] = ks[g]
    side = nkv * _BLOCK * 72
    octet, p = offset // 8, offset % 8
    for d in range(_D):
        at = side + h * _BLOCK * 64 + octet * _D * 4 + d * 4 + p // 2
        shift = 4 * (p % 2)
        page_flat[at] = (page_flat[at] & (0xF0 >> shift)) | (int(vc[d]) << shift)
    for g in range(8):
        page_flat[side + nkv * _BLOCK * 64 + h * _BLOCK * 8 + g * _BLOCK + offset] = vs[g]


def _put_index(page_flat, offset, codes, scales):
    """The index page's token `offset`: its codes (token-major) and scales after the page's codes."""
    packed = (codes[0::2] | (codes[1::2] << 4)).to(page_flat.dtype)
    page_flat[offset * 64 : offset * 64 + 64] = packed
    page_flat[_BLOCK * 64 + offset * 8 : _BLOCK * 64 + offset * 8 + 8] = scales


# the most bytes of the pages a rounding boundary may move: a head's K or V group whose scale rounds to the next E4M3
# value requantizes its 16 codes
_MOVED_BYTES = 256


def _within_a_code(actual, expected):
    """(whether, why) the pages ``actual`` are ``expected``'s but for a few bytes at a rounding boundary of the kernel's
    v_rsq_f32 against torch's rsqrt. A byte that differs holds, by one reading, two E2M1 codes (sign and magnitude: each
    at most one code from the reference's, a negative zero the same as a zero) or, by the other, an E4M3 scale (one
    value from it). A byte past either, or more than ``_MOVED_BYTES`` of them, is wrong. A page byte nobody wrote is the
    input's, so equal."""
    import torch

    differ = actual != expected
    n = int(differ.sum())
    if n > _MOVED_BYTES:
        return False, f"{n} bytes differ (at most {_MOVED_BYTES} may)"
    a, e = actual[differ].int(), expected[differ].int()

    def order(nibble):  # an E2M1 code as an integer in the order of its value: -0 is 0
        return torch.where(nibble >= 8, 8 - nibble, nibble)

    codes = ((order(a & 15) - order(e & 15)).abs() <= 1) & ((order(a >> 4) - order(e >> 4)).abs() <= 1)
    scale = (a - e).abs() <= 1
    wrong = int((~(codes | scale)).sum())
    return wrong == 0, f"{n} bytes differ, {wrong} by more than a code"


class M3Nvfp4NormRopeIndexTopkDecodeReference(OpReference):
    def reference(
        self,
        *,
        qkv,
        q_norm_weight,
        k_norm_weight,
        index_q_norm_weight,
        index_k_norm_weight,
        cos_sin_cache,
        positions,
        slot_mapping,
        index_slot_mapping,
        kv_cache,
        index_cache,
        k_scale,
        v_scale,
        block_table,
        seq_lens,
        init_blocks=0,
        local_blocks=1,
        eps=1e-6,
        q_out,
        index_q_out,
        **_,
    ):
        """The right answer from the math, on copies of the pages: never writes the call's tensors."""
        import torch

        n = qkv.shape[0]
        nkv = kv_cache.shape[1] // 2
        nq, niq = q_out.shape[1], index_q_out.shape[1]  # the contracted call's own head counts
        rotary_dim = cos_sin_cache.shape[1]
        heads = qkv.float().view(n, -1, _D)
        cs = cos_sin_cache.float()[positions.long()]
        cos, sin = cs[:, : rotary_dim // 2], cs[:, rotary_dim // 2 :]

        def nr(h, w):
            return _norm_rope(heads[:, h], w.float(), cos, sin, eps, rotary_dim)

        q = torch.stack([nr(h, q_norm_weight) for h in range(nq)], 1).to(torch.bfloat16).view(n, -1)
        iq_cols = range(nq + 2 * nkv, nq + 2 * nkv + niq)
        index_q = torch.stack([nr(h, index_q_norm_weight) for h in iq_cols], 1).clamp(-448.0, 448.0)
        index_q = index_q.to(torch.float8_e4m3fn)
        ik = nr(nq + 2 * nkv + niq, index_k_norm_weight)
        codes, scales = _nvfp4(ik, 1.0)
        index_pages = index_cache.clone()
        for t in range(n):
            slot = int(index_slot_mapping[t])
            if slot >= 0:
                _put_index(index_pages[slot // _BLOCK].view(-1), slot % _BLOCK, codes[t], scales[t])
        kv_pages = kv_cache.clone()
        for h in range(nkv):
            k = _nvfp4(nr(nq + h, k_norm_weight), float(k_scale.reshape(-1)[0]))
            v = _nvfp4(heads[:, nq + nkv + h], float(v_scale.reshape(-1)[0]))
            for t in range(n):
                slot = int(slot_mapping[t])
                if slot >= 0:
                    kt, vt = (k[0][t], k[1][t]), (v[0][t], v[1][t])
                    _put_kv(kv_pages[slot // _BLOCK].view(-1), nkv, h, slot % _BLOCK, kt, vt)
        top = M3Nvfp4IndexTopkDecodeReference().reference(
            q=index_q.view(n, niq, _D),
            index_cache=index_pages,
            block_table=block_table,
            seq_lens=seq_lens,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
        )
        return {
            "q_out": q.view(n, nq, _D),
            "index_q_out": index_q.view(n, niq, _D),
            "kv_cache": kv_pages,
            "index_cache": index_pages,
            **top,
        }

    def check(self, outputs, expected, schema):
        """The top-k by m3_nvfp4_index_topk_decode's check, q and the index q under their declared bounds, the pages
        by ``_within_a_code``: every byte the kernel left alone the input's, every byte it wrote the reference's up to
        a rounding boundary."""
        failures = M3Nvfp4IndexTopkDecodeReference().check(outputs, expected, schema)
        for name, spec in schema.tensors().items():
            if name in ("kv_cache", "index_cache"):
                is_passed, detail = _within_a_code(outputs[name], expected[name])
            elif spec.error_bounds and name != "topk_idx":
                is_passed, detail = spec.error_bounds[0][1].compare(outputs[name], expected[name])
            else:
                continue
            if not is_passed:
                failures[name] = detail
        return failures
