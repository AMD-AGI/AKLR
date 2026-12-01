"""attention/grid_dispatch.md, section 6 "Key the tile heuristic on the axis the grid spreads over".

line 134: "A KV-outer kernel's grid is `B · Hkv · ceil(Skv / BLOCK_KV) · q_split` (fills the CUs with Skv); a Q-outer
kernel's grid scales with Sq. *(field, E18)* Choosing the KV-outer kernel's tile and split from Sq cost 20% more time
(15.03 against 12.49 ms) at Sq = 2048, Skv = 16384."
line 138: "Square shapes never expose this; put rectangular shapes in the acceptance set."

E18 was measured on Primus-Turbo's FlyDSL dK/dV backward kernel, which is not on this machine. The relation is
measured here on a KV-outer attention backward that is: aiter's Triton one-kernel backward
(aiter.ops.triton.attention.mha_onekernel_bwd), whose grid is (Hkv, ceil(max(Sq, Skv) / BLOCK_N1), B) and whose
programs each own one BLOCK_N1 tile of K/V (dK/dV) and stream every Q block past it. The knob is BLOCK_N1, the
KV tile.

The two arms are the same "fill" heuristic keyed on two axes: the largest KV tile in (128, 64, 32) that gives
B * Hkv * ceil(S / tile) >= 2 * 256 workgroups (two per CU), with S = Sq ("tile from Sq") or S = Skv ("tile from
Skv"); 32 when none does. In this kernel the grid spreads over max(Sq, Skv) (programs past Skv only do dQ), so the
claim at each place is the arm keyed on the longer axis. hd 64, bf16, causal (bottom-right aligned, as in the evidence's "full causal").
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "attention__grid_dispatch__06_6_key_the_tile_heuristic_on_the_axis_the",
        "page": "attention/grid_dispatch.md", "statements": [134, 138]}

CLOCK_TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/attention/impls/triton/"
                  "unified_attention_max_q8_kv_split_pages_n_heads16_n_kv_heads2_head_dim64_block_size16/"
                  "6a75fb72aaa797fc.json")
CUS = 256
D = 64

# (B, Hkv, Sq, Skv): the original place, Sq << Skv at small grid, the reversed rectangle, a square, short Sq
PLACES = [
    (4, 4, 2048, 16384),
    (1, 4, 1024, 16384),
    (1, 4, 2048, 16384),
    (4, 4, 1024, 16384),
    (2, 8, 512, 8192),
    (4, 4, 16384, 2048),
    (4, 4, 4096, 4096),
]


def fill_tile(b, h, s):
    for tile in (128, 64, 32):
        if b * h * -(-s // tile) >= 2 * CUS:
            return tile
    return 32


def config(block_n1):
    return {
        "preprocess_kernel": {"PRE_BLOCK": 128},
        "onekernel": {"BLOCK_M1": 32, "BLOCK_N1": block_n1, "BLOCK_M2": 128, "BLOCK_N2": 32,
                      "BLK_SLICE_FACTOR": 2, "waves_per_eu": 1, "matrix_instr_nonkdim": 16,
                      "num_warps": 4, "num_ctas": 1, "num_stages": 1},
    }


def make_inputs(b, h, sq, skv):
    import torch
    from aiter.ops.triton.attention.mha import flash_attn_func

    g = torch.Generator(device="cuda").manual_seed(0)
    q = torch.randn(b, sq, h, D, device="cuda", dtype=torch.bfloat16, generator=g)
    k = torch.randn(b, skv, h, D, device="cuda", dtype=torch.bfloat16, generator=g)
    v = torch.randn(b, skv, h, D, device="cuda", dtype=torch.bfloat16, generator=g)
    do = torch.randn(b, sq, h, D, device="cuda", dtype=torch.bfloat16, generator=g)
    o, lse = flash_attn_func(q, k, v, causal=True, return_lse=True)[:2]
    return q, k, v, o.contiguous(), lse.contiguous(), do


def arm(inputs, block_n1, sq, skv):
    import torch
    from aiter.ops.triton.attention.mha_onekernel_bwd import flash_attn_onekernel_backward

    q, k, v, o, lse, do = inputs
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    cfg = config(block_n1)

    def call():
        flash_attn_onekernel_backward(do, q, k, v, o, lse, dq, dk, dv, None, D ** -0.5, None, True, None, None,
                                      sq, skv, 0.0, config=cfg)
    return call, (dq, dk, dv)


def rel_err(a, b):
    return float((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-6))


def reference_snr():
    """The kernel against a float32 torch backward at a small rectangular causal shape (bottom-right)."""
    import torch
    b, h, sq, skv = 1, 2, 256, 1024
    inputs = make_inputs(b, h, sq, skv)
    q, k, v, o, lse, do = inputs
    worst = 0.0
    for tile in (32, 64, 128):
        call, outs = arm(inputs, tile, sq, skv)
        call(); torch.cuda.synchronize()
        qf, kf, vf = (t.float().transpose(1, 2).requires_grad_() for t in (q, k, v))
        s = qf @ kf.transpose(-1, -2) * D ** -0.5
        mask = torch.ones(sq, skv, device="cuda", dtype=torch.bool).tril(skv - sq)
        p = s.masked_fill(~mask, float("-inf")).softmax(-1)
        (p @ vf).backward(do.float().transpose(1, 2))
        for got, ref in zip(outs, (qf.grad, kf.grad, vf.grad)):
            worst = max(worst, rel_err(got.transpose(1, 2), ref))
    return worst


def run():
    import torch

    task = kb.Task(kb.schema_text(CLOCK_TEMPLATE, workloads=[
        {"total_q": 8, "batch": 1, "n_offsets": 2, "n_blocks": 65536, "max_blocks": 2048}]))
    ref_err = reference_snr()
    assert ref_err < 0.02, f"aiter onekernel bwd against fp32 torch: max rel err {ref_err}"
    points, notes = [], [f"vs fp32 torch at B1 H2 Sq256 Skv1024: max rel err {ref_err:.4f}"]
    for b, h, sq, skv in PLACES:
        t_sq, t_skv = fill_tile(b, h, sq), fill_tile(b, h, skv)
        inputs = make_inputs(b, h, sq, skv)
        tiles = sorted({t_sq, t_skv, 64, 128})
        arms, outs = {}, {}
        for tile in tiles:
            arms[f"KV tile {tile}"], outs[tile] = arm(inputs, tile, sq, skv)
            arms[f"KV tile {tile}"]()
        torch.cuda.synchronize()
        for tile in tiles:  # every tile against the 128 tile: same math, other tiling
            err = max(rel_err(x, y) for x, y in zip(outs[tile], outs[128]))
            assert err < 0.02, f"tile {tile} disagrees with tile 128 at {(b, h, sq, skv)}: {err}"
        square = sq == skv
        if square:
            arms["KV tile 128 (control)"] = arms["KV tile 128"]
        times = kb.time_arms(task, arms, rounds=16)
        place = {"op": "attention_bwd", "kernel": "aiter triton onekernel bwd (KV-outer dK/dV)", "B": b, "Hkv": h,
                 "Sq": sq, "Skv": skv, "head_dim": D, "causal": True,
                 "grid_at_128": b * h * -(-max(sq, skv) // 128)}
        original = (b, h, sq, skv) == (4, 4, 2048, 16384)
        if t_sq != t_skv:
            points.append(kb.point(dict(place, tiles=f"Sq-keyed {t_sq}, Skv-keyed {t_skv}"),
                                   times[f"KV tile {t_skv}"], times[f"KV tile {t_sq}"],
                                   labels=(f"KV tile {t_skv} (fill keyed on Skv)", f"KV tile {t_sq} (fill keyed on Sq)"),
                                   claim="a" if skv >= sq else "b", original=original, line=134))
        else:  # both keys pick the same tile: there is nothing to expose; record 64 against 128 for the map
            points.append(kb.point(dict(place, tiles=f"both keys pick {t_sq}"),
                                   times["KV tile 128"], times["KV tile 64"],
                                   labels=("KV tile 128", "KV tile 64"), line=138))
        if square:
            points.append(kb.point(dict(place, control=True), times["KV tile 128"], times["KV tile 128 (control)"],
                                   labels=("KV tile 128", "KV tile 128 (control)"), control=True, line=134))
        for tile in tiles:
            points.append(kb.value(dict(place, tile=tile), times[f"KV tile {tile}"],
                                   what=f"bwd time, KV tile {tile}", line=134))
        notes.append(f"{(b, h, sq, skv)}: " + ", ".join(
            f"{t}={sorted(times[f'KV tile {t}'])[8]:.0f}us" for t in tiles))
        del inputs, arms, outs
        torch.cuda.empty_cache()
    return {"points": points, "finding": "; ".join(notes)}
