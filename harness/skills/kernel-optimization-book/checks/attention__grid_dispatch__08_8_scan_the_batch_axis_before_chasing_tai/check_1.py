"""attention/grid_dispatch.md, section 8 "Scan the batch axis before chasing tails".

line 152 (E20): "Before writing a persistent or work-stealing scheduler to collect the tail, fix the work per workgroup
and sweep only the batch. B = 1..16 read 1146.7 -> 1195.7 TF/s with the scored shape already on the asymptote, so
grid quantization plus LPT tail was <= 0.2% and that family was closed. A sequence-length sweep moves the grid and
the per-workgroup work together; doubling S bought +0.7%, i.e. an estimated ~1.4% of amortizable fixed cost."
line 158: "Read a pool from two or more points of a curve, never from an end point."

E20 was measured on a gpt-oss D=64 attention forward of a training project (Hq=64, Hkv=8, S=8192, causal), which is
not on this machine. The relation is measured here on aiter's own asm flash-attention forward
(aiter.ops.mha.fmha_v3_fwd, bf16, causal) at the same head counts but D=128: the asm fwd refuses D=64 on gfx950 and
aiter's CK fwd (flash_attn_func) needs a JIT build of more than 5 minutes here, and along the axes that move the grid
against the 256 CUs: B, S (per-workgroup work and q-tiles) and Hq (heads, so 8x fewer workgroups at Hq=8).

A comparison point compares time per batch element: arm a = t(B=Bmax)/Bmax (the asymptote), arm b = t(B)/B, both
read in the same paired rounds. The S point compares time per causal FLOP at S=16384 (a) against S=8192 (b), B=4.
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "attention__grid_dispatch__08_8_scan_the_batch_axis_before_chasing_tai",
        "page": "attention/grid_dispatch.md", "statements": [152, 158]}

# any task gives AKLR's clock (graph timer, cache flush); the arms build their own tensors
CLOCK_TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/mla_prefill/impls/flydsl/"
                  "mla_prefill_varlen_n_heads12_qk_head_dim192_v_head_dim128/f11f028bedd82c4a.json")
D = 128


def flops(B, S, Hq):
    # causal: S*(S+1)/2 scores per head, 2 GEMMs of 2*D flops per score
    return 4.0 * B * Hq * D * S * (S + 1) / 2


def make_arm(B, S, Hq, Hkv):
    import torch
    from aiter.ops.mha import fmha_v3_fwd
    g = torch.Generator(device="cuda").manual_seed(B * 7 + S + Hq)
    q = torch.randn(B, S, Hq, D, device="cuda", dtype=torch.bfloat16, generator=g)
    k = torch.randn(B, S, Hkv, D, device="cuda", dtype=torch.bfloat16, generator=g)
    v = torch.randn(B, S, Hkv, D, device="cuda", dtype=torch.bfloat16, generator=g)
    out = torch.empty_like(q)
    return (q, k, v, out), (lambda: fmha_v3_fwd(q, k, v, 0.0, D ** -0.5, True, -1, 0, False, False, 1, out=out))


def check_accuracy(B, S, Hq, Hkv):
    import torch
    (q, k, v, out), fn = make_arm(B, S, Hq, Hkv)
    fn()
    r = Hq // Hkv
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2).repeat_interleave(r, 1), v.transpose(1, 2).repeat_interleave(r, 1),
        is_causal=True).transpose(1, 2)
    err = (out.float() - ref.float()).abs().max().item()
    assert err < 2e-2, f"aiter fwd wrong at B={B} S={S} Hq={Hq}: max abs err {err}"
    return err


def batch_scan(task, points, S, Hq, Hkv, batches, line=152, claims=None, original_b=None):
    import torch
    arms, keep = {}, []
    for B in batches:
        tensors, fn = make_arm(B, S, Hq, Hkv)
        keep.append(tensors)
        arms[f"B={B}"] = fn
    times = kb.time_arms(task, arms)
    bmax = max(batches)
    asym = [t / bmax for t in times[f"B={bmax}"]]
    for B in batches:
        per = [t / B for t in times[f"B={B}"]]
        tfs = [flops(B, S, Hq) / (t * 1e-6) / 1e12 for t in times[f"B={B}"]]
        place = {"op": "attention_fwd", "kernel": "aiter fmha_v3_fwd (asm)", "Hq": Hq, "Hkv": Hkv, "D": D, "S": S,
                 "B": B, "causal": True}
        points.append(kb.value(place, tfs, what="TF/s", unit="TF/s", line=line, original=(B == original_b)))
        if B != bmax:
            points.append(kb.point(place, asym, per, line=line, original=(B == original_b),
                                   labels=(f"time per sequence at B={bmax} (asymptote)",
                                           f"time per sequence at B={B}"),
                                   claim=(claims or {}).get(B)))
    del keep
    torch.cuda.empty_cache()
    return times


def run():
    import torch
    task = kb.Task(kb.schema_text(CLOCK_TEMPLATE, workloads=[{"n_q": 893, "n_kv": 893, "n_offsets": 2}]))
    points = []
    errs = {}
    for shape in ((1, 8192, 64, 8), (1, 1024, 64, 8), (1, 8192, 8, 1), (1, 1024, 8, 1)):
        errs[str(shape)] = check_accuracy(*shape)
    torch.cuda.empty_cache()

    # the original head shape, S=8192: E20 says B=1 is 4.3% and B=2 1.6% below the asymptote, B>=4 on it (<=0.2%)
    batch_scan(task, points, 8192, 64, 8, [1, 2, 4, 8, 16], claims={1: "a", 2: "a", 4: "tie", 8: "tie"},
               original_b=4)
    # short sequences: 8 q-tiles per head, small per-workgroup work
    batch_scan(task, points, 1024, 64, 8, [1, 4, 16, 64])
    # few heads: Hq=8 gives 1/8 of the workgroups, B=1 S=8192 is below one per CU
    batch_scan(task, points, 8192, 8, 1, [1, 2, 4, 8, 16, 32])
    batch_scan(task, points, 1024, 8, 1, [1, 4, 16, 64, 256])

    # S doubling at B=4 (E20: 1190.3 -> 1198.6 TF/s, +0.7%), time per causal FLOP; and the control
    arms, keep = {}, []
    for S in (8192, 16384):
        tensors, fn = make_arm(4, S, 64, 8)
        keep.append(tensors)
        arms[f"S={S}"] = fn
    arms["S=8192 again"] = arms["S=8192"]
    times = kb.time_arms(task, arms)
    f1, f2 = flops(4, 8192, 64), flops(4, 16384, 64)
    per16 = [t / f2 * 1e12 for t in times["S=16384"]]
    per8 = [t / f1 * 1e12 for t in times["S=8192"]]
    place = {"op": "attention_fwd", "kernel": "aiter fmha_v3_fwd (asm)", "Hq": 64, "Hkv": 8, "D": D, "B": 4,
             "causal": True, "S": "8192 vs 16384"}
    points.append(kb.point(place, per16, per8, line=152, original=True, claim="a",
                           labels=("time per causal FLOP at S=16384", "time per causal FLOP at S=8192")))
    points.append(kb.point({**place, "S": 8192}, times["S=8192"], times["S=8192 again"], line=152, control=True,
                           labels=("aiter fwd B=4 S=8192", "aiter fwd B=4 S=8192 (same arm)")))
    del keep
    return {"points": points, "accuracy_max_abs_err": errs,
            "finding": "per-sequence time of aiter's causal fwd against the batch, at fixed S and heads"}
