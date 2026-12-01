"""gemm/grid_pricing.md section 2, line 179 (E50): "A bandwidth reduce beats an atomic-fused one here, 'since
same-address HBM atomics serialise' (gemm_mxfp4_kernel.py:4536-4538). Atomic split-K is also not bitwise
reproducible once an output receives three or more partials, or two on a C that is not zeroed first, since partials
are added in arrival order (E50); bit-identical repeats do not prove that order fixed."

Part 1, timing (the Turbo MXFP4 kernel is not here; the relation is measured on the delivered bf16 GEMM
N 6144 x K 16384, bcdd859c59f09017, through two variants of its split-K path, copied from
/shared/checks/gemm__wait_free_fold__03_when_it_applies/, same tiles and splits: split 4 at m <= 64, 3 above):
  atomic-fused      torch.zeros of one fp32 plane, the GEMM's splits fp32-atomic-add (agent scope) into it, copy to bf16
  bandwidth reduce  the GEMM's splits store fp32 planes, then torch .sum(0) and a copy to bf16
Part 2, reproducibility (E50's kernel, aiter's FlyDSL gemm_a16w16 'ft' with its atomic split-K: split 0 zeroes C,
every split atomically adds its partial): 120 calls a place on the same inputs, each after a 512 MiB write and beside a
copy on another stream; the reading is the number of calls whose output differs bit for bit from the first call's.
"""
import os
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__grid_pricing__02_2_split_k_gate_on_wave_quantization_then", "page": "gemm/grid_pricing.md",
        "statements": [179]}
HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n6144_k16384/bcdd859c59f09017.json"
SPLITS = {32: 4, 64: 4, 128: 3, 256: 3}
# E50's places: (M, N, K, split, out dtype, E50's count of differing calls in 120 or None)
REPRO = [(1280, 64, 4096, 8, "bf16", 119), (512, 2560, 6144, 3, "bf16", 119), (2048, 2048, 2048, 4, "bf16", 0),
         (1280, 64, 4096, 2, "bf16", None), (1280, 64, 4096, 8, "fp32", 115)]
CALLS = 120


def timing(points, notes):
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"m": m} for m in SPLITS]))
    arms = {"atomic-fused (fp32 atomics into a zeroed plane)": kb.load_dir(os.path.join(HERE, "atomic_k16384")).run,
            "bandwidth reduce (fp32 planes, torch sum(0))": kb.load_dir(os.path.join(HERE, "reduce_k16384")).run}
    la, lb = list(arms)
    for case in task.cases:
        m = int(float(case.split("=")[1]))
        snr = {k: kb.accuracy(task, fn, case)["out"]["snr_db"] for k, fn in arms.items()}
        notes.append(f"m={m} snr " + ", ".join(f"{v:.1f}" for v in snr.values()))
        assert min(snr.values()) >= 60.0, snr
        times = kb.time_kernels(task, case, arms)
        place = {"op": "gemm", "n": 6144, "k": 16384, "m": m, "splits": SPLITS[m]}
        if m == 64:
            points.append(kb.point(dict(place, control=True), times[lb], times[lb], labels=(lb, lb + " again"),
                                   control=True, line=179))
        points.append(kb.point(place, times[lb], times[la], labels=(lb, la), claim="a", line=179))


def repro(points, notes):
    import torch
    from aiter.ops.flydsl.gemm_kernels import flydsl_hgemm

    side = torch.cuda.Stream()
    big = torch.empty(512 << 20, dtype=torch.uint8, device="cuda")
    src = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
    dst = torch.empty_like(src)
    for M, N, K, s, od, e50 in REPRO:
        g = torch.Generator(device="cuda").manual_seed(7)
        a = torch.randn((M, K), device="cuda", dtype=torch.bfloat16, generator=g)
        b = torch.randn((N, K), device="cuda", dtype=torch.bfloat16, generator=g)
        dt = torch.bfloat16 if od == "bf16" else torch.float32
        tile = None
        for bm, bn, mw, nw in ((64, 64, 2, 2), (32, 64, 1, 2), (64, 32, 2, 1)):
            try:
                o = torch.empty((M, N), device="cuda", dtype=dt)
                flydsl_hgemm(a, b, out=o, block_m=bm, block_n=bn, block_k=64, stages=2, split_k=s, m_waves=mw,
                             n_waves=nw, policy="ft", out_dtype=dt)
                torch.cuda.synchronize()
                ref = (a.float() @ b.float().t())
                err = ((o.float() - ref).abs().max() / ref.abs().max()).item()
                if err < 2e-2:
                    tile = (bm, bn, mw, nw)
                    break
                notes.append(f"repro {M}x{N}x{K} s{s} tile {bm}x{bn}: rel err {err:.3g}")
            except Exception as exc:
                notes.append(f"repro {M}x{N}x{K} s{s} tile {bm}x{bn}: {type(exc).__name__}")
        if tile is None:
            continue
        bm, bn, mw, nw = tile
        first, differ = None, 0
        with kb.card():
            for i in range(CALLS):
                big.fill_(i & 0xFF)  # a 512 MiB write before each call
                o = torch.empty((M, N), device="cuda", dtype=dt)
                with torch.cuda.stream(side):
                    dst.copy_(src)  # a copy beside the GEMM on another stream
                flydsl_hgemm(a, b, out=o, block_m=bm, block_n=bn, block_k=64, stages=2, split_k=s, m_waves=mw,
                             n_waves=nw, policy="ft", out_dtype=dt)
                torch.cuda.synchronize()
                bits = o.view(torch.int16 if od == "bf16" else torch.int32)
                if first is None:
                    first = bits.clone()
                elif not torch.equal(bits, first):
                    differ += 1
        notes.append(f"repro {M}x{N}x{K} s{s} {od} tile {bm}x{bn}: {differ} of {CALLS - 1} calls differ")
        place = {"op": "gemm", "m": M, "n": N, "k": K, "splits": s, "c_dtype": od, "kernel": "aiter flydsl ft atomic split-K",
                 "tile": f"{bm}x{bn}"}
        # E50's count is given in the place (claimed=0 would divide by zero in the verdict's percentage)
        points.append(kb.value(dict(place, e50_differing_of_120=e50), [float(differ)],
                               what=f"calls of {CALLS - 1} whose output differs bitwise from the first",
                               unit="count", claimed=None, original=e50 is not None, line=179))


def run():
    points, notes = [], []
    repro(points, notes)
    timing(points, notes)
    return {"points": points, "finding": "; ".join(notes)}


if __name__ == "__main__":
    r = run()
    for p in r["points"]:
        if p["kind"] == "comparison":
            print(p["place"], p["labels"], round(p["a_median"], 2), round(p["b_median"], 2), p["winner"])
        else:
            print(p["place"], p["median"], p["claimed"])
    print(r["finding"])
