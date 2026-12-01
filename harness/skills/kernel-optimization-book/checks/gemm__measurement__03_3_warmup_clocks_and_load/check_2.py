"""gemm/measurement.md section 3 "Warmup, clocks and load", lines 112 and 109.

line 112 (E13, E14, E35): "Cache, residency, swizzle and placement levers can fail to transfer from isolated
  back-to-back loops. ... Levers that delete bytes or requests can keep their sign and still shrink (a second global
  read per row deleted from a HIP fp8 cast kernel saved 4.5 us isolated, 3.1 us inside a four-kernel sequence (E35)):
  the isolated reading need not be a lower bound; re-measure them in the step."
line 109 (E12): "Measure CU-fill levers under the real load mix. An isolated loop let the under-filled arm boost to
  1699 MHz and made a tail split look negative; under the real mix both arms ran at ~1605 MHz and the split won."

E13/E14's MXFP8/MXFP4 training cast kernels, E35's HIP cast and E12's MXFP4 wgrad GEMM are not on this machine.
The relations are measured on arms built here:
  * line 112: a Triton row-wise fp8 e4m3 cast of a bf16 matrix (cast/casts.py), one read of each row against two
    (the second global read per row deleted, as in E35), isolated and inside producer (bf16 scale of the input)
    -> cast -> 4096^3 bf16 hipBLASLt GEMM -> consumer (a copy of the fp8 output), at 1024 / 8192 / 32768 rows of
    8192 (16 MiB, 128 MiB, 512 MiB of input: inside L2+MALL, inside MALL, beyond MALL).
  * line 109: an under-filled bf16 GEMM, hipBLASLt's own choice (torch.matmul) against an explicit split-K 8
    (torch.bmm over 8 K slices, then a sum), isolated and right after an 8192^3 bf16 GEMM (a full-card,
    power-capped neighbour) in the same graph call.
Ruler: kbcheck's graph reading (AKLR's bench_cudagraph: cache flushed before every call, the call's kernel
durations summed). A sequence reading is the sum of its kernels' durations; the arm's time inside the sequence
is the sequence minus the same sequence without the arm (both arms of every round paired).
"""
import statistics, sys
from pathlib import Path
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__measurement__03_3_warmup_clocks_and_load", "page": "gemm/measurement.md",
        "statements": [112, 109]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1280_k7168/67a621bfd7700a60.json"
ROUNDS = 12


def diff(x, y):
    return [a - b for a, b in zip(x, y)]


def run():
    import torch
    casts = kb.load_dir(HERE / "cast", entry="casts.py")
    points = []
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"m": 64}]))
    torch.manual_seed(0)
    ga = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    gb = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    # ---- line 112: delete the second read per row, isolated and in the four-kernel sequence ----
    for rows in (1024, 8192, 32768):
        src = torch.randn(rows, 8192, device="cuda", dtype=torch.bfloat16)
        x = torch.empty_like(src)
        q = torch.empty(rows, 8192, device="cuda", dtype=torch.float8_e4m3fn)
        qc = torch.empty_like(q)
        s = torch.empty(rows, device="cuda", dtype=torch.float32)
        x.copy_(src)
        casts.one_read(x, q, s); q1, s1 = q.clone(), s.clone()
        casts.two_read(x, q, s)
        torch.cuda.synchronize()
        same = bool(torch.equal(q1.view(torch.uint8), q.view(torch.uint8)) and torch.equal(s1, s))
        ref = (x.float() / (x.float().abs().amax(1, keepdim=True) / 448.0)).to(torch.float8_e4m3fn)
        bad = int((ref.view(torch.uint8) != q.view(torch.uint8)).sum())
        print(f"rows={rows}: one_read == two_read bitwise: {same}; elements off the torch reference: {bad}", flush=True)
        deq = (q.float() * s[:, None] - x.float()).abs() / x.float().abs().clamp_min(1e-3)
        print(f"rows={rows}: dequantized max relative error {float(deq.max()):.3f}", flush=True)
        assert same and bad < rows * 8192 * 1e-3 and float(deq.max()) < 0.07  # e4m3: 3 mantissa bits

        def seq(cast):
            torch.mul(src, 1.5, out=x)
            if cast is not None:
                cast(x, q, s)
            torch.matmul(ga, gb)
            qc.copy_(q)
        arms = {
            "cast, one read per row": lambda: casts.one_read(x, q, s),
            "cast, two reads per row": lambda: casts.two_read(x, q, s),
            "sequence with one-read cast": lambda: seq(casts.one_read),
            "sequence with one-read cast (copy)": lambda: seq(casts.one_read),
            "sequence with two-read cast": lambda: seq(casts.two_read),
            "sequence without cast": lambda: seq(None),
        }
        t = kb.time_arms(task, arms, rounds=ROUNDS)
        place = {"op": "fp8 row cast", "rows": rows, "cols": 8192, "input_mib": rows * 8192 * 2 // 2**20}
        points.append(kb.point({**place, "where": "isolated"}, t["cast, one read per row"],
                               t["cast, two reads per row"], labels=("cast, one read per row", "cast, two reads per row"),
                               claim="a", line=112, original=rows == 8192))
        in1 = diff(t["sequence with one-read cast"], t["sequence without cast"])
        in2 = diff(t["sequence with two-read cast"], t["sequence without cast"])
        points.append(kb.point({**place, "where": "in producer->cast->4096^3 GEMM->consumer"}, in1, in2,
                               labels=("cast, one read per row", "cast, two reads per row"), claim="a",
                               line=112, original=rows == 8192))
        iso_saving = diff(t["cast, two reads per row"], t["cast, one read per row"])
        seq_saving = diff(t["sequence with two-read cast"], t["sequence with one-read cast"])
        points.append(kb.value({**place, "where": "isolated"}, iso_saving, what="saving of the deleted read",
                               claimed=4.54 if rows == 8192 else None, line=112, original=rows == 8192))
        points.append(kb.value({**place, "where": "in producer->cast->4096^3 GEMM->consumer"}, seq_saving,
                               what="saving of the deleted read", claimed=3.11 if rows == 8192 else None,
                               line=112, original=rows == 8192))
        points.append(kb.value(place, [statistics.median(seq_saving) / statistics.median(iso_saving)],
                               what="in-sequence saving over isolated saving", unit="x",
                               claimed=0.69 if rows == 8192 else None, line=112, original=rows == 8192))
        if rows == 8192:
            points.append(kb.point({**place, "where": "sequence"}, t["sequence with one-read cast"],
                                   t["sequence with one-read cast (copy)"],
                                   labels=("sequence with one-read cast", "sequence with one-read cast (copy)"),
                                   control=True, line=112))
        del src, x, q, qc, s, q1, s1, ref
    # ---- line 109: split-K of an under-filled GEMM, isolated and after a full-card GEMM ----
    ha = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    hb = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    for m, n, k in ((128, 1280, 32768), (256, 4096, 16384), (2048, 4096, 8192)):
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / 64
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16) / 64
        a3 = a.view(m, 8, k // 8).permute(1, 0, 2)
        b3 = b.view(8, k // 8, n)
        plain = lambda: torch.matmul(a, b)
        split = lambda: torch.bmm(a3, b3).sum(0)
        err = float((plain().float() - split().float()).abs().max() / plain().float().abs().max())
        print(f"m={m} n={n} k={k}: split-K 8 vs plain max rel diff {err:.2e}", flush=True)
        assert err < 2e-2
        arms = {
            "hipBLASLt own choice": plain,
            "split-K 8 (bmm + sum)": split,
            "8192^3 GEMM, then hipBLASLt own choice": lambda: (torch.matmul(ha, hb), plain()),
            "8192^3 GEMM, then split-K 8": lambda: (torch.matmul(ha, hb), split()),
            "8192^3 GEMM alone": lambda: torch.matmul(ha, hb),
        }
        t = kb.time_arms(task, arms, rounds=ROUNDS)
        place = {"op": "gemm", "m": m, "n": n, "k": k, "dtype": "bf16"}
        points.append(kb.point({**place, "where": "isolated"}, t["hipBLASLt own choice"], t["split-K 8 (bmm + sum)"],
                               labels=("hipBLASLt own choice", "split-K 8 (bmm + sum)"), line=109))
        mixed_plain = diff(t["8192^3 GEMM, then hipBLASLt own choice"], t["8192^3 GEMM alone"])
        mixed_split = diff(t["8192^3 GEMM, then split-K 8"], t["8192^3 GEMM alone"])
        points.append(kb.point({**place, "where": "after an 8192^3 GEMM in the same call"}, mixed_plain, mixed_split,
                               labels=("hipBLASLt own choice", "split-K 8 (bmm + sum)"), line=109))
    return {"points": points, "finding": "see verdict lines"}
