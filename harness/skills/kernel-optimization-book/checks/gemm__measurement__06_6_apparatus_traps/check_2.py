"""gemm/measurement.md §6 "Apparatus traps", line 160 (E33, E38):
"Input placement moves a GEMM too. Where B was allocated alone moved one bf16 GEMM binary from 91 to 102 us and
reversed a K-chunk ranking whose two settings were within 2% of each other. With byte-identical copies of B at
different offsets, Triton bf16 GEMMs moved by up to 8% and hipBLASLt by under 2%, while Triton configurations 6% or
more apart kept their order. Rank address-sensitive settings on the mean over several allocation offsets."

Arms: the same binary on byte-identical copies of B, each copy in an allocation of its own at a byte offset inside
it (0, 4 KiB, 64 KiB, 1 MiB + 4 KiB, 37 MB, 211 MB), all other tensors shared, one time_arms call per place (paired).
Places: delivered FlyDSL bf16 GEMM n6144 k16384 at m=512 (E33's place) and m=4096, the delivered m<=128 build at
m=16; hipBLASLt torch.mm at M512 N6144 K16384 and M1024 N8192 K8192; aiter Triton gemm_a16w16 128x128 tiles at
M1024 N8192 K8192 (E38's place) with BLOCK_K 32 / 64 / 128 on three placements each (ranking).
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__measurement__06_6_apparatus_traps", "page": "gemm/measurement.md", "statements": [160]}
LINE = 160
BIG_T = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n6144_k16384/83ba6c53658c6b24.json"
SMALL_T = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n6144_k16384/bcdd859c59f09017.json"
OFFSETS = {"B@+0": 0, "B@+4KiB": 4096, "B@+64KiB": 65536, "B@+1MiB+4KiB": (1 << 20) + 4096,
           "B@+37MB": 37_000_448, "B@+211MB": 211_001_344}


def _copies(b, offsets):
    import torch
    nbytes = b.numel() * b.element_size()
    out = {}
    for label, off in offsets.items():
        raw = torch.empty(nbytes + off, dtype=torch.uint8, device=b.device)
        view = raw[off:off + nbytes].view(b.dtype).view(b.shape)
        view.copy_(b)
        view._kb_keep = raw
        out[label] = view
    return out


def _spread_points(place, times, claim_each=None, original=False):
    import statistics
    pts = []
    base = "B@+0"
    for label in times:
        if label != base:
            pts.append(kb.point(place, times[base], times[label], labels=("B copy at offset 0", f"B copy {label}"),
                                claim=claim_each, line=LINE, original=original))
    meds = [statistics.median(v) for v in times.values()]
    pts.append(kb.value(place, [100.0 * (max(meds) - min(meds)) / min(meds)], what="spread of medians over B placements",
                        unit="%", line=LINE, original=original))
    return pts


def run():
    import torch
    points = []
    torch.cuda.synchronize()
    # FlyDSL delivered kernels
    for tmpl, ms in ((BIG_T, (512, 4096)), (SMALL_T, (16,))):
        kern = kb.load_impl(tmpl)
        task = kb.Task(kb.schema_text(tmpl, workloads=[{"m": m} for m in ms]))
        for case in task.cases:
            m = int(kb._case_axes(case)["m"])
            snr = kb.accuracy(task, kern.run, case)["out"]["snr_db"]
            assert snr > 30, snr
            call = task.kernel_call(case)
            copies = _copies(call["b"], OFFSETS)
            ref = kern.run(**call); ref = call["out"].clone()
            calls = {}
            for label, bc in copies.items():
                c = dict(call); c["b"] = bc; calls[label] = c
                kern.run(**c); torch.cuda.synchronize()
                assert torch.equal(c["out"], ref), label   # byte-identical inputs, same binary: same output
            arms = {label: (lambda c=c: kern.run(**c)) for label, c in calls.items()}
            times = {k: kb._at_case(v, case) for k, v in kb.time_arms(task, arms).items()}
            place = {"op": "gemm", "m": m, "n": 6144, "k": 16384, "kernel": "FlyDSL delivered " + tmpl.split("/")[-1][:8]}
            points += _spread_points(place, times, original=(m == 512))
            if m == 512:
                points.append(kb.point(place, times["B@+0"], times["B@+0"],
                                       labels=("B@+0", "B@+0 (same arm)"), control=True, line=LINE))
            del copies, calls, arms
            torch.cuda.empty_cache()
        del kern

    task = kb.Task(kb.schema_text(BIG_T, workloads=[{"m": 512}]))
    g = torch.Generator(device="cuda").manual_seed(0)
    # hipBLASLt torch.mm
    for M, N, K in ((512, 6144, 16384), (1024, 8192, 8192)):
        a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16, generator=g)
        b = torch.randn(N, K, device="cuda", dtype=torch.bfloat16, generator=g)
        y = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
        copies = _copies(b, OFFSETS)
        arms = {label: (lambda bc=bc: torch.mm(a, bc.t(), out=y)) for label, bc in copies.items()}
        times = kb.time_arms(task, arms)
        points += _spread_points({"op": "gemm", "m": M, "n": N, "k": K, "kernel": "hipBLASLt torch.mm"}, times,
                                 claim_each="tie", original=True)
        del copies, arms
        torch.cuda.empty_cache()

    # aiter Triton gemm_a16w16, 128x128 tiles, BLOCK_K 32/64/128
    from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16
    M, N, K = 1024, 8192, 8192
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16, generator=g)
    b = torch.randn(N, K, device="cuda", dtype=torch.bfloat16, generator=g)
    y = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    ref = (a.float() @ b.float().t())

    def cfg(bk):
        return {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": bk, "GROUP_SIZE_M": 8, "num_warps": 8,
                "num_stages": 2, "waves_per_eu": 2, "matrix_instr_nonkdim": 16, "cache_modifier": None,
                "NUM_KSPLIT": 1, "SPLITK_BLOCK_SIZE": 8192}
    copies = _copies(b, OFFSETS)
    for bk in (32, 64, 128):
        gemm_a16w16(a, b, dtype=torch.bfloat16, y=y, config=cfg(bk), backend="triton"); torch.cuda.synchronize()
        err = (y.float() - ref).pow(2).sum() / ref.pow(2).sum()
        assert float(err) < 1e-4, (bk, float(err))
    arms = {label: (lambda bc=bc: gemm_a16w16(a, bc, dtype=torch.bfloat16, y=y, config=cfg(64), backend="triton"))
            for label, bc in copies.items()}
    times = kb.time_arms(task, arms)
    place = {"op": "gemm", "m": M, "n": N, "k": K, "kernel": "aiter Triton gemm_a16w16 128x128x64"}
    points += _spread_points(place, times, original=True)
    # ranking of BLOCK_K over three placements
    sel = ["B@+0", "B@+64KiB", "B@+211MB"]
    arms = {f"BK{bk} {lab}": (lambda bc=copies[lab], bk=bk: gemm_a16w16(a, bc, dtype=torch.bfloat16, y=y,
                                                                       config=cfg(bk), backend="triton"))
            for bk in (32, 64, 128) for lab in sel}
    times = kb.time_arms(task, arms)
    for lab in sel:
        for x, z in ((32, 64), (64, 128), (32, 128)):
            points.append(kb.point({"op": "gemm", "m": M, "n": N, "k": K, "kernel": "aiter Triton 128x128",
                                    "b_placement": lab},
                                   times[f"BK{x} {lab}"], times[f"BK{z} {lab}"],
                                   labels=(f"Triton 128x128 BLOCK_K {x}", f"Triton 128x128 BLOCK_K {z}"), line=LINE))
    return {"points": points, "finding": "spread of one binary's time over byte-identical B copies at six "
                                         "allocation offsets, and Triton BLOCK_K ranking per placement"}
