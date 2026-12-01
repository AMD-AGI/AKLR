"""moe/grouped_variable_k.md §9 "Deep groups: deterministic split-K".

Line 174 (E19, E20, E34): "Swapping only the base keeps C's cache bits on the band; whether the band should get its
own was not measured on a grouped wgrad. On a dense split-K, `nt` partials cost 3-6% and `sc1` partials were 2.0-3.6%
faster with the K splits spread across XCDs; with a second kernel folding the bands, as here, a HIP microbenchmark had
`nt` band stores about 3% slower and `sc1` 1.2-1.3% slower on 224 MiB of bands but 2.8% faster on 56 MiB."
Line 194 (E31): "Eight reduce workgroups per tile instead of four: folding them back to four read flat."

The grouped wgrad (Turbo's FP8 file) is not on this machine; the relation E34 states is a general one, so this check
rebuilds E34's microbenchmark (bands.hip, no GEMM): a writer stores each 128x128 fp32 tile's C and S-1=7 bands at C's
pitch, all pieces of a tile on one XCD, a second kernel on the same stream folds the bands into C in ascending order
(R workgroups per tile, on the writer's XCD or the next). One reading = writer + fold in one CUDA graph, cache flushed
before each call (kbcheck's ruler; E34 used event time with L2 and MALL flushed). Band sizes 14, 56, 224, 448 MiB put
the bands under the per-XCD L2 (8 x 4 MiB), between L2 and MALL (256 MiB), at MALL, and over it. Line 194's relation
(R = 8 vs 4 fold workgroups per tile) is measured on the same fold kernel.
"""
import ctypes
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_variable_k__09_9_deep_groups_deterministic_split_k",
        "page": "moe/grouped_variable_k.md", "statements": [174, 194]}

HERE = Path(__file__).resolve().parent
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
N, S = 2048, 8
POL = {"default": 0, "nt": 1, "sc1": 2}


def _lib():
    out = Path(tempfile.mkdtemp(prefix="kb_bands_")) / "bands.so"
    subprocess.run(["hipcc", "-O3", "--offload-arch=gfx950", "-shared", "-fPIC", str(HERE / "bands.hip"), "-o",
                    str(out)], check=True)
    lib = ctypes.CDLL(str(out))
    lib.launch.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p] + [ctypes.c_int] * 6 + [ctypes.c_void_p]
    return lib


def run():
    import torch
    lib = _lib()
    task = kb.Task(kb.schema_text(GEMM, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))  # only for its clock
    points = []
    for m in (256, 1024, 2048, 4096, 6144, 8192):          # C 2..64 MiB; bands 14, 56, 112, 224, 336, 448 MiB
        C = torch.empty(m, N, dtype=torch.float32, device="cuda")
        bands = torch.empty((S - 1) * m * N, dtype=torch.float32, device="cuda")
        band_mib = (S - 1) * m * N * 4 // 2**20
        original = band_mib in (56, 224)

        def arm(pol, R=4, shift=0, spread=0):
            def call():
                rc = lib.launch(POL[pol], C.data_ptr(), bands.data_ptr(), m, N, S, R, shift, spread,
                                torch.cuda.current_stream().cuda_stream)
                assert rc == 0, rc
            return call

        arms = {"default band stores, fold R4 same XCD": arm("default"),
                "nt band stores, fold R4 same XCD": arm("nt"),
                "sc1 band stores, fold R4 same XCD": arm("sc1"),
                "default band stores, fold R8 same XCD": arm("default", R=8)}
        if original:
            arms.update({"default band stores, fold R4 next XCD": arm("default", shift=1),
                         "nt band stores, fold R4 next XCD": arm("nt", shift=1),
                         "sc1 band stores, fold R4 next XCD": arm("sc1", shift=1)})
            arms.update({"default band stores, pieces spread over XCDs": arm("default", spread=1),
                         "sc1 band stores, pieces spread over XCDs": arm("sc1", spread=1),
                         "nt band stores, pieces spread over XCDs": arm("nt", spread=1)})
        if band_mib == 224:
            arms["default band stores, fold R4 same XCD (again)"] = arm("default")
        # accuracy: every arm folds to the same C, which is the closed-form sum over the 8 pieces
        r = torch.arange(m, device="cuda").remainder(8).float()[:, None]
        cc = torch.arange(N, device="cuda").remainder(4).float()[None, :]
        want = sum((p + 1) * 0.5 + r + cc for p in range(S))
        for name, fn in arms.items():
            C.zero_(); bands.zero_(); fn(); torch.cuda.synchronize()
            err = (C - want).abs().max().item()
            assert err == 0.0, (name, err)
        t = kb.time_arms(task, arms, rounds=16)
        place = {"op": "split_k_band_fold_microbench", "band_mib": band_mib, "c_mib": m * N * 4 // 2**20,
                 "pieces": S, "tiles": (m // 128) * (N // 128)}
        base = t["default band stores, fold R4 same XCD"]
        for pol in ("nt", "sc1"):
            for xcd in (("same XCD", "next XCD") if original else ("same XCD",)):
                b = t[f"default band stores, fold R4 {xcd}"]
                a = t[f"{pol} band stores, fold R4 {xcd}"]
                # E34's sign at this place: nt slower at 224; sc1 slower at 224, faster at 56
                claim = None
                if band_mib == 224:
                    claim = "b"
                elif band_mib == 56 and pol == "sc1":
                    claim = "a"
                elif band_mib == 56 and pol == "nt":
                    claim = None
                points.append(kb.point({**place, "fold_xcd": xcd}, a, b,
                                       labels=(f"{pol} band stores, fold R4 {xcd}",
                                               f"default band stores, fold R4 {xcd}"),
                                       claim=claim, original=original, line=174))
        if original:
            for pol in ("nt", "sc1"):
                points.append(kb.point({**place, "fold_xcd": "pieces spread over XCDs"},
                                       t[f"{pol} band stores, pieces spread over XCDs"],
                                       t["default band stores, pieces spread over XCDs"],
                                       labels=(f"{pol} band stores, pieces spread over XCDs",
                                               "default band stores, pieces spread over XCDs"),
                                       claim="a" if pol == "sc1" else "b", original=False, line=174))
            points.append(kb.point({**place, "fold_xcd": "same XCD"}, t["default band stores, pieces spread over XCDs"],
                                   base, labels=("default band stores, pieces spread over XCDs",
                                                 "default band stores, pieces of a tile on one XCD"),
                                   claim=None, original=False, line=174))
        points.append(kb.point({**place, "fold_xcd": "same XCD"}, t["default band stores, fold R8 same XCD"], base,
                               labels=("fold R8 workgroups per tile", "fold R4 workgroups per tile"),
                               claim="tie", original=False, line=194))
        if band_mib == 224:
            points.append(kb.point({**place, "fold_xcd": "same XCD"}, t["default band stores, fold R4 same XCD (again)"],
                                   base, labels=("default band stores, fold R4 same XCD (again)",
                                                 "default band stores, fold R4 same XCD"),
                                   control=True, line=174))
        for name, v in t.items():
            print(band_mib, name, sorted(v)[len(v) // 2])
        del C, bands
        torch.cuda.empty_cache()
    return {"points": points,
            "finding": "band store cache bits (default / nt / sc1) and fold workgroups per tile, writer + fold time"}
