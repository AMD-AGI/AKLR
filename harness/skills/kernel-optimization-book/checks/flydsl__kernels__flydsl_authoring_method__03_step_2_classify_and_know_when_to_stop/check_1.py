"""flydsl/kernels/flydsl_authoring_method.md, Step 2 — classify, and know when to stop.

line 53 (E1): "No cross-thread reuse → LDS staging pays only if it buys something else: coalescing a layout change,
or a deeper load pipeline (Tier 2). In the same layout it gained nothing (1.00× against direct 16-byte loads and
stores); on a transpose it beat per-element 2-byte stores by 1.42× but only matched an in-register transpose with
16-byte accesses."  E1: HIP test kernel, bf16, 16384x16384 transpose, hipEvent median (not on this machine).

line 41 (unmarked): "gfx950: 160 KiB LDS, 64 banks, 256 CUs, wave64" and get_rocm_arch().

The arms are HIP kernels of our own (lds/build.py), bit-exact against torch's copy / transpose before timing, read
with AKLR's graph ruler (cache flushed before each call). A gemm task is used only for its clock.
"""
import os
import sys

sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lds"))
import kbcheck as kb

META = {"order": "flydsl__kernels__flydsl_authoring_method__03_step_2_classify_and_know_when_to_stop",
        "page": "flydsl/kernels/flydsl_authoring_method.md", "statements": [41, 53]}
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
# (rows, cols) of the bf16 matrix: 512 MiB (E1's place), 256 MiB non-square, 32 MiB (inside MALL), 2 MiB (inside
# the 4 MiB L2), 8 MiB (just above L2), 128 KiB (a few hundred workgroups: launch/latency bound)
SHAPES = [(16384, 16384), (2048, 65536), (4096, 4096), (2048, 2048), (1024, 1024), (256, 256)]
CP_D, CP_L, T2, TL, TR = list(__import__("build").ARMS)


def run():
    import torch
    import build

    mod = build.build()
    task = kb.Task(kb.schema_text(GEMM, axes={"n": 896, "k": 7168}, workloads=[{"m": 1}]))  # only for its clock
    points = []

    props = torch.cuda.get_device_properties(0)
    try:
        from flydsl.runtime.device import get_rocm_arch
        arch = get_rocm_arch()
    except Exception as e:  # noqa: BLE001
        arch = f"unavailable: {e}"
    dev = {"op": "device", "arch": str(arch), "gcn": getattr(props, "gcnArchName", "")}
    lds = getattr(props, "shared_memory_per_multiprocessor", None) or getattr(props, "max_shared_memory_per_multiprocessor", None)
    points.append(kb.value(dev, [float(lds) / 1024], what="LDS per CU (KiB), device property", claimed=160.0,
                           unit="KiB", tolerance_pct=0.1, line=41))
    points.append(kb.value(dev, [float(props.multi_processor_count)], what="compute units", claimed=256.0,
                           unit="count", tolerance_pct=0.1, line=41))
    points.append(kb.value(dev, [float(props.warp_size)], what="wavefront width", claimed=64.0, unit="count",
                           tolerance_pct=0.1, line=41))

    for R, C in SHAPES:
        a = torch.randn(R, C, device="cuda").to(torch.bfloat16)
        outs = {name: torch.empty(R * C, device="cuda", dtype=torch.bfloat16) for name in build.ARMS}
        for name, i in build.ARMS.items():
            mod.launch(i, a, outs[name])
        torch.cuda.synchronize()
        flat, tr = a.flatten(), a.t().contiguous().flatten()
        for name, i in build.ARMS.items():
            assert torch.equal(outs[name], flat if i < 2 else tr), (name, R, C)
        del tr, flat
        arms = {name: (lambda i=i, o=outs[name]: mod.launch(i, a, o)) for name, i in build.ARMS.items()}
        arms["copy, direct 16B (control)"] = lambda o=torch.empty_like(outs[CP_D]): mod.launch(0, a, o)
        t = kb.time_arms(task, arms, rounds=16)
        place = {"op": "bf16 copy/transpose", "rows": R, "cols": C, "mib": R * C * 2 / 2**20}
        orig = (R, C) == (16384, 16384)
        points.append(kb.point(dict(place, kind="copy"), t[CP_D], t[CP_L], labels=(CP_D, CP_L), claim="tie",
                               original=orig, line=53))
        points.append(kb.point(dict(place, kind="transpose"), t[TL], t[T2], labels=(TL, T2), claim="a",
                               original=orig, line=53))
        points.append(kb.point(dict(place, kind="transpose"), t[TL], t[TR], labels=(TL, TR), claim="tie",
                               original=orig, line=53))
        points.append(kb.point(dict(place, kind="copy"), t[CP_D], t["copy, direct 16B (control)"],
                               labels=(CP_D, "copy, direct 16B (control)"), control=True, line=53))
        for name in build.ARMS:
            gbs = [2 * R * C * 2 / (us * 1e-6) / 1e9 for us in t[name]]
            points.append(kb.value(dict(place, arm=name), gbs, what=f"{name}: GB/s moved (read+write)",
                                   unit="GB/s", line=53))
        del a, outs
        torch.cuda.empty_cache()
    return {"points": points, "finding": "see verdict lines"}
