"""Book flydsl/attention.md, schedule_sync §8 Waits and barriers, line 196 (E2):
"`gpu.barrier()` lowers (MLIR `convert-gpu-to-rocdl`) to `fence syncscope("workgroup") release`, `s_barrier`,
`fence syncscope("workgroup") acquire`. On gfx950 that is `s_waitcnt lgkmcnt(0)` then `s_barrier`, with no `vmcnt`
wait for ordinary global loads in flight; with an LDS DMA in flight (`buffer_load_* ... lds`, from
`rocdl.raw_ptr_buffer_load_lds` or `BufferCopyLDS128b`) it also waits `vmcnt(0)` before the `s_barrier`.
`rocdl.s_barrier()` is the bare instruction with no wait; FlyDSL's gfx950 forward uses it ... After an LDS DMA,
`s_waitcnt lgkmcnt(0)` + `rocdl.s_barrier()` let other waves read the LDS before the DMA landed, in every launch:
wait `vmcnt` first."

Test kernel race_kernel.py (one 16 B-per-lane intrinsic LDS DMA per wave, then the sync under test, then every wave
reads the next wave's slice; see its docstring). Two kinds of points:
  * ISA (isa_probe.py, fresh process per build): which s_waitcnt the final ISA puts before the post-DMA s_barrier
    (value 1 = present, 0 = absent).
  * Race: per launch, the number of words of `out` that are not the DMA'd source word (sentinel = read before the
    DMA landed), 20 launches per arm and place. Places: waves 4 and 8, 256 and 4096 workgroups, source cold (a
    512 MiB buffer written before each launch, so the DMA reads HBM) and warm (same source relaunched, from L2/MALL).
Control: the lgkm_bare arm run a second time at one place under another label.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
META = {"order": "flydsl__attention__15_schedule_sync_8_waits_and_barriers", "page": "flydsl/attention.md",
        "statements": [196]}
LINE = 196
LAUNCHES = 20
ARMS = {"gpu_barrier": "gpu.barrier()",
        "lgkm_bare": "rocdl.s_waitcnt(lgkmcnt=0) + rocdl.s_barrier()",
        "vm_lgkm_bare": "rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0) + rocdl.s_barrier()"}


def isa(sync, vgpr, waves, asm=False):
    out = subprocess.run([sys.executable, str(HERE / "isa_probe.py"), sync, "1" if vgpr else "0", str(waves),
                          "1" if asm else "0"],
                         capture_output=True, text=True, timeout=600)
    line = [l for l in out.stdout.splitlines() if l.startswith("ISA ")]
    assert line, out.stderr[-2000:]
    return json.loads(line[0][4:])


def run():
    import torch
    import race_kernel as rk

    kb.take_gpu()
    points = []
    # ---- ISA of the barrier after the DMA (or after the VGPR load) ----
    for sync, vgpr, asm in (("gpu_barrier", False, False), ("gpu_barrier", True, False), ("lgkm_bare", False, False),
                            ("vm_lgkm_bare", False, False), ("gpu_barrier", False, True)):
        info = isa(sync, vgpr, 4, asm)
        last = info["barriers"][-1]
        waits = " ".join(last["waits_before"])
        place = {"op": "lds_dma_sync", "probe": "final ISA", "sync": ARMS[sync],
                 "in_flight": "ordinary buffer_load_dwordx4 to VGPRs" if vgpr else
                 "16 B/lane LDS DMA (inline asm)" if asm else "16 B/lane LDS DMA (intrinsic)"}
        points.append(kb.value(place, [1.0 if "vmcnt(0)" in waits else 0.0], unit="flag", line=LINE,
                               what=f"vmcnt(0) before the s_barrier (waits seen: '{waits}')",
                               claimed=None, original=not asm))
        # the first barrier of every build follows a ds_write with no DMA in flight
        first = " ".join(info["barriers"][0]["waits_before"])
        if sync == "gpu_barrier" and not vgpr and not asm:
            points.append(kb.value({"op": "lds_dma_sync", "probe": "final ISA", "sync": ARMS[sync],
                                    "in_flight": "ds_write_b128 only"},
                                   [1.0 if "lgkmcnt(0)" in first and "vmcnt" not in first else 0.0], unit="flag",
                                   what=f"lgkmcnt(0) and no vmcnt before the s_barrier (waits seen: '{first}')",
                                   line=LINE, original=True))
    # ---- race counts ----
    flush = torch.empty(512 << 20, dtype=torch.uint8, device="cuda")
    for waves in (4, 8):
        for blocks in (256, 4096):
            n = blocks * waves * 256
            g = torch.Generator(device="cuda").manual_seed(waves * 10000 + blocks)
            src = torch.randint(0, 2 ** 30, (n,), dtype=torch.int32, device="cuda", generator=g)
            out = torch.empty_like(src)
            exp = rk.expected(src, waves, blocks)
            for cache in ("cold", "warm"):
                for sync in list(ARMS) + (["lgkm_bare#again"] if (waves, blocks, cache) == (4, 256, "cold") else []):
                    fn = rk.build(sync.split("#")[0], waves, blocks)
                    wrong = []
                    with kb.quiet():
                        for _ in range(LAUNCHES):
                            out.fill_(0)
                            if cache == "cold":
                                flush.fill_(1)
                            else:
                                fn(out, src)
                            fn(out, src)
                            torch.cuda.synchronize()
                            wrong.append(float((out != exp).sum()))
                    place = {"op": "lds_dma_sync", "waves": waves, "blocks": blocks, "src": cache,
                             "dma": "16 B/lane raw_ptr_buffer_load_lds", "sync": ARMS[sync.split("#")[0]]}
                    hit = sum(w > 0 for w in wrong)
                    points.append(kb.value(place, wrong, unit="words", line=LINE,
                                           what=f"wrong words per launch of {n} ({hit}/{LAUNCHES} launches wrong)"
                                           + (" [control: same arm again]" if "#" in sync else ""),
                                           control="#" in sync,
                                           original=(waves == 4 and cache == "cold")))
    # ordinary VGPR load in flight behind gpu.barrier(): result must be right (the load's own wait is at its use)
    for blocks in (256, 4096):
        n = blocks * 4 * 256
        src = torch.randint(0, 2 ** 30, (n,), dtype=torch.int32, device="cuda")
        out = torch.empty_like(src)
        fn = rk.build("gpu_barrier", 4, blocks, True)
        wrong = []
        with kb.quiet():
            for _ in range(LAUNCHES):
                flush.fill_(1)
                fn(out, src)
                torch.cuda.synchronize()
                wrong.append(float((out != rk.expected(src, 4, blocks, True)).sum()))
        points.append(kb.value({"op": "lds_dma_sync", "waves": 4, "blocks": blocks, "src": "cold",
                                "dma": "none: ordinary buffer_load_dwordx4 to VGPRs", "sync": ARMS["gpu_barrier"]},
                               wrong, unit="words", line=LINE, what=f"wrong words per launch of {n}"))
    # the same DMA issued as inline asm (the compiler does not see it) behind gpu.barrier()
    for blocks in (256, 4096):
        n = blocks * 4 * 256
        src = torch.randint(0, 2 ** 30, (n,), dtype=torch.int32, device="cuda")
        out = torch.empty_like(src)
        fn = rk.build("gpu_barrier", 4, blocks, False, True)
        wrong = []
        with kb.quiet():
            for _ in range(LAUNCHES):
                out.fill_(0)
                flush.fill_(1)
                fn(out, src)
                torch.cuda.synchronize()
                wrong.append(float((out != rk.expected(src, 4, blocks)).sum()))
        hit = sum(w > 0 for w in wrong)
        points.append(kb.value({"op": "lds_dma_sync", "waves": 4, "blocks": blocks, "src": "cold",
                                "dma": "16 B/lane buffer_load_dwordx4 ... lds as inline asm", "sync": ARMS["gpu_barrier"]},
                               wrong, unit="words", line=LINE,
                               what=f"wrong words per launch of {n} ({hit}/{LAUNCHES} launches wrong)"))
    return {"points": points, "finding": "see verdict lines: ISA waits before the post-DMA barrier per sync, and wrong "
            "words per launch behind each sync"}
