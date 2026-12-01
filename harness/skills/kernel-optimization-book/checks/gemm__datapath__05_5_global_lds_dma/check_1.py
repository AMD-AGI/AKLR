"""gemm/datapath.md section 5 "Global -> LDS DMA", lines 174, 186, 190 (evidence E7, E8, E9 on line 174).

  174: "The MUBUF immediate `offset` is 12 bits. `llvm-mc` encodes `offset:4096` as `offset:0` without an error ...
        On gfx950 the LDS-DMA immediate applies to the LDS destination as well as the memory address, which lets a
        wave-major fill share one M0 write across steps. Turning it off cost one MXFP4 dense GEMM 0.77% ... on an
        MXFP8 grouped GEMM and on an A6W4 GEMM the wave-major fill read within noise. ... price it per kernel."
  186: "One 16 B DMA per lane: each wave writes 1 KiB per step."
  190: "... consecutive steps are 1 KiB apart and ride the 12-bit immediate ... The immediate applies to the memory
        address too, so pre-subtract it from the global voffset ..."

The Primus-Turbo MXFP4 / MXFP8 / A6W4 GEMMs of E7-E9 are not on this machine. Measured here instead:
  (1) the assembler fact: llvm-mc encodings of offset:4095/4096/8192 (subprocess, no GPU);
  (2) placement on the GPU (lds_dma.hip imm_probe): one wave, M0 = 0, voffset = lane*16, immediate 0/1024/2048,
      source = arange; where lane 0's 16 B land in LDS and which source element they hold; bytes per wave per DMA;
  (3) the cost relation itself on a DMA stream (lds_dma.hip stream): 4 waves/CU, wave-major 4 KiB windows, arm
      "M0 per step" (s_add_u32 m0 + own voffset VGPR before each DMA, immediate off) vs "one M0 per 4 steps,
      immediate 0..3072" (the wave-major fill of line 190), at HBM-bound (1 GiB) and L2-resident (2 MiB wrap)
      streams, with 0 or 8 bf16 MFMAs per 4-step group standing in for GEMM math. Graph timer, cache flushed.
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb
import torch

from hipmod import Module

META = {"order": "gemm__datapath__05_5_global_lds_dma", "page": "gemm/datapath.md", "statements": [174, 186, 190]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
MC = "/opt/rocm/llvm/bin/llvm-mc"
BLOCKS = 256


def encoded_offset(off):
    line = f"buffer_load_dwordx4 v1, s[4:7], 0 offen offset:{off} lds\n"
    r = subprocess.run([MC, "-arch=amdgcn", "-mcpu=gfx950", "-show-encoding"], input=line, capture_output=True,
                       text=True)
    enc = r.stdout.split("encoding: [")[1].split("]")[0].split(",")
    word = int(enc[0], 16) | int(enc[1], 16) << 8
    return word & 0xFFF, ("error" in r.stderr.lower())


def assembler(points):
    for off in (4095, 4096, 8192):
        field, err = encoded_offset(off)
        lost = off - field                       # the statement: bits above 11 are dropped without an error
        points.append(kb.value({"op": "llvm-mc", "arch": "gfx950", "offset_written": off}, [float(lost)],
                               what=f"bytes of offset:{off} the encoding drops (field {field}; error reported: {err})",
                               claimed=float(off & ~0xFFF) or None, unit="B", line=174))


def placement(points):
    src = torch.arange(1 << 18, dtype=torch.int32, device="cuda")
    out = torch.zeros(2048, dtype=torch.int32, device="cuda")
    for off in (0, 1024, 2048):
        mod = Module(HERE / "lds_dma.hip", defines=(f"OFF={off}",))
        with kb.card():
            mod.launcher("imm_probe", 1, 64, src, out)()
            torch.cuda.synchronize()
        o = out.cpu()
        written = (o != -1).nonzero().flatten()
        first = int(written[0])
        place = {"op": "lds_dma_probe", "arch": "gfx950", "imm": off}
        points.append(kb.value(place, [float(first * 4)], what="LDS byte where lane 0's data landed (M0 = 0)",
                               claimed=float(off) or None, unit="B", line=174))
        points.append(kb.value(place, [float(int(o[first]) * 4)],
                               what="global byte offset lane 0 read (voffset 0): immediate added to memory address",
                               claimed=float(off) or None, unit="B", line=190))
        points.append(kb.value(place, [float(len(written) * 4)], what="bytes one wave's DMA wrote to LDS",
                               claimed=1024.0, unit="B", line=186))


def run():
    points = []
    assembler(points)
    placement(points)

    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    groups = 256                                  # 256 blocks x 4 waves x 256 groups x 4 KiB = 1 GiB
    src = torch.randint(0, 255, (BLOCKS * 4 * groups * 4096 + 8192,), dtype=torch.uint8, device="cuda")
    arms, outs, places = {}, {}, []
    for nm in (0, 8, 32, 64):
        mods = {imm: Module(HERE / "lds_dma.hip", defines=(f"IMM={imm}", f"NMFMA={nm}")) for imm in (0, 1)}
        for data, mask in (("hbm_1GiB", -1), ("l2_2MiB", (2 << 20) - 1)):
            key = (nm, data)
            places.append(key)
            for imm in (0, 1):
                outs[key + (imm,)] = torch.zeros(BLOCKS * 256, device="cuda")
                arms[key + (imm,)] = mods[imm].launcher("stream", BLOCKS, 256, src, outs[key + (imm,)], groups, mask)
    with kb.card():
        for k, f in arms.items():
            f()
        torch.cuda.synchronize()
    for key in places:
        assert torch.equal(outs[key + (0,)], outs[key + (1,)]), f"arms disagree on LDS contents at {key}"
    names = {0: "M0 per step (s_add m0 + voffset per DMA)", 1: "one M0 per 4 steps, 12-bit immediate"}
    timed = {f"{names[imm]} | mfma{nm} {data}": f for (nm, data, imm), f in arms.items()}
    ctrl = f"{names[1]} | mfma0 hbm_1GiB"
    timed[ctrl + " (copy)"] = arms[(0, "hbm_1GiB", 1)]
    t = kb.time_arms(task, timed, rounds=16)
    for nm, data in places:
        a, b = t[f"{names[1]} | mfma{nm} {data}"], t[f"{names[0]} | mfma{nm} {data}"]
        place = {"op": "lds_dma_stream", "arch": "gfx950", "waves_per_cu": 4, "data": data,
                 "mfma_per_4_steps": nm}
        points.append(kb.point(place, a, b, labels=(names[1], names[0]), claim="a", line=174, original=False,
                               what="wave-major fill: immediate steps vs an M0 write per DMA"))
    points.append(kb.point({"op": "lds_dma_stream", "arch": "gfx950", "waves_per_cu": 4, "data": "hbm_1GiB",
                            "mfma_per_4_steps": 0}, t[ctrl], t[ctrl + " (copy)"], labels=(ctrl, ctrl + " (copy)"),
                           control=True, line=174))
    return {"points": points,
            "finding": "llvm-mc offset truncation, LDS-DMA immediate placement on gfx950, and the M0-per-step cost "
                       "on a DMA stream"}
