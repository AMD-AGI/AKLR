"""attention/schedule_sync.md section 7 (Hazards), lines 147, 154, 156, 159.

147: "MFMAs consuming an inline-asm `v_cvt_pk_bf16_f32` (the f32 -> bf16 pack of P) directly got only `s_nop 0`, one
wait state short of the 2 the ISA requires ...; that forward went non-deterministic ... Fix: `sched_barrier(0)` +
`s_nop 1` before those MFMAs, or a compiler-emitted `v_cvt_pk_bf16_f32` (an f32 -> bf16 `fptrunc`). An isolated HIP
probe read stale P at 0 wait states but not at 1 (E52), so that failure also involved the rest of its schedule; still
pad to 2."  (E23, E52)
154: "A clamp can be the hazard carrier. When an inline-asm instruction reads an MFMA result, a compiler-visible VALU op
on that value (a `min(s, 0)` that never fires on real data) is what makes LLVM insert the wait states."
156: "Reducing it from one per element to one per 4-element vector: 1.1% (dK/dV) to 2.4% (dQ) less kernel time ..." (E25)
159: "An anchor must read the exact value it protects. One anchor per group instead of per vector: 0.31-2.53% faster,
16.9-19.7 dB and non-deterministic ..." (E26)

The kernels of E23/E25/E26 (a FlyDSL hd64 attention forward/backward of another project) are not on this machine. The
relations are measured on a HIP probe (probe/probe.cpp): which wait states LLVM places (read from the ISA) and whether
the MFMA / inline asm reads stale registers (outputs compared bit for bit with a compiler-only reference arm, over many
launches and three occupancies). No timing: the statements are about correctness and the ISA; line 156's percentages
are about a kernel that is not here.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "attention__schedule_sync__07_7_hazards", "page": "attention/schedule_sync.md",
        "statements": [147, 154, 156, 159]}

HERE = Path(__file__).resolve().parent
SRC = HERE / "probe" / "probe.cpp"

# arm -> (line, structure label, wait states written by hand in the asm or None, the stale-launch fraction the page
# implies: 1.0 = stale, 0.0 = clean)
ARMS = {
    0: (147, "asm cvt->MFMA in one asm block, 0 wait states, XDL idle", 0, 1.0),
    1: (147, "asm cvt->MFMA in one asm block, s_nop 0 (1 wait state), XDL idle", 1, 0.0),
    2: (147, "asm cvt->MFMA in one asm block, s_nop 1 (2 wait states), XDL idle", 2, 0.0),
    3: (147, "asm cvt->MFMA in one asm block, s_nop 7 (8 wait states), XDL idle", 8, 0.0),
    4: (147, "asm cvt->MFMA in one asm block, 0 wait states, XDL busy", 0, 1.0),
    5: (147, "asm cvt->MFMA in one asm block, s_nop 0 (1 wait state), XDL busy", 1, 0.0),
    6: (147, "asm cvt->MFMA in one asm block, s_nop 1 (2 wait states), XDL busy", 2, 0.0),
    7: (147, "asm cvt->MFMA in one asm block, s_nop 7 (8 wait states), XDL busy", 8, 0.0),
    8: (147, "inline-asm cvt statements, builtin MFMA, straight line", None, 0.0),
    18: (147, "inline-asm cvt statements, builtin MFMA, 4-step dependent loop", None, 0.0),
    20: (147, "inline-asm cvt statements, sched_barrier(0) + s_nop 1, builtin MFMA, 4-step dependent loop", None, 0.0),
    21: (147, "inline-asm cvt statements, sched_barrier(0) + s_nop 1 + sched_barrier(0), builtin MFMA, 4-step dependent loop", None, 0.0),
    19: (147, "compiler fptrunc cvt, builtin MFMA, 4-step dependent loop (reference, control)", None, 0.0),
    9: (147, "compiler fptrunc cvt, builtin MFMA, straight line (reference, control)", None, 0.0),
    10: (154, "builtin MFMA -> inline-asm cvt reads result, no clamp", None, 1.0),
    11: (154, "builtin MFMA -> inline-asm cvt reads result, v_min clamp per element", None, 0.0),
    12: (156, "builtin MFMA -> inline-asm cvt reads result, one v_min clamp per 4-element vector", None, 0.0),
    13: (154, "builtin MFMA -> compiler cvt (reference, control)", None, 0.0),
    14: (159, "2 MFMAs -> inline-asm cvt reads both, one clamp anchor per group (first vector only)", None, 1.0),
    15: (159, "2 MFMAs -> inline-asm cvt reads both, one clamp anchor per vector", None, 0.0),
    16: (159, "2 MFMAs -> inline-asm cvt reads both, clamp per element", None, 0.0),
    17: (159, "2 MFMAs -> compiler cvt (reference, control)", None, 0.0),
}
# (threads per block, blocks): waves per SIMD on 256 CUs x 4 SIMDs
OCCUPANCY = {"1 wave/SIMD": (256, 256), "4 waves/SIMD": (64, 4096), "8 waves/SIMD": (256, 2048)}
LAUNCHES = 60


def build(tmp: Path) -> tuple[Path, str]:
    exe, asm = tmp / "probe", tmp / "probe.s"
    flags = ["-O3", "--offload-arch=gfx950"]
    subprocess.run(["hipcc", *flags, str(SRC), "-o", str(exe)], check=True, capture_output=True)
    subprocess.run(["hipcc", *flags, "--cuda-device-only", "-S", str(SRC), "-o", str(asm)], check=True,
                   capture_output=True)
    return exe, asm.read_text()


def body(asm: str, arm: int) -> list[str]:
    m = re.search(rf"^_Z5probeILi{arm}EEvPKfPKiS1_Pff:[^\n]*\n(.*?)s_endpgm", asm, re.S | re.M)
    return [l.split(";")[0].strip() for l in m.group(1).splitlines()
            if l.strip() and not l.strip().startswith((";", ".")) and l.split(";")[0].strip()]


def regs(text: str) -> set[int]:
    out = set()
    for a, b in re.findall(r"v\[(\d+):(\d+)\]", text):
        out |= set(range(int(a), int(b) + 1))
    for a in re.findall(r"(?<![\w\[])v(\d+)", re.sub(r"v\[\d+:\d+\]", "", text)):
        out.add(int(a))
    return out


def waits(seq: list[str]) -> int:
    """Wait states of the instructions in seq: s_nop N is N+1, any other instruction 1 (as LLVM counts them)."""
    n = 0
    for ins in seq:
        m = re.match(r"s_nop\s+(\d+)", ins)
        n += int(m.group(1)) + 1 if m else 1
    return n


def cvt_to_mfma_waits(ins: list[str]) -> list[int]:
    """For every MFMA, the wait states since the last v_cvt_pk_bf16_f32 that wrote one of its SrcB registers."""
    found = []
    for i, x in enumerate(ins):
        if not x.startswith("v_mfma"):
            continue
        srcb = regs(x.split(",")[2])
        for j in range(i - 1, -1, -1):
            if ins[j].startswith("v_cvt_pk_bf16_f32") and regs(ins[j].split(",")[0]) & srcb:
                found.append(waits(ins[j + 1:i]))
                break
    return found


def mfma_to_read_waits(ins: list[str]) -> list[int]:
    """For every VALU op after the last MFMA(s) that reads a register an MFMA wrote: wait states since that MFMA."""
    found = []
    for i, x in enumerate(ins):
        if not x.startswith("v_mfma"):
            continue
        dst = regs(x.split(",")[0].split(None, 1)[1])
        for j in range(i + 1, len(ins)):
            y = ins[j]
            if y.startswith(("v_mfma", "s_", "global_")):
                continue
            parts = y.split(None, 1)
            if len(parts) < 2:
                continue
            srcs = regs(",".join(parts[1].split(",")[1:]))
            if srcs & dst:
                found.append(waits(ins[i + 1:j]))
                dst -= srcs
            if regs(parts[1].split(",")[0]) & dst:
                dst -= regs(parts[1].split(",")[0])  # overwritten before read
            if not dst:
                break
    return found


def run():
    points = []
    with tempfile.TemporaryDirectory() as tmp:
        exe, asm = build(Path(tmp))
        isa = {}
        for arm in ARMS:
            ins = body(asm, arm)
            isa[arm] = {"cvt_to_mfma": cvt_to_mfma_waits(ins), "mfma_to_read": mfma_to_read_waits(ins),
                        "v_min": sum(x.startswith("v_min") for x in ins)}
        # ISA facts: what LLVM placed
        for arm, claimed in ((8, None), (18, 1), (20, 2), (21, 2), (19, 2), (9, 2)):
            w = isa[arm]["cvt_to_mfma"]
            points.append(kb.value({"op": "hazard_probe", "arm": ARMS[arm][1], "edge": "cvt write -> MFMA SrcB"},
                                   [float(min(w))], what="fewest wait states LLVM left between a v_cvt_pk_bf16_f32 "
                                   f"and the MFMA reading it (all: {w})", claimed=claimed, unit="wait states",
                                   tolerance_pct=0.0, line=147, original=arm == 18))
        for arm in (10, 11, 12, 14, 15, 16):
            w = isa[arm]["mfma_to_read"]
            points.append(kb.value({"op": "hazard_probe", "arm": ARMS[arm][1], "edge": "MFMA write -> VALU/asm read"},
                                   [float(min(w))], what=f"fewest wait states between an MFMA and the first read of "
                                   f"its result (all: {w}; v_min in kernel: {isa[arm]['v_min']})",
                                   claimed=None, unit="wait states", line=ARMS[arm][0]))
        # stale reads, bit for bit against the compiler-only reference
        kb.take_gpu()
        for occ, (tpb, blocks) in OCCUPANCY.items():
            with kb.quiet():
                res = subprocess.run([str(exe), str(LAUNCHES), str(tpb), str(blocks), *map(str, ARMS)],
                                     check=True, capture_output=True, text=True).stdout
            res = json.loads(res)
            for arm, (line, label, ws, expect) in ARMS.items():
                r = res[str(arm)]
                frac = [b / (r["values"] / LAUNCHES) for b in r["per_launch"]]
                points.append(kb.value({"op": "hazard_probe", "arm": label, "occupancy": occ},
                                       [float(b > 0) for b in r["per_launch"]],
                                       what=f"fraction of {LAUNCHES} launches with any stale output",
                                       stale_values=r["stale_values"], values=r["values"],
                                       max_stale_fraction_per_launch=max(frac), claimed=expect if expect else None, unit="fraction",
                                       tolerance_pct=0.0, line=line, original=False,
                                       control=arm in (9, 13, 17, 19)))
    stale = {p["place"]["arm"] for p in points if p["unit"] == "fraction" and p["median"] > 0}
    return {"points": points, "isa": {str(k): v for k, v in isa.items()},
            "finding": "stale reads only at 0 wait states (asm cvt->MFMA), with no clamp, and with one clamp per "
                       f"group of two MFMAs; LLVM leaves 1 wait state after an inline-asm cvt, 2 after its own. "
                       f"Stale arms: {sorted(stale)}"}


if __name__ == "__main__":
    out = run()
    for p in out["points"]:
        print(p["place"], p["median"], p.get("what", "")[:120])
