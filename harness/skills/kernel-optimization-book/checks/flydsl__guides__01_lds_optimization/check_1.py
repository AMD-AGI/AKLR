"""flydsl/guides.md, section "lds-optimization", lines 43, 46, 47, 48, 49 (evidence E2, E4, E1).

43: "a stride of 128 bytes is still a heavy conflict on gfx950 ... a `ds_read_b32` runs as two phases of 32 lanes over
    32 banks ..., so all 32 lanes of a phase hit one bank (E2)"
46: "on gfx950 the two offsets of one `ds_read2_b32` or `ds_read2_b64` never conflicted with each other, multiples of 64
    included (E4); look for the conflict across lanes."
47: "pick the padding by computing the bank of each lane ... two phases of 32 lanes (0-31, 32-63), each over 32 banks
    (E2). A whole-dword stride touches 32 / gcd(row_stride_dwords, 32) banks per phase, so an odd dword stride is
    conflict-free ..., and for 2-byte elements +2 elements is conflict-free on 64- and 128-element rows. +1 ... puts lanes
    2k and 2k+1 on one bank (2-way)"
48: (unmarked) "a row stride that is odd in 8-byte (b64) or 16-byte (b128) units keeps every gfx950 read phase on
    distinct banks ... on a 128-element row, +4 for b64 and +8 for b128"
49: "the XOR is VALU ... so swizzle is not free: about 2 VALU instructions per recomputed LDS address (E1)"

E2/E4 kernels (HIP chain microbenchmarks) are in no repository here; the same relations are measured on
ldsbank/lds.hip (inline-asm ds_read_* at per-lane byte offsets from a table, the LDS zero-filled, the read result
folded into the next address). Two modes: 'latency' = one wave, a chain of dependent reads (E2's setting: time per
read); 'throughput' = 1024 blocks x 256 threads (16 waves per CU), 8 independent reads per wait (what a kernel with
many waves sees). Ruler: kbcheck time_arms (kernel time in a CUDA graph), launched through ctypes on torch's stream.
Each arm is compared to the conflict-free reference of the same instruction (consecutive lanes on consecutive
words). E2's cycles: kernel time per read in ns is reported as value points (no clock frequency assumed).
Line 49 (E1 counts VALU in FlyDSL ISA): measured here on the HIP build: static VALU count per address in the loop
(hipcc -S) and time, swizzled column read (addr = row*256 + ((c ^ (row & 15)) << 4)) against the padded one
(row*272 + (c << 4)) against the unswizzled (row*256 + (c << 4)).
"""
import ctypes
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__guides__01_lds_optimization", "page": "flydsl/guides.md", "statements": [43, 46, 47, 48, 49]}
HERE = Path(__file__).resolve().parent
SRC = HERE / "ldsbank" / "lds.hip"
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
ITERS = {"latency": 8000, "throughput": 500}
MODES = {"latency": 0, "throughput": 1}


def L(f):
    return [int(f(l)) for l in range(64)]


# (label, variant, lane byte offsets, xor table, line, reference label, claim vs reference: 'a' = reference faster,
#  'tie' = no conflict, None = statement says nothing)
ARMS = []
def arm(label, variant, offs, line, ref, claim, xms=None):
    ARMS.append((label, variant, offs, xms or [0] * 64, line, ref, claim))

B32REF = "b32 lane stride 1 dword"
arm(B32REF, "ds_read_b32", L(lambda l: 4 * l), None, None, None)
for s in (2, 16, 32, 64):
    arm(f"b32 lane stride {s} dwords", "ds_read_b32", L(lambda l, s=s: 4 * s * l), 43 if s in (32, 64) else 47, B32REF, "a")
for s in (33,):
    arm(f"b32 lane stride {s} dwords", "ds_read_b32", L(lambda l, s=s: 4 * s * l), 47, B32REF, "tie")
arm("b32 dword 2(l%32)+l/32 (no conflict as one 64-lane phase)", "ds_read_b32",
    L(lambda l: 4 * (2 * (l % 32) + l // 32)), 47, B32REF, "a")
arm("b32 dword (l%32)+64(l/32) (2-way as one 64-lane phase)", "ds_read_b32",
    L(lambda l: 4 * ((l % 32) + 64 * (l // 32))), 47, B32REF, "tie")
U16REF = "u16 one dword per lane"
arm(U16REF, "ds_read_u16", L(lambda l: 4 * l), None, None, None)
for w in (64, 128):
    for pad, claim in ((1, "a"), (2, "tie")):
        arm(f"u16 row {w}+{pad} elements, lane r row r", "ds_read_u16", L(lambda l, w=w, p=pad: 2 * l * (w + p)), 47, U16REF, claim)
B64REF = "b64 lane stride 8 B"
arm(B64REF, "ds_read_b64", L(lambda l: 8 * l), None, None, None)
for stride, claim in ((256, "a"), (264, "tie")):
    arm(f"b64 lane stride {stride} B ({stride // 8} units)", "ds_read_b64", L(lambda l, s=stride: s * l), 48, B64REF, claim)
B128REF = "b128 lane stride 16 B"
arm(B128REF, "ds_read_b128", L(lambda l: 16 * l), None, None, None)
for stride, claim in ((48, "tie"), (256, "a"), (272, "tie")):
    arm(f"b128 lane stride {stride} B ({stride // 16} units)", "ds_read_b128", L(lambda l, s=stride: s * l), 48, B128REF, claim)
R2REF = "read2_b32 offset1 1, lane stride 1 dword"
arm(R2REF, "ds_read2_b32_o1", L(lambda l: 4 * l), None, None, None)
for o in (64, 128):
    arm(f"read2_b32 offset1 {o}, lane stride 1 dword", f"ds_read2_b32_o{o}", L(lambda l: 4 * l), 46, R2REF, "tie")
R264REF = "read2_b64 offset1 1, lane stride 8 B"
arm(R264REF, "ds_read2_b64_o1", L(lambda l: 8 * l), None, None, None)
for o in (32,):
    arm(f"read2_b64 offset1 {o}, lane stride 8 B", f"ds_read2_b64_o{o}", L(lambda l: 8 * l), 46, R264REF, "tie")
PADCOL = "b128 column read, row stride 272 B (pad +8 fp16)"
arm(PADCOL, "ds_read_b128_col", L(lambda l: 272 * l), None, None, None)
arm("b128 column read, row stride 256 B, XOR swizzle recomputed per read", "ds_read_b128_col_xor",
    L(lambda l: 256 * l), 49, PADCOL, "a", xms=L(lambda l: l & 15))
arm("b128 column read, row stride 256 B, no swizzle", "ds_read_b128_col", L(lambda l: 256 * l), 49, PADCOL, "a")


def build():
    so = HERE / "ldsbank" / "liblds.so"
    hipcc = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
    if not so.exists() or so.stat().st_mtime < SRC.stat().st_mtime:
        subprocess.run([hipcc, "--offload-arch=gfx950", "-O3", "-shared", "-fPIC", str(SRC), "-o", str(so)], check=True)
    return so


def loop_valu(kernel_mangled: str, asm: str) -> int:
    """VALU instructions in the innermost read loop of one kernel of the -S output."""
    body = asm.split(f"\n{kernel_mangled}:", 1)[1].split("s_endpgm", 1)[0]
    loops = re.split(r"\n\.LBB\d+_\d+:", body)
    loop = [blk for blk in loops if "ds_read_b128" in blk][0].split("s_cbranch_scc1")[0]
    return sum(1 for line in loop.splitlines() if line.strip().startswith("v_"))


def run():
    import torch

    so = build()
    lib = ctypes.CDLL(str(so))
    lib.variant_name.restype = ctypes.c_char_p
    index = {lib.variant_name(v).decode(): v for v in range(lib.n_variants())}
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    out = torch.empty(1024 * 256, dtype=torch.int32, device="cuda")
    points = []

    def launcher(variant, offs, xms, mode):
        o = torch.tensor(offs, dtype=torch.int32, device="cuda")
        x = torch.tensor(xms, dtype=torch.int32, device="cuda")
        v = index[variant]

        def go():
            err = lib.launch(v, MODES[mode], ctypes.c_void_p(o.data_ptr()), ctypes.c_void_p(x.data_ptr()),
                             ctypes.c_void_p(out.data_ptr()), ITERS[mode],
                             ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
            assert err == 0, err
        go._keep = (o, x)
        return go

    for mode in MODES:
        arms = {label: launcher(variant, offs, xms, mode) for label, variant, offs, xms, *_ in ARMS}
        # every arm must leave zeros (the LDS is zero-filled): a wrong address would read garbage or fault
        for label, fn in arms.items():
            out.fill_(7)
            fn()
            torch.cuda.synchronize()
            assert int(out[:64].abs().sum()) == 0, label
        arms["CONTROL " + B32REF] = arms[B32REF]
        times = kb.time_arms(task, arms, rounds=12)  # 29 arms x 2 modes: 16 rounds would not fit 15 minutes
        reads = ITERS[mode] * (8 if mode == "throughput" else 1)
        for label, variant, offs, xms, line, ref, claim in ARMS:
            place = {"op": "lds_read", "instr": variant.split("_o")[0].replace("_col_xor", "").replace("_col", ""),
                     "pattern": label, "mode": mode}
            if ref is None:
                # time per read instruction of the wave (latency) or per CU-wide batch (throughput), ns
                points.append(kb.value(place, [t * 1000.0 / reads for t in times[label]], what="ns per read",
                                       unit="ns", line=None))
                continue
            points.append(kb.point(place, times[ref], times[label], labels=(ref, label), claim=claim,
                                   original=(mode == "latency" and line in (43, 46, 47)), line=line))
        points.append(kb.point({"op": "lds_read", "instr": "ds_read_b32", "pattern": B32REF, "mode": mode},
                               times[B32REF], times["CONTROL " + B32REF], labels=(B32REF, "same arm again"),
                               control=True, line=43))
        # E2's own number: stride 32 dwords 124.01 against stride 1 60.04 cycles (ratio 2.07) in a one-wave chain
        ratios = [b / a for a, b in zip(times[B32REF], times["b32 lane stride 32 dwords"])]
        points.append(kb.value({"op": "lds_read", "instr": "ds_read_b32", "pattern": "stride 32 / stride 1 dwords",
                                "mode": mode}, ratios, what="time ratio stride 32 dwords over stride 1",
                               claimed=124.01 / 60.04 if mode == "latency" else None, unit="ratio", line=43,
                               original=mode == "latency"))

    hipcc = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
    asm_path = HERE / "ldsbank" / "lds.s"
    subprocess.run([hipcc, "--offload-arch=gfx950", "-O3", "--cuda-device-only", "-S", str(SRC), "-o", str(asm_path)],
                   check=True, capture_output=True)
    asm = asm_path.read_text()
    for u in (1, 8):
        pad = loop_valu(f"_Z5benchILi3ELi0ELi{u}ELi1ELi0EEvPKiS1_Piii", asm)
        swz = loop_valu(f"_Z5benchILi3ELi0ELi{u}ELi1ELi1EEvPKiS1_Piii", asm)
        points.append(kb.value({"op": "lds_read", "instr": "ds_read_b128", "pattern": "XOR swizzle minus pad, VALU per address",
                                "mode": "latency" if u == 1 else "throughput"}, [(swz - pad) / u],
                               what="extra VALU per recomputed LDS address (hipcc -O3 ISA)", claimed=2.0, unit="instructions",
                               line=49, original=False))
    return {"points": points, "finding": "see verdict lines"}
