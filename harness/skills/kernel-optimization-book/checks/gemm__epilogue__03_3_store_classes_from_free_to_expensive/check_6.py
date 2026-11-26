"""gemm/epilogue.md section 3, instruction-level rules for cross-lane stores.

Line 149: "A permlane16_swap / permlane32_swap needs its wait states before it, not after. A VALU write to its VDST needs
2 before the swap (CDNA4 ISA Table 11); (E51) on MI355X a write to its SRC0, which the table does not list, needed a
wait too (a quarter of the words wrong without), while a VALU or a store could read the result at once."
Line 154: "Use the llvm.amdgcn.permlane16.swap / permlane32.swap intrinsics, not inline asm ...: the hazard recognizer
cannot see asm, and (E51) in compiled HIP put no s_nop before asm swaps. (E17) Switching to the intrinsic cut s_nop
from 412 to 174 in a fused bias + GELU epilogue."
Line 159: "Issue all swaps first, then all stores. (E18) Only the two changes together, dropping the hard-coded s_nop
and the two-phase order, took the count from 80 to 0."

E51's own test is rebuilt here in HIP (hip_hazard/permlane.hip, compiled with this stack's hipcc for gfx950):
- one asm block `v_cvt_pk_bf16_f32` -> `v_permlane16_swap_b32` with 0 / 2 / 5 wait states, the cvt writing SRC0 or
  VDST; and a swap whose result a `v_mov_b32` reads with no wait. Every output word is compared with the 5-wait
  kernel's, at 1 and 8 workgroups (of 256 threads) per CU, 5 launches each; the value is the fraction of words wrong.
- compiled HIP: the compiler's cvt, then an asm swap or the intrinsic (`__builtin_amdgcn_permlane16_swap`): s_nop count
  from the ISA and words wrong.
- issue order: 8 packed pairs per lane, (cvt, swap, store) interleaved in source or all swaps first, with and without a
  hard-coded `s_nop 1` before each swap, intrinsic or asm swap: s_nop count in the ISA and words wrong.
E17 (Flux A6W4 FlyDSL kernel) and E18 (Primus-Turbo MXFP4 kernel) are not on this machine; the counts here are of
the same relations in compiled HIP. Correctness launches only: no timing, so no kbcheck timing ruler is involved.
"""
import sys; sys.path.insert(0, "/exp")
import ctypes
import os
import subprocess
import tempfile
import kbcheck as kb
import torch

META = {"order": "gemm__epilogue__03_3_store_classes_from_free_to_expensive", "page": "gemm/epilogue.md",
        "statements": [149, 154, 159]}
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "hip_hazard", "permlane.hip")
NP = 8


def build(tmp):
    hsaco = os.path.join(tmp, "permlane.hsaco")
    asm = os.path.join(tmp, "permlane.s")
    for extra, out in ((["--genco"], hsaco), (["-S", "--cuda-device-only"], asm)):
        subprocess.run(["hipcc", "--offload-arch=gfx950", "-O3", *extra, "-o", out, SRC], check=True,
                       capture_output=True)
    return hsaco, open(asm).read()


def body(asm, name):
    out, on = [], False
    for line in asm.splitlines():
        if line.startswith(name + ":"):
            on = True
        elif on and line.strip().startswith("s_endpgm"):
            break
        elif on and line.startswith("\t") and not line.strip().startswith((";", ".")):
            out.append(line.strip())
    return out


class Module:
    def __init__(self, hsaco):
        torch.zeros(1, device="cuda")
        path = next(line.split()[-1] for line in open("/proc/self/maps") if "libamdhip64.so" in line)
        self.lib = ctypes.CDLL(path)
        self.mod = ctypes.c_void_p()
        data = open(hsaco, "rb").read()
        self.buf = ctypes.create_string_buffer(data, len(data))
        assert self.lib.hipModuleLoadData(ctypes.byref(self.mod), self.buf) == 0

    def launch(self, name, grid, block, *tensors):
        fn = ctypes.c_void_p()
        assert self.lib.hipModuleGetFunction(ctypes.byref(fn), self.mod, name.encode()) == 0, name
        args = [ctypes.c_void_p(t.data_ptr()) for t in tensors]
        arr = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in args])
        torch.cuda.synchronize()
        assert self.lib.hipModuleLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, None, arr, None) == 0, name
        torch.cuda.synchronize()


def wrong_fraction(mod, name, ref_name, per_lane, wg_per_cu, launches=5):
    fracs = []
    for seed in range(launches):
        grid, block = 256 * wg_per_cu, 256
        n = grid * block
        g = torch.Generator(device="cuda").manual_seed(seed)
        a = torch.randn(n * 2 * per_lane, device="cuda", generator=g)
        b = torch.randn(n * 2 * per_lane, device="cuda", generator=g)
        c = torch.randint(0, 2**31 - 1, (n,), device="cuda", dtype=torch.int32, generator=g)
        o = torch.full((n * 2 * per_lane,), -1, device="cuda", dtype=torch.int32)
        r = torch.full_like(o, -2)
        mod.launch(name, grid, block, a, b, c, o)
        mod.launch(ref_name, grid, block, a, b, c, r)
        fracs.append((o != r).double().mean().item())
    return fracs


def run():
    kb.take_gpu()
    points = []
    with tempfile.TemporaryDirectory() as tmp:
        hsaco, asm = build(tmp)
        mod = Module(hsaco)
        # line 149: wait states before the swap, SRC0 or VDST written by the cvt
        for written, claim in (("src0", 0.25), ("vdst", 0.25)):
            for waits, kname in ((0, f"{written}_nowait"), (2, f"{written}_wait2")):
                for occ in (1, 8):
                    fr = wrong_fraction(mod, kname, f"{written}_wait5", 1, occ)
                    points.append(kb.value({"op": "v_cvt_pk_bf16_f32 -> v_permlane16_swap_b32 (one asm block)",
                                            "written": written.upper(), "wait_states": waits, "wg_per_cu": occ},
                                           fr, what="fraction of words wrong", unit="",
                                           claimed=claim if waits == 0 else None, tolerance_pct=50.0,
                                           original=True, line=149))
        for occ in (1, 8):
            fr = wrong_fraction(mod, "read_after_nowait", "src0_wait5", 1, occ)
            points.append(kb.value({"op": "v_permlane16_swap_b32 -> v_mov_b32 reads its results",
                                    "wait_states_after": 0, "wg_per_cu": occ},
                                   fr, what="fraction of words wrong", unit="", original=True, line=149))
        # line 154: compiled HIP, asm swap against the intrinsic
        for kname, what in (("hip_asm_swap", "asm swap, cvt writes SRC0"), ("hip_asm_swap_vdst", "asm swap, cvt writes VDST"),
                            ("hip_intrinsic", "intrinsic, cvt writes SRC0"), ("hip_intrinsic_vdst", "intrinsic, cvt writes VDST"),
                            ("order_inter_asm", "asm swaps, 8 pairs"), ("order_inter", "intrinsic, 8 pairs")):
            lines = body(asm, kname)
            nops = sum(1 for x in lines if x.startswith("s_nop"))
            place = {"op": "compiled HIP cvt_pk + permlane16_swap", "swap": what}
            points.append(kb.value(dict(place), [float(nops)], what="s_nop in ISA", unit="", line=154))
            per_lane = NP if kname.startswith("order") else 1
            ref = "order_phase_nop" if per_lane == NP else ("src0_wait5" if "vdst" not in kname else "vdst_wait5")
            fr = wrong_fraction(mod, kname, ref, per_lane, 8)
            points.append(kb.value(dict(place), fr, what="fraction of words wrong", unit="", line=154))
        # line 159: issue order x hard-coded s_nop
        for kname, order, nop in (("order_inter_nop", "interleaved", "hard-coded s_nop 1"),
                                  ("order_phase_nop", "all swaps first", "hard-coded s_nop 1"),
                                  ("order_inter", "interleaved", "none"),
                                  ("order_phase", "all swaps first", "none"),
                                  ("order_inter_asm", "interleaved (asm swap)", "none"),
                                  ("order_phase_asm", "all swaps first (asm swap)", "none")):
            lines = body(asm, kname)
            nops = sum(1 for x in lines if x.startswith("s_nop"))
            place = {"op": "compiled HIP 8 x (cvt_pk, permlane16_swap, store)", "source_order": order, "nop": nop}
            points.append(kb.value(dict(place), [float(nops)], what="s_nop in ISA", unit="", line=159))
    return {"points": points, "finding": "permlane16_swap hazards and s_nop counts on gfx950 with this hipcc"}
