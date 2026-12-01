"""gemm/schedule_and_locality.md section 5 "Hiding an LDS write when registers are nearly full", lines 251-263 (E28):
251 "put independent work ... between a ds_write and the lgkmcnt wait ... When VGPR headroom is small, an insertion
     lengthens a live range and can lose"
255/259/260/261 (E28) occupancy 1, 440/472 VGPR + 256 AGPR: ds_write issued earlier +0.6%, next stage's buffer_loads
     inserted in the gap -2.0%, ds_write moved into the previous MFMA stream -2.6%
263 "below ~15% VGPR headroom, move the write, do not insert work"

E28's kernel (Turbo MXFP4 dgrad GEMM with gelu_backward + dual MXFP4 quant epilogue, a training project) is not on
this machine. The relation is measured on a HIP probe loop (probe/loop.cpp, one wave's step, occupancy 1:
8 MFMAs -> pack -> 8 independent MFMAs -> 4 ds_write_b128 -> __syncthreads -> 4 ds_read_b128 -> 4 MFMAs, plus 8
global 16-B loads of the next step's data), arms = where the 4 ds_writes / the next loads are issued, axis = extra
VGPRs held live across the step (register use 100, 256, 458, ~508 of 512, and 512 + scratch spill).
Every arm is bitwise equal. Launched with hipModuleLaunchKernel on torch's stream, timed with kbcheck's graph ruler.
"""
import ctypes
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__schedule_and_locality__05_5_hiding_an_lds_write_when_registers_are",
        "page": "gemm/schedule_and_locality.md", "statements": [251, 255, 259, 260, 261, 263]}

HERE = Path(__file__).resolve().parent
CLOCK = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
STEPS = 256
PRESS = (0, 160, 224, 256)
DISTS = (1, 2)
NL = 8
LABEL = {0: "ds_write late (right before the wait), loads after the reads",  # loads = the 8 loads of a later step
         1: "ds_write early (as soon as its data is ready, independent MFMAs cover it)",
         2: "ds_write late + the 8 global loads inserted in the gap",
         3: "ds_write inside the previous MFMA stream"}


def name(place, press, dist):
    return f"lw_p{place}_v{press}_l{NL}_d{dist}"


def _hip():
    import torch  # noqa: F401
    for line in open("/proc/self/maps"):
        if "libamdhip64.so" in line:
            return ctypes.CDLL(line.split()[-1])
    return ctypes.CDLL("libamdhip64.so")


def _regs(asm):
    out = {}
    for blk in asm.split("- .agpr_count:")[1:]:
        n = re.search(r"\.name:\s+(\S+)", blk).group(1)
        out[n] = (int(re.search(r"\.vgpr_count:\s+(\d+)", blk).group(1)),
                  int(re.search(r"\.private_segment_fixed_size:\s+(\d+)", blk).group(1)))
    return out


def _count(asm, kernel):  # instructions in the kernel's body
    body = re.split(rf"^{kernel}:.*$", asm, maxsplit=1, flags=re.M)[1].split("s_endpgm", 1)[0]
    return sum(1 for ln in body.splitlines() if ln.startswith("\t") and not ln.lstrip().startswith((".", ";")))


def run():
    import torch
    points = []
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "src"
        src.mkdir()
        for f in ("loop.cpp", "gen.py"):
            (src / f).write_text((HERE / "probe" / f).read_text())
        subprocess.run([sys.executable, str(src / "gen.py")], check=True)
        hsaco, asm = Path(tmp) / "loop.hsaco", Path(tmp) / "loop.s"
        cc = ["hipcc", "-O3", "--offload-arch=gfx950", "--cuda-device-only", str(src / "loop.cpp")]
        subprocess.run(cc + ["--genco", "-o", str(hsaco)], check=True, capture_output=True)
        subprocess.run(cc + ["-S", "-o", str(asm)], check=True, capture_output=True)
        asm_text = asm.read_text()
        regs = _regs(asm_text)
        torch.zeros(1, device="cuda")
        lib = _hip()
        module = ctypes.c_void_p()
        assert lib.hipModuleLoad(ctypes.byref(module), str(hsaco).encode()) == 0
        funcs = {}
        for p in range(4):
            for v in PRESS:
                for d in DISTS:
                    f = ctypes.c_void_p()
                    assert lib.hipModuleGetFunction(ctypes.byref(f), module, name(p, v, d).encode()) == 0
                    funcs[name(p, v, d)] = f
        g = torch.Generator().manual_seed(0)
        inp = torch.randint(-2, 3, (512 * 8,), generator=g).to(torch.bfloat16).view(torch.int32).cuda()
        gl = torch.randint(0, 2**31 - 1, (NL * 262144 * 4,), generator=g, dtype=torch.int32).cuda()
        task = kb.Task(kb.schema_text(CLOCK, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
        blocks = 256

        def launcher(n, out):
            in_p, gl_p, out_p = (ctypes.c_void_p(t.data_ptr()) for t in (inp, gl, out))
            st = ctypes.c_int(STEPS)
            params = (ctypes.c_void_p * 4)(*(ctypes.addressof(x) for x in (in_p, gl_p, out_p, st)))
            keep = (in_p, gl_p, out_p, st, params)
            f = funcs[n]

            def call():
                stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
                assert lib.hipModuleLaunchKernel(f, blocks, 1, 1, 256, 1, 1, 0, stream, params, None) == 0
                return keep
            return call

        kb.take_gpu()
        for v, d in [(v, d) for d in DISTS for v in PRESS]:
            outs = {p: torch.zeros(blocks * 256 * 4, device="cuda") for p in range(4)}
            arms = {LABEL[p]: launcher(name(p, v, d), outs[p]) for p in range(4)}
            with kb.quiet():
                for a in arms.values():
                    a()
                torch.cuda.synchronize()
            for p in range(1, 4):  # same operations on the same values: bitwise equal
                assert torch.equal(outs[p].view(torch.int32), outs[0].view(torch.int32)), f"{name(p, v, d)} differs"
            ctl = LABEL[0] + " (control copy)"
            if v == 224 and d == 2:
                arms[ctl] = launcher(name(0, v, d), torch.zeros(blocks * 256 * 4, device="cuda"))
            t = kb.time_arms(task, arms, rounds=16)
            vg, scratch = regs[name(0, v, d)]
            place = {"op": "lds_write_probe_loop", "waves_per_simd": 1, "steps": STEPS, "extra_live_vgpr": v,
                     "load_distance_steps": d,
                     "regs_used_of_512": vg, "scratch_bytes": scratch}
            isa = {LABEL[p]: [regs[name(p, v, d)][0], regs[name(p, v, d)][1], _count(asm_text, name(p, v, d))] for p in range(4)}

            def pt(pa, pb, claim, line, **kw):
                points.append(kb.point(place, t[LABEL[pa]], t[LABEL[pb]], labels=(LABEL[pa], LABEL[pb]),
                                       claim=claim, line=line, isa_regs_scratch_instr=isa, **kw))
            if v == 224 and d == 2:
                points.append(kb.point(place, t[LABEL[0]], t[ctl], labels=(LABEL[0], ctl), claim=None, line=255,
                                       control=True))
            pt(1, 0, "a", 259)   # the write issued earlier beats the late write
            pt(1, 2, "a", 260)   # ... beats inserting the next loads into the gap
            pt(2, 0, "b", 260)   # inserting loads loses to the plain late write
            pt(1, 3, "a", 261)   # ... beats the write moved into the previous MFMA stream
            pt(3, 0, "b", 261)
    return {"points": points, "finding": "placement of 4 ds_write_b128 against its lgkmcnt wait in an occupancy-1 "
                                         "HIP loop, by live VGPRs held (100 to 512 + spill)"}


if __name__ == "__main__":
    for p in run()["points"]:
        print(p["place"]["extra_live_vgpr"], p.get("labels"), p.get("ratio"), p.get("winner"))
