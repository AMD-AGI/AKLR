"""attention/schedule_sync.md section 9 "Moving work into exposed segments", lines 195, 198, 200, 203, 206:
195 "Cover the first uncovered wait of an exposed segment with MFMAs whose operands are already in registers. (E31)
     Handing 8 trailing MFMAs to sit right after a transposed-read burst, ahead of its first wait: +0.8-0.9% raw"
198 "Dose <= the target body's ring depth. (E32) ... one past it 14.4% more, two past 74.3% more."
200 "Place the hand-off right after the reads it covers. (E32) The same 8 MFMAs after the whole next GEMM ... 23.3% more"
203 "Ask who covers the wait left behind. (E32) The same move on a body whose MFMAs were already covering the approach
     to a fence: 1.98% more wave cycles"
206 "Batching reads loses to covering waits. (E31) Grouped reads -1.4% against the covered hand-off."

E31/E32's kernels (FlyDSL gpt-oss D=64 and llama-8b D=128 attention backward of another project) are not on this
machine. The relations are measured on a backward-like HIP loop (handoff/loop.cpp, one wave's step:
GEMM2 = 8 MFMAs on register operands -> burst of DEPTH ds_read_b128 -> GEMM3 = 8 MFMAs fed by a read ring of depth
DEPTH), arms = the last DOSE MFMAs of GEMM2 handed to right after the burst (PLACE 0) or after GEMM3 (PLACE 1), with
FENCE 1 = 4 ds_write_b128 before GEMM2 drained by __syncthreads before the burst. Every arm is bitwise equal.
Launched with hipModuleLaunchKernel on torch's stream, timed with kbcheck's graph ruler.
Axes: waves per SIMD (1 = E31's occupancy 1, 2, 4: other waves hide the latency), ring depth (2, 4, 8), dose (0-8).
"""
import ctypes
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "attention__schedule_sync__09_9_moving_work_into_exposed_segments",
        "page": "attention/schedule_sync.md", "statements": [195, 198, 200, 203, 206]}

HERE = Path(__file__).resolve().parent
CLOCK = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
STEPS = 256
WAVES = (1, 2, 4)  # blocks of 4 waves: 256 blocks on 256 CUs = 1 wave per SIMD


def name(dose, depth, place=0, fence=0):
    return f"ho_d{dose}_p{place}_r{depth}_f{fence}"


def label(n):
    if n.endswith(" copy"):
        return label(n[:-5]) + " (control copy)"
    d, p, r, f = (int(x[1:]) for x in n.split("_")[1:])
    s = f"ring {r}, " + ("no hand-off" if d == 0 else f"{d} GEMM2 MFMAs handed " +
                         ("after the read burst" if p == 0 else "after the whole GEMM3"))
    if r == 8:
        s = s.replace("ring 8", "all 8 reads grouped in the burst")
    return s + (", fence body (LDS writes drained before the burst)" if f else "")


ARMS = [name(0, 2), name(1, 2), name(2, 2), name(4, 2), name(8, 2), name(8, 2, place=1),
        name(0, 4), name(2, 4), name(4, 4), name(8, 4), name(8, 4, place=1),
        name(0, 8), name(8, 8), name(0, 2, fence=1), name(8, 2, fence=1)]
CONTROL = name(8, 2)


def _hip():
    import torch  # noqa: F401
    for line in open("/proc/self/maps"):
        if "libamdhip64.so" in line:
            return ctypes.CDLL(line.split()[-1])
    return ctypes.CDLL("libamdhip64.so")


def run():
    import torch
    points = []
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "src"
        src.mkdir()
        for f in ("loop.cpp", "gen.py"):
            (src / f).write_text((HERE / "handoff" / f).read_text())
        subprocess.run([sys.executable, str(src / "gen.py")], check=True)
        hsaco = Path(tmp) / "loop.hsaco"
        subprocess.run(["hipcc", "-O3", "--offload-arch=gfx950", "--genco", str(src / "loop.cpp"), "-o", str(hsaco)],
                       check=True, capture_output=True)
        torch.zeros(1, device="cuda")
        lib = _hip()
        module = ctypes.c_void_p()
        assert lib.hipModuleLoad(ctypes.byref(module), str(hsaco).encode()) == 0
        funcs = {}
        for n in ARMS:
            f = ctypes.c_void_p()
            assert lib.hipModuleGetFunction(ctypes.byref(f), module, n.encode()) == 0
            funcs[n] = f
        g = torch.Generator().manual_seed(0)
        vals = torch.randint(-2, 3, (1216 * 8,), generator=g).to(torch.bfloat16)
        inp = vals.view(torch.int32).cuda()
        task = kb.Task(kb.schema_text(CLOCK, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))

        def launcher(n, blocks, out):
            in_p, out_p, st = ctypes.c_void_p(inp.data_ptr()), ctypes.c_void_p(out.data_ptr()), ctypes.c_int(STEPS)
            params = (ctypes.c_void_p * 3)(ctypes.addressof(in_p), ctypes.addressof(out_p), ctypes.addressof(st))
            keep = (in_p, out_p, st, params)
            f = funcs[n]

            def call():
                stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
                assert lib.hipModuleLaunchKernel(f, blocks, 1, 1, 256, 1, 1, 0, stream, params, None) == 0
                return keep
            return call

        kb.take_gpu()
        for waves in WAVES:
            blocks = 256 * waves
            outs = {n: torch.zeros(blocks * 256 * 4, device="cuda") for n in ARMS}
            arms = {n: launcher(n, blocks, outs[n]) for n in ARMS}
            with kb.quiet():
                for n in ARMS:
                    arms[n]()
                torch.cuda.synchronize()
            for n in ARMS:  # same MFMAs in the same per-accumulator order: bitwise equal
                ref = outs[name(0, 2, fence=int(n.endswith("f1")))]
                assert torch.equal(outs[n], ref), f"{n} output differs"
            arms[CONTROL + " copy"] = launcher(CONTROL, blocks, torch.zeros(blocks * 256 * 4, device="cuda"))
            names = list(arms)
            t = {}
            for half in (names[:8], names[8:]):
                t.update(kb.time_arms(task, {n: arms[n] for n in half}, rounds=16))
            place = {"op": "attention_bwd_like_loop", "waves_per_simd": waves, "steps": STEPS}

            def pt(a, b, claim, line, **kw):
                pl = dict(place, ring_depth=int(a.split("_r")[1][0]))
                points.append(kb.point(pl, t[a], t[b], labels=(label(a), label(b)), claim=claim, line=line, **kw))

            pt(CONTROL, CONTROL + " copy", None, 195, control=True)
            for r in (2, 4):  # 195: hand-off right after the burst beats no hand-off
                pt(name(8, r), name(0, r), "a", 195)
            pt(name(1, 2), name(0, 2), "a", 195)
            # 198: dose within the ring depth beats a dose past it
            pt(name(2, 2), name(4, 2), "a", 198)
            pt(name(2, 2), name(8, 2), "a", 198)
            pt(name(4, 4), name(8, 4), "a", 198)
            pt(name(2, 4), name(4, 4), None, 198)
            # 200: right after the reads beats after the whole next GEMM
            for r in (2, 4):
                pt(name(8, r), name(8, r, place=1), "a", 200)
            # 203: on a body whose GEMM2 tail covers a fence's drain, the move costs
            pt(name(0, 2, fence=1), name(8, 2, fence=1), "a", 203)
            # 206: covered hand-off on a ring beats grouping all reads (with and without the hand-off)
            pt(name(8, 2), name(8, 8), "a", 206)
            pt(name(8, 2), name(0, 8), "a", 206)
            pt(name(8, 4), name(8, 8), "a", 206)
            pt(name(4, 4), name(0, 8), "a", 206)
            pt(name(8, 8), name(0, 8), "a", 195)  # the hand-off on top of grouped reads
    return {"points": points, "finding": "hand-off of GEMM2's trailing MFMAs into the exposed read burst of a "
                                         "backward-like HIP loop, by dose, ring depth, placement, fence and waves/SIMD"}


if __name__ == "__main__":
    for p in run()["points"]:
        print(p["place"], p.get("labels"), p.get("gap_pct"), p.get("winner"))
