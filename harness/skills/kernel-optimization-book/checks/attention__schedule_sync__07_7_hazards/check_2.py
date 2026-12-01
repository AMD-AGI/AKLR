"""attention/schedule_sync.md section 7, line 156 (and 159's cost side):
"Reducing it [the clamp anchor] from one per element to one per 4-element vector: 1.1% (dK/dV) to 2.4% (dQ) less
kernel time; one anchor per kv-half read 3.5% less on dQ but reads only one vector of its group ..." (E25)

E25's kernel (a FlyDSL hd64 attention backward of another project) is not on this machine. The relation is measured
on an attention-like loop of our own (clampcost/loop.cpp): per step two QK MFMAs -> clamp anchors -> inline-asm
v_cvt_pk_bf16_f32 packs P -> a PV MFMA; the anchors are one v_min per element (8 a step), one per 4-element vector
(2 a step), or one per pair of vectors (1 a step, the group anchor: unsafe, its stale output is counted). Launched with
hipModuleLaunchKernel on torch's stream and timed with kbcheck's graph ruler. Axes: loop steps (work per wave) and
waves per SIMD (1 vs 8: whether another wave hides the anchor's VALU and wait states).
"""
import ctypes
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "attention__schedule_sync__07_7_hazards", "page": "attention/schedule_sync.md",
        "statements": [156, 159]}

HERE = Path(__file__).resolve().parent
SRC = HERE / "clampcost" / "loop.cpp"
CLOCK = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
NAMES = {"per_element": "v_min anchor per element (8/step)", "per_vector": "v_min anchor per 4-element vector (2/step)",
         "per_pair": "v_min anchor per pair of vectors (1/step, unsafe)"}
# (blocks of 256 threads, steps): 256 blocks = 1 wave per SIMD, 2048 = 8 waves per SIMD
PLACES = [(256, 256), (256, 2048), (2048, 256), (2048, 2048)]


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
        hsaco = Path(tmp) / "loop.hsaco"
        subprocess.run(["hipcc", "-O3", "--offload-arch=gfx950", "--genco", str(SRC), "-o", str(hsaco)], check=True,
                       capture_output=True)
        torch.zeros(1, device="cuda")
        lib = _hip()
        module = ctypes.c_void_p()
        assert lib.hipModuleLoad(ctypes.byref(module), str(hsaco).encode()) == 0
        funcs = {}
        for name in NAMES:
            f = ctypes.c_void_p()
            assert lib.hipModuleGetFunction(ctypes.byref(f), module, name.encode()) == 0
            funcs[name] = f
        g = torch.Generator().manual_seed(0)
        vals = torch.randint(-3, 4, (3 * 64 * 8,), generator=g).to(torch.bfloat16)
        inp = vals.view(torch.int32).cuda()  # 3 x 64 lanes x 4 dwords
        task = kb.Task(kb.schema_text(CLOCK, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))

        def launcher(name, blocks, steps, out):
            in_p, out_p = ctypes.c_void_p(inp.data_ptr()), ctypes.c_void_p(out.data_ptr())
            cap, st = ctypes.c_float(1e30), ctypes.c_int(steps)
            params = (ctypes.c_void_p * 4)(ctypes.addressof(in_p), ctypes.addressof(out_p), ctypes.addressof(cap),
                                           ctypes.addressof(st))
            keep = (in_p, out_p, cap, st, params)
            f = funcs[name]

            def call():
                stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
                assert lib.hipModuleLaunchKernel(f, blocks, 1, 1, 256, 1, 1, 0, stream, params, None) == 0
                return keep
            return call

        kb.take_gpu()
        for blocks, steps in PLACES:
            outs = {n: torch.zeros(blocks * 256 * 4, device="cuda") for n in NAMES}
            arms = {n: launcher(n, blocks, steps, outs[n]) for n in NAMES}
            with kb.quiet():
                for n in NAMES:
                    arms[n]()
                torch.cuda.synchronize()
            same = torch.equal(outs["per_element"], outs["per_vector"])
            stale = int((outs["per_pair"] != outs["per_element"]).sum())
            assert same, "per-vector anchor output differs from per-element"
            arms["per_vector (control copy)"] = launcher("per_vector", blocks, steps,
                                                         torch.zeros(blocks * 256 * 4, device="cuda"))
            t = kb.time_arms(task, arms, rounds=16)
            place = {"op": "attention_like_loop", "waves_per_simd": blocks // 256, "steps": steps}
            points.append(kb.point(place, t["per_vector"], t["per_element"],
                                   labels=(NAMES["per_vector"], NAMES["per_element"]), claim="a", line=156))
            points.append(kb.point(place, t["per_pair"], t["per_vector"],
                                   labels=(NAMES["per_pair"], NAMES["per_vector"]), claim="a", line=159,
                                   stale_outputs_of_per_pair=stale, outputs=blocks * 256 * 4))
            points.append(kb.point(place, t["per_vector"], t["per_vector (control copy)"],
                                   labels=(NAMES["per_vector"], NAMES["per_vector"] + " (copy)"), control=True,
                                   line=156))
            points.append(kb.value(place, [stale / (blocks * 256 * 4)], what="fraction of outputs of the per-pair "
                                   "anchor arm that differ from the per-element arm (stale P)", unit="fraction",
                                   line=159))
    return {"points": points, "finding": "cost of clamp anchors per element vs per vector vs per pair of vectors in "
                                         "an MFMA->clamp->asm pack->MFMA loop"}


if __name__ == "__main__":
    for p in run()["points"]:
        print(p["place"], p.get("labels"), p.get("gap_pct"), p.get("winner"), p.get("median"))
