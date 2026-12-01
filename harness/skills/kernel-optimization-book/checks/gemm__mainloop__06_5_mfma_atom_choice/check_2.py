"""gemm/mainloop.md § 5. MFMA atom choice, l.274 (E18) and l.283: the mechanism E18 proposes. E18 reads the 16x16x32
atom's gain as a clock gain at the 1400 W cap (sclk 1.40 -> 1.667 GHz). Here each arm of check_1's 256x256 8-wave
tile is read alone for a block of AKLR graph readings (kb.time_fn, each reading a 20 ms graph replay) while a CPU
thread samples the card's current gfx clock (mean of the 8 XCDs) and socket power through amdsmi every 2 ms.
Samples are kept only where socket power is above 600 W (the GEMM running, not the flush or the host). The card's
socket power limit was 1400 W, as in E18. Clock and power are reported as kb.value per arm; the times as a point.
"""
import sys; sys.path.insert(0, "/exp")
import statistics
import threading
import time
from pathlib import Path
import kbcheck as kb

META = {"order": "gemm__mainloop__06_5_mfma_atom_choice", "page": "gemm/mainloop.md", "statements": [274, 283]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n6144_k1536/d98f240e6ff6c6bb.json"
HERE = Path(__file__).resolve().parent
T256 = (256, 256, 64, 2, 2, 4)


class Sampler:
    def __init__(self):
        import amdsmi
        amdsmi.amdsmi_init()
        self.smi, self.h = amdsmi, amdsmi.amdsmi_get_processor_handles()[0]
        self.samples, self.on = [], False
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            if self.on:
                m = self.smi.amdsmi_get_gpu_metrics_info(self.h)
                self.samples.append((statistics.fmean(m["current_gfxclks"]), m["current_socket_power"]))
            time.sleep(0.002)

    def block(self, fn):
        self.samples, self.on = [], True
        out = fn()
        self.on = False
        busy = [s for s in self.samples if s[1] > 600]
        return out, [s[0] for s in busy], [s[1] for s in busy]


def run():
    mod = kb.load_dir(HERE / "atom")
    sm = Sampler()
    points = []
    for m, n, k in ((16384, 6144, 2816), (4096, 6144, 2816)):
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        case = task.cases[0]
        call = task.kernel_call(case)
        arms = {"16x16x32": mod.make_run(T256, {"MFMA32": False}), "32x32x16": mod.make_run(T256, {"MFMA32": True})}
        for label, fn in arms.items():
            assert kb.accuracy(task, fn, case)["out"]["snr_db"] > 40
        res = {}
        for rep in range(2):                       # A B B A, so drift in temperature falls on both
            for label in (("16x16x32", "32x32x16") if rep == 0 else ("32x32x16", "16x16x32")):
                t, clk, pw = sm.block(lambda fn=arms[label]: kb.time_fn(task, lambda: fn(**call), readings=8))
                r = res.setdefault(label, ([], [], []))
                r[0].extend(t); r[1].extend(clk); r[2].extend(pw)
        place = {"op": "gemm", "m": m, "n": n, "k": k, "tile": "256x256x64 8 waves 2 stages"}
        for label, (t, clk, pw) in res.items():
            points.append(kb.value({**place, "atom": label}, clk, what=f"gfx clock MHz, {label} bf16 atom", unit="MHz"))
            points.append(kb.value({**place, "atom": label}, pw, what=f"socket power W, {label} bf16 atom", unit="W"))
        points.append(kb.point(place, res["16x16x32"][0], res["32x32x16"][0],
                               labels=("16x16x32 bf16 atom, 256x256 8 waves (blocks)", "32x32x16 bf16 atom, 256x256 8 waves (blocks)"),
                               claim="a", original=(m == 4096)))
    clk = {f'{p["place"]["m"]}/{p["place"]["atom"]}': round(p["median"]) for p in points if p["kind"] == "value" and "clock" in p["what"]}
    return {"points": points, "finding": f"median gfx clock MHz under load per m/atom: {clk}"}


if __name__ == "__main__":
    r = run()
    for p in r["points"]:
        print(kb.place_text(p["place"]), p.get("what") or p["labels"], round(p.get("median") or p["ratio"], 3), len(p.get("measured") or p["a_us"]))
    print(r["finding"])
