"""gemm/attribution.md section 4, "At the power cap, price in watts, not instructions".

line 100 (E12): "Build an all-removed arm and sample the clock under sustained load. With every load, LDS read,
  barrier and scale operand removed, wall time fell 25.7%, but cycles fell only 11.2%: the clock rose from 1702 to
  2034 MHz. The kernel was energy-bound, not issue-bound."
line 109 (E16, E17): "Cycles convert to wall at a shape-dependent rate."
line 112 (unmarked): "Read the clock to classify a win. If wall time and clock improved together, the change saved
  energy; if wall time moved and the clock did not, the change moved cycles at constant energy per cycle ...;
  below the power cap every change reads this way."

The kernels of the evidence (A6W4 training forward GEMM, gpt-oss MXFP8 grouped GEMM) are on no repository here.
The general relation is measured on a bf16 FlyDSL GEMM that is here (/shared/ab_kernels/p3A, N 3072, K 1024,
copied beside this check) with an arm that changes energy and not instructions: the same kernel, the same launch,
on inputs set to zero (zero operands toggle no bits in the MFMA datapath). If the card is at its power cap, the
zero arm must clock higher and run faster at about constant cycles; if it is not at the cap, the two arms must tie.

Two rulers:
- kbcheck's (one call replayed in a CUDA graph for 20 ms, cache flushed before each call): kb.point per m.
- a sustained ruler built here, because the statements are about one: a CUDA graph of back-to-back calls (no
  flush) replayed for BLOCK_S seconds per arm inside one kb.quiet() block, arms in the order a b b a; the first
  WARM_S seconds of a block are dropped; replay time from torch.cuda.Event around each replay (this ruler only),
  the GFX clock as the mean of the 8 XCDs' current_gfxclks and the socket power from amdsmi every 20 ms. Readings
  of a block are means over 1 s bins; bins of the two blocks of an arm are paired by index with the other arm.
  cycles per call = wall per call x mean clock.
"""
import os
import sys
import threading
import time

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__attribution__04_4_at_the_power_cap_price_in_watts_not_in", "page": "gemm/attribution.md",
        "statements": [100, 103, 109, 112]}

HERE = os.path.dirname(os.path.abspath(__file__))
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
N, K = 3072, 1024
BLOCK_S, WARM_S = 11.0, 4.0


class Sampler:
    def __init__(self):
        import amdsmi
        self.smi = amdsmi
        amdsmi.amdsmi_init()
        self.h = amdsmi.amdsmi_get_processor_handles()[0]
        self.samples = []
        self.on = False

    def _loop(self):
        while self.on:
            m = self.smi.amdsmi_get_gpu_metrics_info(self.h)
            clks = [c for c in m["current_gfxclks"] if isinstance(c, int)]
            self.samples.append((time.time(), sum(clks) / len(clks), m["current_socket_power"]))
            time.sleep(0.02)

    def start(self):
        self.samples, self.on = [], True
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()

    def stop(self):
        self.on = False
        self.t.join()
        return self.samples


def sustained_block(graph, calls, sampler, torch):
    """Replay `graph` (of `calls` back-to-back calls) for BLOCK_S s; per 1 s bin after WARM_S: (us per call, MHz, W)."""
    events = []
    sampler.start()
    t0 = time.time()
    while time.time() - t0 < BLOCK_S:
        batch = []
        for _ in range(20):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record(); graph.replay(); e.record()
            batch.append((s, e))
        batch[-1][1].synchronize()
        now = time.time()
        events.extend((now, s.elapsed_time(e)) for s, e in batch)
    samples = sampler.stop()
    bins = []
    for b in range(int(WARM_S), int(BLOCK_S)):
        lo, hi = t0 + b, t0 + b + 1
        ms = [x for t, x in events if lo <= t < hi]
        cl = [c for t, c, p in samples if lo <= t < hi]
        pw = [p for t, c, p in samples if lo <= t < hi]
        if ms and cl:
            bins.append((1000.0 * sum(ms) / len(ms) / calls, sum(cl) / len(cl), sum(pw) / len(pw)))
    return bins


REMOVED = {"no A/B DMA": "p3A_nodma", "no K-loop waitcnt+barrier": "p3A_nobar",
           "no DMA, no waitcnt+barrier": "p3A_nodma_nobar"}


def run():
    import torch
    points = []
    task = kb.Task(kb.schema_text(GEMM, axes={"n": N, "k": K}, workloads=[{"m": 512}, {"m": 2048}, {"m": 16384}]))
    kern = kb.load_dir(os.path.join(HERE, "p3A"))
    removed = {label: kb.load_dir(os.path.join(HERE, d)) for label, d in REMOVED.items()}
    notes = []
    sampler = Sampler()
    for case in task.cases:
        m = int(kb._case_axes(case)["m"])
        acc = kb.accuracy(task, kern.run, case)["out"]
        assert acc["snr_db"] > 40, (case, acc)
        rnd = task.kernel_call(case)
        zero = dict(rnd)
        zero["a"], zero["b"] = rnd["a"].clone().zero_(), rnd["b"].clone().zero_()
        zero["out"] = torch.empty_like(rnd["out"])
        calls_of = {"full kernel, random inputs": (kern.run, rnd), "full kernel, zero inputs": (kern.run, zero)}
        if m != 512:
            for label, k_ in removed.items():
                call = dict(rnd); call["out"] = torch.empty_like(rnd["out"])
                calls_of[label + ", random inputs"] = (k_.run, call)
        arms = {label: (lambda f=f, c=c: f(**c)) for label, (f, c) in calls_of.items()}
        arms["full kernel, random inputs (again)"] = arms["full kernel, random inputs"]
        t = {k: kb._at_case(v, case) for k, v in kb.time_arms(task, arms).items()}
        place = {"op": "gemm", "n": N, "k": K, "m": m, "ruler": "kbcheck graph, flushed, single call"}
        base = "full kernel, random inputs"
        points.append(kb.point(place, t["full kernel, zero inputs"], t[base],
                               labels=("full kernel, zero inputs", base), claim="a", line=112, original=False))
        points.append(kb.point(place, t[base + " (again)"], t[base], labels=(base + " (again)", base),
                               control=True, line=112))
        for label in calls_of:
            if label not in (base, "full kernel, zero inputs"):
                points.append(kb.point(place, t[label], t[base], labels=(label, base), claim="a", line=103))
        # the sustained ruler
        calls = int(min(800, 64 * 16384 / m))  # a replay of ~5 ms
        graphs = {}
        for label, (f, c) in calls_of.items():
            for _ in range(3):
                f(**c)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(calls):
                    f(**c)
            graphs[label] = g
        for label, k_ in removed.items():
            if label + ", random inputs" in calls_of:
                o = calls_of[label + ", random inputs"][1]["out"]
                notes.append(f"m={m} {label}: output mean |x| {float(o.float().abs().mean()):.3g} "
                             f"(full kernel {float(rnd['out'].float().abs().mean()):.3g})")
        torch.cuda.synchronize()
        names = list(calls_of)
        order = names + names[::-1]
        bins = {name: [] for name in names}
        with kb.card():
            for name in order:
                with kb.quiet():
                    graphs[name].replay(); torch.cuda.synchronize()
                    bins[name].append(sustained_block(graphs[name], calls, sampler, torch))
        n0 = [min(len(bins[name][i]) for name in names) for i in range(2)]
        flat = {name: bins[name][0][:n0[0]] + bins[name][1][:n0[1]] for name in names}
        splace = {"op": "gemm", "n": N, "k": K, "m": m, "ruler": "sustained back-to-back graph, no flush, 1 s bins"}
        R = lambda name, j: kb._at_case([x[j] for x in flat[name]], case)
        C = lambda name: kb._at_case([x[0] * x[1] for x in flat[name]], case)
        for name in names:
            if name == base:
                continue
            ln = 112 if "zero" in name else 100
            points.append(kb.point(splace, R(name, 0), R(base, 0), labels=(name, base), claim="a", line=ln,
                                   original=False))
            points.append(kb.point(dict(splace, what="cycles per call = wall x clock"), C(name), C(base),
                                   labels=(name, base), claim="tie" if "zero" in name else None, line=109,
                                   original=False))
        for name in names:
            points.append(kb.value(dict(splace, arm=name), R(name, 1), what="mean GFX clock under load", unit="MHz",
                                   line=112))
            points.append(kb.value(dict(splace, arm=name), R(name, 2), what="mean socket power under load", unit="W",
                                   line=112))
            w = sum(R(name, 0)) / len(flat[name]); c = sum(R(name, 1)) / len(flat[name])
            p_ = sum(R(name, 2)) / len(flat[name])
            notes.append(f"m={m} sustained {name}: {w:.2f} us/call, {c:.0f} MHz, {p_:.0f} W, {w * c:.0f} cycles")
    return {"points": points, "finding": "; ".join(notes)}
