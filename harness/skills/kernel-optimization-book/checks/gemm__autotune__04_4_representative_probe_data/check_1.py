"""gemm/autotune.md section 4, "Representative probe data", line 140 (E8, E19):

  "Time on production-magnitude data. fp8 wall time depends on operand magnitude through power and clock ... Zero
   operands are a false ruler. On an MXFP4 GEMM they read 155 us against 205 us for the same build and shape. On a
   Triton MXFP4 GEMM of the same shape the whole gap was the operand values, not allocation history: zeroing only
   the values in the same buffers read 0.76x the real-data time, while two other allocation histories moved it
   under 0.5% ..."

E8's kernel (Turbo MXFP4 dense GEMM) is not on this machine. E19's kind of kernel is: aiter's Triton MXFP4 GEMM
(aiter.ops.triton gemm_afp4wfp4, X (M,K/2) e2m1 packed, W (N,K/2), e8m0 scales per 32), timed here at E19's shape
M=N=4096, K=32768 and along m and K (compute-bound vs memory-bound). The fp8 clause is measured on the delivered
FlyDSL gemm_a8w8 (per-token fp8, N 6288, K 7168) from m=16 to m=8192.

Arms per place, all the same build and launch, on kbcheck's ruler (one call in a CUDA graph, cache flushed):
  "real data"                    AKLR's timing inputs (fp8) / uniform random e2m1 codes, e8m0 scales 2^-2..2^2 (fp4)
  "real data (control label)"    the same arm under a second label (the ruler's floor)
  "real data, other buffers"     clones of the real data: another allocation, the same values
  "zero A,B (and scales)"        the clones' shape filled with zeros (fp4: zero data and zero scales, as E19)
Ratio "zero vs real other buffers" is the value effect; "real other buffers vs real" is the allocation effect.
"""
import sys
import threading
import time
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__autotune__04_4_representative_probe_data", "page": "gemm/autotune.md", "statements": [140]}

A8W8_LARGE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_a8w8_a_float8_e4m3fn_b_shuffled_n6288_k7168/c8b27d9562fb0f36.json"
A8W8_SMALL = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_a8w8_a_float8_e4m3fn_b_shuffled_n6288_k7168/2d5f180c8ce22cf3.json"
FP4_PLACES = [(4096, 4096, 32768), (4096, 4096, 4096), (32, 4096, 32768)]
FP8_PLACES = [(A8W8_LARGE, [8192, 2048, 320]), (A8W8_SMALL, [16])]

E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def _dequant(packed, scales, torch):
    lut = torch.tensor(E2M1, device=packed.device)
    lo, hi = (packed & 0xF).long(), (packed >> 4).long()
    vals = torch.stack([lut[lo], lut[hi]], dim=-1).reshape(packed.shape[0], -1)
    s = torch.exp2(scales.float() - 127.0).repeat_interleave(32, dim=1)
    return vals * s


def _compare(points, place, t, line=140):
    R = "real data"
    points.append(kb.point(place, t["zero A,B"], t["real data, other buffers"],
                           labels=("zero A,B", "real data, other buffers"), claim="a", line=line, original=False))
    points.append(kb.point(place, t["real data, other buffers"], t[R], labels=("real data, other buffers", R),
                           claim="tie", line=line, original=False))
    points.append(kb.point(place, t[R + " (control label)"], t[R], labels=(R + " (control label)", R),
                           control=True, line=line))


BLOCK_S, WARM_S = 8.0, 3.0


class Sampler:
    """amdsmi: mean current_gfxclks of the 8 XCDs and socket power, every 20 ms."""
    def __init__(self):
        import amdsmi
        self.smi = amdsmi
        amdsmi.amdsmi_init()
        self.h = amdsmi.amdsmi_get_processor_handles()[0]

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


def _block(graph, calls, sampler, torch):
    """Replay `graph` (`calls` back-to-back calls) for BLOCK_S s; per 1 s bin after WARM_S: (us per call, MHz, W)."""
    events = []
    sampler.start()
    t0 = time.time()
    while time.time() - t0 < BLOCK_S:
        batch = []
        for _ in range(10):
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


def _sustained(points, notes, place, case, arms, torch):
    """E19's kind of ruler: the call back to back in a CUDA graph (no flush, ~5 ms a replay) replayed for 8 s per
    arm in one quiet block, arms in the order real, zero, zero, real; 1 s bins after the first 3 s, paired by
    index; replay time from torch.cuda.Event (this ruler only); clock and power from amdsmi."""
    names = ["real data, other buffers", "zero A,B"]
    sampler = Sampler()
    graphs = {}
    for name in names:
        arms[name](); torch.cuda.synchronize()
        t0 = time.time(); arms[name](); torch.cuda.synchronize()
        calls = 16
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(calls):
                arms[name]()
        graphs[name] = g
    torch.cuda.synchronize()
    bins = {name: [] for name in names}
    with kb.card():
        for name in names + names[::-1]:
            with kb.quiet():
                graphs[name].replay(); torch.cuda.synchronize()
                bins[name].append(_block(graphs[name], calls, sampler, torch))
    n0 = [min(len(bins[name][i]) for name in names) for i in range(2)]
    flat = {name: bins[name][0][:n0[0]] + bins[name][1][:n0[1]] for name in names}
    sp = dict(place, ruler="sustained back-to-back graph, no flush, 1 s bins")
    R = lambda name, j: (kb._at_case([x[j] for x in flat[name]], case) if case else [x[j] for x in flat[name]])
    points.append(kb.point(sp, R("zero A,B", 0), R(names[0], 0), labels=("zero A,B", names[0]), claim="a",
                           line=140, original=False))
    for name in names:
        points.append(kb.value(dict(sp, arm=name), R(name, 1), what="mean GFX clock under load", unit="MHz", line=140))
        points.append(kb.value(dict(sp, arm=name), R(name, 2), what="mean socket power under load", unit="W", line=140))
        n = len(flat[name])
        notes.append(f"{place['op']} m={place['m']} sustained {name}: {sum(R(name, 0)) / n:.1f} us/call, "
                     f"{sum(R(name, 1)) / n:.0f} MHz, {sum(R(name, 2)) / n:.0f} W")


def run():
    import torch
    from aiter.ops.triton.gemm.basic.gemm_afp4wfp4 import gemm_afp4wfp4
    points, notes = [], []
    clock_task = None
    for template, ms in FP8_PLACES:
        task = kb.Task(kb.schema_text(template, workloads=[{"m": m} for m in ms]))
        clock_task = clock_task or task
        kern = kb.load_impl(template)
        for case in task.cases:
            m = int(kb._case_axes(case)["m"])
            acc = kb.accuracy(task, kern.run, case)["out"]
            assert acc["snr_db"] > 30, (case, acc)
            real = task.kernel_call(case)
            other = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in real.items()}
            zero = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in real.items()}
            for k in ("a", "b"):
                zero[k].zero_()
            if hasattr(real["b"], "is_shuffled"):
                for d in (other, zero):
                    d["b"].is_shuffled = real["b"].is_shuffled
            kern.run(**real); kern.run(**other); torch.cuda.synchronize()
            same = bool(torch.equal(other["out"].view(torch.int16), real["out"].view(torch.int16)))
            arms = {"real data": lambda: kern.run(**real), "real data, other buffers": lambda: kern.run(**other),
                    "zero A,B": lambda: kern.run(**zero)}
            arms["real data (control label)"] = arms["real data"]
            t = {k: kb._at_case(v, case) for k, v in kb.time_arms(task, arms).items()}
            place = {"op": "gemm_a8w8 fp8 per-token (FlyDSL delivered)", "n": 6288, "k": 7168, "m": m}
            _compare(points, place, t)
            med = {k: sorted(v)[len(v) // 2] for k, v in t.items()}
            if m == 8192:
                _sustained(points, notes, place, case, arms, torch)
            notes.append(f"fp8 m={m}: snr {acc['snr_db']:.1f} dB, real {med['real data']:.1f} us, other buffers "
                         f"{med['real data, other buffers']:.1f}, zero {med['zero A,B']:.1f} (other-buffer output bitwise equal: {same})")
    for M, N, K in FP4_PLACES:
        g = torch.Generator(device="cuda").manual_seed(M + N + K)
        x = torch.randint(0, 256, (M, K // 2), dtype=torch.uint8, device="cuda", generator=g)
        w = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device="cuda", generator=g)
        xs = torch.randint(125, 130, (M, K // 32), dtype=torch.uint8, device="cuda", generator=g)
        ws = torch.randint(125, 130, (N, K // 32), dtype=torch.uint8, device="cuda", generator=g)
        y = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")
        real = (x, w, xs, ws)
        other = tuple(v.clone() for v in real)
        zero = tuple(torch.zeros_like(v) for v in real)
        y2, y3 = torch.empty_like(y), torch.empty_like(y)
        gemm_afp4wfp4(*real, torch.bfloat16, y)
        rows = min(M, 64)
        ref = _dequant(x[:rows], xs[:rows], torch) @ _dequant(w, ws, torch).T
        diff = (y[:rows].float() - ref)
        snr = 10 * torch.log10((ref * ref).sum() / (diff * diff).sum()).item()
        assert snr > 30, (M, N, K, snr)
        gemm_afp4wfp4(*zero, torch.bfloat16, y3); torch.cuda.synchronize()
        assert float(y3.float().abs().max()) == 0.0
        arms = {"real data": lambda: gemm_afp4wfp4(*real, torch.bfloat16, y),
                "real data, other buffers": lambda: gemm_afp4wfp4(*other, torch.bfloat16, y2),
                "zero A,B": lambda: gemm_afp4wfp4(*zero, torch.bfloat16, y3)}
        arms["real data (control label)"] = arms["real data"]
        t = kb.time_arms(clock_task, arms)
        place = {"op": "gemm mxfp4 (aiter Triton gemm_afp4wfp4)", "m": M, "n": N, "k": K}
        _compare(points, place, t)
        if K == 32768 and M == 4096:
            _sustained(points, notes, place, None, arms, torch)
        med = {k: sorted(v)[len(v) // 2] for k, v in t.items()}
        notes.append(f"mxfp4 {M}x{N}x{K}: snr {snr:.1f} dB vs dequant ref (first {rows} rows), real "
                     f"{med['real data']:.1f} us, other buffers {med['real data, other buffers']:.1f}, zero {med['zero A,B']:.1f}")
        del x, w, xs, ws, other, zero, y, y2, y3, ref, diff
        torch.cuda.empty_cache()
    return {"points": points, "finding": "; ".join(notes)}
