"""pitfalls/state_kept_across_calls.md, Symptom, line 30 (E5, E6), and the summary of line 21 for its third form:

  "Faster in the bench than in serving, on an op that updates its state in place. A Qwen3.5 GDN decode kernel in
   Gluon read 2.40x its baseline with the state replayed in place, as a bench of graph replays replays it, and 1.62x
   with the state refreshed before every call (E5); its lower-bound speedup, which replays the state in place, read
   3.08x (E6)."

The kernels: the delivered Qwen3.5 GDN decode kernels (bf16 output) whose state and conv-history stores are masked
to the 64 B segments / words whose bits changed (caa6bfbe: 64 rows, the evidence's kernel; 160456b3: 32 rows;
96a9673a: 96 rows; e36cb5e7: 56-144 rows; a18b5dac: 8 rows; 01bbeb5c: 128 rows), the two delivered kernels of the
op that store every segment (caf6795c: 4 rows; 996d6b34: 256 rows), and store_all_64/: caa6bfbe with both stores unmasked (a minimal change, nothing else touched).

The ruler: AKLR's graph timer (aklr.core.utils.testing.bench_cudagraph: n calls captured in one CUDA graph, the 1 GiB
flush before each, the kernel time inside each call's profiler scope, median over calls, 10 replays), copied here with
one change: an arm may name a `pre(i)` that is captured before call i's flush and outside its scope, so it is not
timed. Three state protocols, each arm on tensors of its own:
  in place  - nothing between calls: each call starts from the state the previous one left (what the bench does);
  refreshed - delta_state and conv_state copied back from the initial draw before every call (E5's second protocol);
  new tokens - projected_qkvz / projected_ba overwritten from a bank of 64 other draws (same values, shuffled)
               before every call, the state evolving in place, as a serving step does.
The rounds are kbcheck.time_arms (paired, shuffled, card held, pad quiet): only the clock it calls is replaced.
"""
import sys; sys.path.insert(0, "/exp")
import statistics
import uuid
from pathlib import Path

import kbcheck as kb

META = {"order": "pitfalls__state_kept_across_calls__00_symptom", "page": "pitfalls/state_kept_across_calls.md",
        "statements": [21, 30]}

HERE = Path(__file__).resolve().parent
IMPLS = "/exp/aklr/aklr/plugins/sglang/models/qwen3_5/impls/triton/gdn_decode_n_v_heads16_key_dim128_value_dim128_conv_dim3072/"
MASKED = {64: "caa6bfbe5226d564", 8: "a18b5dac1bfc64a1", 32: "160456b3a455b4dd", 96: "96a9673ae2e645b6",
          128: "01bbeb5c39019086", 136: "e36cb5e782086e77"}
STORE_ALL_DELIVERED = {4: "caf6795cf26e5d0d", 256: "996d6b34c60d0c48"}
LINE = 30


class Arm:
    """One call of ``fn``; ``pre(i)`` (or None) runs before call i of a graph, outside its timed scope."""

    def __init__(self, fn, pre=None):
        self.fn, self.pre = fn, pre

    def __call__(self):
        return self.fn()


def profile(arm) -> float:
    """aklr.core.utils.testing.bench_cudagraph with ``arm.pre`` captured before each call's flush, unscoped."""
    import torch
    from aklr.core.utils import testing as t

    pre = getattr(arm, "pre", None)
    t.kernel_tracer()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        if pre:
            pre(0)
        arm()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for i in range(5):
            if pre:
                pre(i)
            t.flush_l2_cache()
            arm()
        end.record()
        torch.cuda.synchronize()
        estimate_ms = start.elapsed_time(end) / 5
        n_repeat = 1000 if estimate_ms == 0 else max(1, int(20.0 / estimate_ms))
        with t._kernel_bench_session() as (profiler, session):
            graph = torch.cuda.CUDAGraph()
            prefix = f"aklr.{uuid.uuid4().hex}."
            with t.cuda_graph_without_gc(graph, stream=stream):
                for i in range(n_repeat):
                    if pre:
                        pre(i)
                    t.flush_l2_cache()
                    with profiler.scope(f"{prefix}{i:08d}"):
                        arm()
            torch.cuda.synchronize()
            try:
                for _ in range(10):
                    graph.replay()
                torch.cuda.synchronize()
            finally:
                profiler.deactivate(session, flushing=True)
            times = [x / 10 for x in t._collect_scope_times(profiler.get_data(session), prefix)]
            del graph
    return statistics.median(times)


def use_ruler(task):
    import torch
    from aklr.core.validation.stages._measure import Clock

    task.contract.baseline.setup()
    task._clock = Clock(synchronize=torch.cuda.synchronize, profile=profile)


def refresher(call):
    init = {k: call[k].clone() for k in ("delta_state", "conv_state")}

    def pre(i):
        for k, v in init.items():
            call[k].copy_(v)
    return pre


def new_tokens(call, bank=64, seed=1):
    import torch

    g = torch.Generator(device="cpu").manual_seed(seed)
    banks = {}
    for k in ("projected_qkvz", "projected_ba"):
        flat = call[k].reshape(-1)
        banks[k] = torch.stack([flat[torch.randperm(flat.numel(), generator=g).to(flat.device)].reshape(call[k].shape)
                                for _ in range(bank)])

    def pre(i):
        for k, b in banks.items():
            call[k].copy_(b[i % bank])
    return pre


def kernel_arms(task, case, run, protocols):
    arms = {}
    for p in protocols:
        call = task.kernel_call(case)
        pre = {"in place": None, "refreshed": refresher(call), "new tokens": new_tokens(call)}[p]
        arms[p] = Arm(lambda call=call: run(**call), pre)
    return arms


def baseline_arms(task, case, protocols):
    fn = task.contract.baseline.baseline
    arms = {}
    for p in protocols:
        call = task.api_call(case)
        pre = {"in place": None, "refreshed": refresher(call), "new tokens": new_tokens(call)}[p]
        arms[p] = Arm(lambda call=call: fn(**call), pre)
    return arms


def state_check(task, case, run):
    """The kernel's delta_state and conv_state after one call against the baseline's, same inputs."""
    import torch

    with kb.card():
        a, b = task.kernel_call(case), task.api_call(case)
        run(**a)
        task.contract.baseline.baseline(**b)
        torch.cuda.synchronize()
        return {k: float((a[k].float() - b[k].float()).abs().max()) for k in ("delta_state", "conv_state")}


def stored_share(task, case, run, at=(1, 4, 16, 64, 200, 400)):
    """Share of the live slots' 64 B delta_state segments, and conv_state words, a call changes (what a masked kernel
    stores), along in-place replay from the initial draw."""
    import torch

    with kb.card():
        call = task.kernel_call(case)
        idx = call["cache_indices"]
        live = idx[idx >= 0].long()
        out = {}
        for n in range(1, max(at) + 1):
            d0 = call["delta_state"][live].clone()
            c0 = call["conv_state"][live].clone()
            run(**call)
            if n in at:
                d1 = call["delta_state"][live]
                seg = (d1.view(torch.int32) != d0.view(torch.int32)).reshape(-1, 16).any(1)
                c1 = call["conv_state"][live]
                out[n] = (float(seg.float().mean()), float((c1.view(torch.int16) != c0.view(torch.int16)).float().mean()))
        torch.cuda.synchronize()
        return out


def run():
    points, notes = [], []

    # ---- the evidence's place: 64 rows, 127 slots ----------------------------------------------------------------
    T = IMPLS + MASKED[64] + ".json"
    task = kb.Task(kb.schema_text(T, workloads=[{"n_tokens": 64, "n_slots": 127}]))
    use_ruler(task)
    case = task.cases[0]
    ax = kb._case_axes(case)
    place = {"op": "gdn_decode", "model": "qwen3.5", "n_tokens": int(ax["n_tokens"]), "n_slots": int(ax["n_slots"])}
    masked = kb.load_impl(T)
    store_all = kb.load_dir(HERE / "store_all_64")
    for label, k in (("masked", masked), ("store_all", store_all)):
        acc = kb.accuracy(task, k.run, case)["normalized"]
        st = state_check(task, case, k.run)
        notes.append(f"{label} 64 rows: normalized SNR {acc['snr_db']:.1f} dB, state max diff vs baseline {st}")
        assert acc["snr_db"] > 60 and st["delta_state"] < 1e-2 and st["conv_state"] < 1e-1, (label, acc, st)

    share = stored_share(task, case, masked.run)
    claimed_share = {1: 1.0, 4: 1.0, 16: 0.83, 64: 0.52, 200: 0.31, 400: 0.20}
    for n, (d, c) in share.items():
        points.append(kb.value({**place, "replayed_calls": n}, [d], what="share of live delta_state 64 B segments "
                               "changed by call n of in-place replay", claimed=claimed_share[n], unit="fraction",
                               line=LINE))
        notes.append(f"call {n}: delta_state segments changed {d:.3f}, conv_state words changed {c:.3f}")

    arms = {}
    for p, a in kernel_arms(task, case, masked.run, ("in place", "refreshed", "new tokens")).items():
        arms[f"masked store, {p}"] = a
    arms["masked store, in place (control copy)"] = arms["masked store, in place"]
    for p, a in kernel_arms(task, case, store_all.run, ("in place", "refreshed")).items():
        arms[f"store all, {p}"] = a
    for p, a in baseline_arms(task, case, ("in place", "refreshed")).items():
        arms[f"sglang baseline, {p}"] = a
    t = {k: kb._at_case(v, case) for k, v in kb.time_arms(task, arms).items()}

    def pt(a, b, claim, **kw):
        points.append(kb.point(place, t[a], t[b], labels=(a, b), claim=claim, line=LINE, **kw))

    pt("masked store, in place", "masked store, in place (control copy)", None, control=True)
    pt("masked store, in place", "masked store, refreshed", "a", original=True)
    pt("masked store, in place", "sglang baseline, in place", "a", original=True)
    pt("masked store, refreshed", "sglang baseline, refreshed", "a", original=True)
    pt("sglang baseline, in place", "sglang baseline, refreshed", "tie")
    pt("masked store, new tokens", "masked store, refreshed", "tie")
    pt("masked store, in place", "masked store, new tokens", "a")
    pt("store all, in place", "store all, refreshed", "tie")
    pt("masked store, refreshed", "store all, refreshed", None)
    pt("masked store, in place", "store all, in place", "a")
    for a, b, claimed in (("sglang baseline, in place", "masked store, in place", 2.40),
                          ("sglang baseline, refreshed", "masked store, refreshed", 1.62)):
        r = [x / y for x, y in zip(t[a], t[b])]
        points.append(kb.value({**place, "protocol": a.split(", ")[1]}, r, what=f"speedup over sglang baseline, "
                               f"{a.split(', ')[1]}", claimed=claimed, unit="ratio", line=LINE))
    points.append(kb.value({**place, "protocol": "in place"}, t["masked store, in place"],
                           what="masked kernel time, state in place (E6 reported 12.9 us)", claimed=12.9, line=LINE))

    # ---- other row counts: other masked kernels, and a delivered kernel that stores every segment ----------------
    for rows, ident, kind in ([(r, i, "masked store") for r, i in MASKED.items() if r != 64]
                              + [(r, i, "store all (delivered)") for r, i in STORE_ALL_DELIVERED.items()]):
        T = IMPLS + ident + ".json"
        task = kb.Task(kb.schema_text(T, workloads=[{"n_tokens": rows, "n_slots": 2 * rows - 1}]))
        use_ruler(task)
        case = task.cases[0]
        ax = kb._case_axes(case)
        place = {"op": "gdn_decode", "model": "qwen3.5", "n_tokens": int(ax["n_tokens"]), "n_slots": int(ax["n_slots"])}
        k = kb.load_impl(T)
        acc = kb.accuracy(task, k.run, case)["normalized"]
        st = state_check(task, case, k.run)
        notes.append(f"{ident} {rows} rows: SNR {acc['snr_db']:.1f} dB, state diff {st}")
        assert acc["snr_db"] > 60 and st["delta_state"] < 1e-2, (ident, acc, st)
        arms = {f"{kind}, {p}": a for p, a in kernel_arms(task, case, k.run, ("in place", "refreshed")).items()}
        arms.update({f"sglang baseline, {p}": a for p, a in baseline_arms(task, case, ("refreshed",)).items()})
        t = {key: kb._at_case(v, case) for key, v in kb.time_arms(task, arms).items()}
        points.append(kb.point(place, t[f"{kind}, in place"], t[f"{kind}, refreshed"],
                               labels=(f"{kind}, in place", f"{kind}, refreshed"),
                               claim="a" if kind == "masked store" else "tie", line=LINE))
        points.append(kb.point(place, t[f"{kind}, refreshed"], t["sglang baseline, refreshed"],
                               labels=(f"{kind}, refreshed", "sglang baseline, refreshed"), claim="a", line=LINE))

    return {"points": points, "finding": "; ".join(notes)}


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=1, default=str))
