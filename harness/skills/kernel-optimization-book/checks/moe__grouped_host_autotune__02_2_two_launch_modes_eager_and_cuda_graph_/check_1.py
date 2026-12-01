"""moe/grouped_host_autotune.md, section 2, line 55 (no evidence id; cites Primus-Turbo MX8:1722-1723):
"Make the first call of every key eager. Nothing can be timed during capture. A tuner reached under capture
must return a static configuration and not cache it, so a later eager call still races (MX8:1722-1723)."

Primus-Turbo is not on this machine, so the MX8 code is not read here. What is measured:
1. Under torch CUDA-graph capture, on the delivered fused-MoE FlyDSL kernel: how many of the captured kernels have
   executed when capture ends (a counter kernel captured beside it, and the output's sentinel NaNs), whether a
   torch.cuda.Event pair recorded around the launch yields an elapsed time, and what torch.cuda.synchronize()
   does to the capture (a tuner that synchronizes to time a candidate).
2. What a frozen (static, cached) choice costs: the two independent FlyDSL MoE kernels of the A/B (p4A, p4B) and
   the delivered kernel raced on AKLR's ruler at the small and large end of the served token range.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_host_autotune__02_2_two_launch_modes_eager_and_cuda_graph_",
        "page": "moe/grouped_host_autotune.md", "statements": [55]}

MOE = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_shuffled_16x16_model_dim4096_n_experts513_"
       "topk11_inter_dim512/657d1f53cca5f5d9.json")
AB = Path("/shared/ab_kernels")
LINE = 55


def _err(error):
    return f"{type(error).__name__}: {str(error).splitlines()[0][:140]}"


def clean_capture(task, run, case):
    """A capture with nothing but the launch (and a counter kernel): what has run when capture ends."""
    import torch

    facts = {}
    with kb.card():
        call = task.kernel_call(case)
        out_names = [n for n in task.output_names() if n in call]
        run(**call)  # build outside capture (a first eager call)
        torch.cuda.synchronize()
        counter = torch.zeros(1, dtype=torch.int64, device="cuda")
        for name in out_names:
            call[name].fill_(float("nan"))
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            counter.add_(1)
            run(**call)
        torch.cuda.synchronize()
        facts["counter_after_capture"] = int(counter.item())
        facts["outputs_written_after_capture"] = sum(int((~torch.isnan(call[n].float())).sum()) for n in out_names)
        graph.replay()
        torch.cuda.synchronize()
        facts["counter_after_replay"] = int(counter.item())
        facts["outputs_written_after_replay"] = sum(int((~torch.isnan(call[n].float())).sum()) for n in out_names)
        facts["outputs_total"] = sum(call[n].numel() for n in out_names)
    return facts


def timing_attempts(task, run, case):
    """The ways a tuner could try to read a candidate's time under capture; each in a capture of its own."""
    import torch

    facts = {}
    with kb.card():
        call = task.kernel_call(case)
        attempts = {
            "elapsed_time without a wait": lambda s, e: s.elapsed_time(e),
            "event.synchronize then elapsed_time": lambda s, e: (e.synchronize(), s.elapsed_time(e)),
            "torch.cuda.synchronize then elapsed_time": lambda s, e: (torch.cuda.synchronize(), s.elapsed_time(e)),
        }
        for name, attempt in attempts.items():
            got = {"reading": None, "error_inside": None, "capture_end": "ok"}
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    run(**call)
                    end.record()
                    try:
                        got["reading"] = attempt(start, end)
                    except Exception as error:  # noqa: BLE001
                        got["error_inside"] = _err(error)
            except Exception as error:  # noqa: BLE001
                got["capture_end"] = _err(error)
            try:
                torch.cuda.synchronize()
            except Exception as error:  # noqa: BLE001
                got["after"] = _err(error)
            facts[name] = got
    return facts


def run():
    points, notes = [], {}
    ctask = kb.Task(kb.schema_text(MOE, workloads=[{"n_tokens": 64}]))
    delivered = kb.load_impl(MOE)
    first = ctask.cases[0]
    facts = clean_capture(ctask, delivered.run, first)
    notes["capture"] = facts
    place = {"op": "fused_moe", "n_tokens": int(kb._case_axes(first)["n_tokens"]), "mode": "cuda-graph capture",
             "kernel": "delivered shuffled 16x16 FlyDSL"}
    points.append(kb.value(place, [facts["counter_after_capture"]], what="captured kernels executed when capture ends",
                           unit="count", line=LINE))
    points.append(kb.value(place, [facts["outputs_written_after_capture"]],
                           what="output elements written by the captured MoE launch when capture ends",
                           unit="count", line=LINE))
    points.append(kb.value(place, [facts["outputs_written_after_replay"]],
                           what="output elements written after one replay", unit="count", line=LINE))

    # what a configuration frozen at one token count costs at another: two MoE kernels raced eagerly
    task = kb.Task(kb.schema_text(MOE, workloads=[{"n_tokens": 88}, {"n_tokens": 320}]))
    p4a = kb.load_dir(AB / "p4A")
    p4b = kb.load_dir(AB / "p4B")
    arms = {"p4A FlyDSL MoE": p4a.run, "p4B FlyDSL MoE": p4b.run}
    acc = {}
    for case in task.cases:
        n = int(kb._case_axes(case)["n_tokens"])
        for label, fn in arms.items():
            acc[f"{case} {label}"] = kb.accuracy(task, fn, case)
        times = kb.time_kernels(task, case, {**arms, "p4A (control copy)": p4a.run})
        pl = {"op": "fused_moe", "n_tokens": n, "experts": 513, "topk": 11, "model_dim": 4096, "inter_dim": 512}
        points.append(kb.point(pl, times["p4A FlyDSL MoE"], times["p4B FlyDSL MoE"],
                               labels=("p4A FlyDSL MoE", "p4B FlyDSL MoE"), line=LINE))
        points.append(kb.point(pl, times["p4A FlyDSL MoE"], times["p4A (control copy)"],
                               labels=("p4A FlyDSL MoE", "p4A (control copy)"), control=True, line=LINE))
    tries = timing_attempts(ctask, delivered.run, first)
    notes["timing_under_capture"] = tries
    points.append(kb.value(place, [sum(t["reading"] is not None for t in tries.values())],
                           what=f"event timings obtained under capture, of {len(tries)} ways tried", unit="count",
                           line=LINE))
    points.append(kb.value(place, [sum(t["capture_end"] != "ok" for t in tries.values())],
                           what=f"captures invalidated by the timing attempt, of {len(tries)}", unit="count",
                           line=LINE))
    notes["accuracy_snr_db"] = {k: {o: round(v.get("snr_db", float("nan")), 1) if math.isfinite(v.get("snr_db", 0) or 0)
                                    else str(v.get("snr_db", v)) for o, v in r.items()} for k, r in acc.items()}
    finding = (f"when capture ended {facts['counter_after_capture']} captured kernels had run and "
               f"{facts['outputs_written_after_capture']} of {facts['outputs_total']} MoE output elements were "
               f"written (after one replay: {facts['outputs_written_after_replay']}); timing attempts under capture: "
               + "; ".join(f"{k}: reading={v['reading']}, inside={v['error_inside']}, end={v['capture_end']}"
                           for k, v in tries.items()))
    return {"points": points, "finding": finding, "notes": notes}
