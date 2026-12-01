"""attention/schedule_sync.md §5 `s_setprio`, line 110, its forward part (E15): "In a dual-wave forward, releasing the
deployed P.V window early cost 3.5%, and adding priority ... over the softmax clusters (-0.9%) lost."

On the delivered dual-wave fp8 attention forward (Kimi-K3 MLA prefill, 12 heads, qk 192, v 128, plain launch), whose
loop holds priority 1 over QK and P.V and drops to 0 after each P.V's phase barrier. Arms, each its own folder:
  fwd_p1       the delivered source
  fwd_pvearly  the P.V(a) window released before its phase barrier (s_waitcnt vmcnt) instead of after it
(priority held over the softmax too is check_1's fwd_nodrop arm, line 116.)
"""
import os
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "attention__schedule_sync__05_5_s_setprio", "page": "attention/schedule_sync.md",
        "statements": [110]}

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/mla_prefill/impls/flydsl/"
            "mla_prefill_varlen_lse_prefix_no_causal_n_heads12_qk_head_dim192_v_head_dim128/e3e815430c8593a9.json")
PLAIN = [(1024, 1024), (4096, 4096), (256, 8192)]


def run():
    points, notes = [], []
    p1 = kb.load_dir(os.path.join(HERE, "fwd_p1"))
    early = kb.load_dir(os.path.join(HERE, "fwd_pvearly"))
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"n_q": q, "n_kv": k, "n_offsets": 2} for q, k in PLAIN]))
    for nq, nkv in PLAIN:
        case = kb.case_id({"n_q": nq, "n_kv": nkv, "n_offsets": 2})
        ref = None
        for name, k in (("p1", p1), ("pvearly", early)):
            acc = kb.accuracy(task, k.run, case)
            snr = min(v.get("snr_db", -1e9) for v in acc.values())
            notes.append(f"{case} {name} snr {snr:.1f} dB")
            ref = snr if ref is None else ref
            assert snr > 20 and snr >= ref - 1.0, f"{case} {name}: {acc}"
        runs = {"p1": p1.run, "pvearly": early.run}
        if nq == 4096:
            runs["p1_again"] = p1.run
        t = kb.time_kernels(task, case, runs)
        place = {"op": "mla_prefill", "n_q": nq, "n_kv": nkv, "n_heads": 12, "qk_head_dim": 192, "v_head_dim": 128,
                 "causal": False, "launch": "plain"}
        lab = "prio 1 over QK+PV, released after the phase barrier (delivered)"
        if "p1_again" in t:
            points.append(kb.point(place, t["p1"], t["p1_again"], labels=(lab, lab + " (again)"), control=True,
                                   line=110))
        points.append(kb.point(place, t["p1"], t["pvearly"],
                               labels=(lab, "prio 1 over QK+PV, P.V(a) window released before the phase barrier"),
                               claim="a", line=110))
    return {"points": points, "finding": "; ".join(notes)}
