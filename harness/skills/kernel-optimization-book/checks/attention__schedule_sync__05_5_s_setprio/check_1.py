"""attention/schedule_sync.md §5 `s_setprio`, on a dual-wave fp8 attention forward (FlyDSL), the delivered Kimi-K3 MLA
prefill (mla_prefill_varlen_lse_prefix_no_causal, 12 heads, qk 192, v 128): its loop raises s_setprio 1 over the QK
and P.V MFMA runs and drops to 0 over each softmax half, in the plain launch; its persistent launch builds with
priority off ("the wave-priority hints slow the persistent launch").

line 108: "Only bits [1:0] count: priorities 0-3. (E13) 1 vs 2 or 3 is byte-identical apart from the immediate and
  measured flat; all waves running one stream compare only in-region against out-of-region."
line 110: "Priority alone did not arbitrate against a VALU-only sibling ... (E49, E14) ... In a dual-wave forward,
  releasing the deployed P.V window early cost 3.5%, and adding priority ... lost (E15)."
line 116: "Always drop back to 0."
line 117: "It is a scheduling anchor. (E16) Deleting 4 s_setprio at occupancy 1 (inert by hardware arbitration) ...
  -4.7% ... Price a removal together with the reschedule."
line 120: "Sign depends on regime. (E17) s_setprio(1) around a backward GEMM1 at occupancy 2: -3.3% ...; a forward
  sweep with priority off: -0.8% (E18)."

Arms (each its own folder beside this file, a one-line change of the delivered source in fmha_kernel.py `_pp_prio`
or fa_fp8.py's persistent build):
  fwd_p1          the delivered source: priority 1 over QK and P.V, 0 over the softmax
  fwd_p2 / fwd_p3 the same windows at level 2 / 3
  fwd_p0anchor    every s_setprio kept, immediate 0 (the instructions as scheduling anchors, no arbitration)
  fwd_off         no s_setprio at all (plain and persistent launch)
  fwd_nodrop      raised to 1 once, never dropped back to 0 in the loop
  fwd_persist_on  the delivered windows also in the persistent launch
"""
import os
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "attention__schedule_sync__05_5_s_setprio", "page": "attention/schedule_sync.md",
        "statements": [108, 110, 116, 117, 120]}

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/mla_prefill/impls/flydsl/"
            "mla_prefill_varlen_lse_prefix_no_causal_n_heads12_qk_head_dim192_v_head_dim128/e3e815430c8593a9.json")

# (n_q, n_kv): plain launch at 48 / 192 workgroups unsplit, 96 split-K 8; persistent at a served prefix shape and a
# long self-attention shape. Workgroups = ceil(n_q / 256) * 12 heads * kv splits, one 8-wave workgroup per CU.
PLAIN = [(1024, 1024), (4096, 4096), (256, 8192)]
PERSIST = [(3072, 66048), (16384, 16384)]
PLAIN_ARMS = ["p1", "p2", "p3", "p0anchor", "off", "nodrop"]
PERSIST_ARMS = ["p1", "persist_on"]

NAMES = {
    "p1": "prio 1 over QK+PV, 0 over softmax (delivered)",
    "p2": "prio 2 over QK+PV, 0 over softmax",
    "p3": "prio 3 over QK+PV, 0 over softmax",
    "p0anchor": "s_setprio kept with immediate 0 (anchors only)",
    "off": "no s_setprio",
    "nodrop": "prio 1 raised once, never dropped to 0",
    "persist_on": "persistent launch with prio 1 windows",
}


def _place(nq, nkv, launch):
    return {"op": "mla_prefill", "n_q": nq, "n_kv": nkv, "n_heads": 12, "qk_head_dim": 192, "v_head_dim": 128,
            "causal": False, "launch": launch}


def run():
    points, notes = [], []
    kernels = {name: kb.load_dir(os.path.join(HERE, f"fwd_{name}")) for name in set(PLAIN_ARMS + PERSIST_ARMS)}
    shapes = PLAIN + PERSIST
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"n_q": q, "n_kv": k, "n_offsets": 2} for q, k in shapes]))
    for nq, nkv in shapes:
        case = kb.case_id({"n_q": nq, "n_kv": nkv, "n_offsets": 2})  # task.cases is sorted, not in this order
        assert case in task.cases, (case, task.cases)
        plain = (nq, nkv) in PLAIN
        arms = PLAIN_ARMS if plain else PERSIST_ARMS
        ref = None
        for name in arms:
            acc = kb.accuracy(task, kernels[name].run, case)
            snr = min(v.get("snr_db", -1e9) for v in acc.values())
            notes.append(f"{case} {name} snr {snr:.1f} dB")
            ref = snr if ref is None else ref  # the delivered arm comes first: its SNR is the bound
            assert snr > 20 and snr >= ref - 1.0, f"{case} {name}: {acc}"
        runs = {name: kernels[name].run for name in arms}
        if plain and nq == 4096:
            runs["p1_again"] = kernels["p1"].run
        t = kb.time_kernels(task, case, runs)
        if plain:
            pl = _place(nq, nkv, "plain")
            P = lambda a, b, line, claim, **kw: points.append(kb.point(  # noqa: E731
                pl, t[a], t[b], labels=(NAMES[a], NAMES[b]), claim=claim, line=line, **kw))
            if "p1_again" in t:
                points.append(kb.point(pl, t["p1"], t["p1_again"], labels=(NAMES["p1"], NAMES["p1"] + " (again)"),
                                       control=True, line=108))
            P("p1", "p2", 108, "tie")
            P("p1", "p3", 108, "tie")
            P("p1", "off", 120, None)           # does the deployed priority pay in this forward (E18: off -0.8%)
            P("p1", "p0anchor", 110, None)      # arbitration alone, schedule held
            P("p0anchor", "off", 117, "a")      # anchors alone: removing them costs (E16)
            P("p1", "nodrop", 116, "a")         # dropping back to 0 pays
        else:
            pl = _place(nq, nkv, "persistent")
            points.append(kb.point(pl, t["p1"], t["persist_on"], labels=("persistent, no s_setprio (delivered)",
                                   NAMES["persist_on"]), claim=None, line=120))
    return {"points": points, "finding": "; ".join(notes)}


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=1, default=str)[:4000])
