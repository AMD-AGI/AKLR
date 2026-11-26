"""attention/split_kv.md, section 3 "When a 'last workgroup reduces' ticket loses", on the delivered FlyDSL DSA
sparse-MLA decodes (the kernels of ../cases/dsa_sparse_mla_8_heads.md and of E51's 16-head port).

line 144 (E10, E11): "The losses above are conditional. ... An 8-head DSA decode at 8 splits per token for 32 tokens
and 2 for 128, one workgroup per CU, merges each (token, wave) in the last split to arrive with every load of the
merge in one batch and no fence; as a whole it was faster than the two-launch kernels timed beside it"
line 138 (E12, E13): "No agent-scope fence in the epilogue." -- measured here as the 8-head kernel with an
agent-scope release fence before its arrival atomic and an agent-scope acquire fence before its merge (h8_fence).
line 150 (E51): "the split that completes the mask should store zero once it has merged ... Alone, on a port of the
8-head kernel to 16 heads: speedup 1.017-1.021 at 1 token, level at 32 and 256 tokens".

Arms: h8 = delivered 8-head (last arrival merges, never zeroes the word); h8_zero = + the merger stores the word back
to zero and a zero word is ORed into without a claim; h8_fence = + agent-scope fences; baseline = the op's baseline,
sglang's two-launch Triton split-K + reduce; h16 = delivered 16-head (bounded wait, merger stores zero, E51's kept
kernel); h16_nozero = the same without the zero store (every launch's splits go down the compare-swap claim path).
"""
import os
import sys

sys.path.insert(0, "/exp")
HERE = os.path.dirname(os.path.abspath(__file__))
import kbcheck as kb  # noqa: E402
import torch  # noqa: E402

META = {"order": "attention__split_kv__03_3_when_a_last_workgroup_reduces_ticket_l", "page": "attention/split_kv.md",
        "statements": [138, 144, 150]}
ROOT = "/exp/aklr/aklr/plugins/sglang/layers/dsa_backend/impls/flydsl/"
T8 = ROOT + "dsa_sparse_mla_decode_n_heads8_kv_dim576_topk2048/6e2fcc9582a2ebc7.json"
T16 = ROOT + "dsa_sparse_mla_decode_n_heads16_kv_dim576_topk2048/087d92e54bd5df50.json"
H8_TOKENS = [1, 8, 32, 128, 256]
H16_TOKENS = [1, 8, 32, 128, 256]
L = {"h8": "8-head FlyDSL, last split to arrive merges all (batched loads, no fence, word never zeroed)",
     "h8_zero": "8-head FlyDSL, last arrival merges, merger stores the word back to zero",
     "h8_fence": "8-head FlyDSL, last arrival merges, agent-scope release + acquire fences",
     "baseline": "sglang Triton split-K launch + reduce launch (two launches)",
     "h16": "16-head FlyDSL bounded wait, merger stores the word back to zero (delivered)",
     "h16_nozero": "16-head FlyDSL bounded wait, word not zeroed (claim by compare-swap every launch)"}


def _splits8(n):
    return 8 if n <= 32 else 2 if n <= 128 else 1


def _splits16(n):
    return 16 if n <= 8 else 8 if n <= 32 else 2 if n <= 128 else 1


def _bitwise(task, runs, case):
    """Elements of output that differ bitwise from runs[0]'s, per other run, on one shared call (each run twice)."""
    out = {}
    with kb.card():
        call = task.kernel_call(case)
        ref = None
        for name, run in runs.items():
            for _ in range(2):
                call["output"].zero_()
                run(**call)
            torch.cuda.synchronize()
            if ref is None:
                ref = call["output"].clone()
            else:
                out[name] = int((call["output"].view(torch.int16) != ref.view(torch.int16)).sum())
    return out


def _snr(task, run, case):
    return kb.accuracy(task, run, case)["output"]["snr_db"]


def run():
    points, notes = [], []
    t8 = kb.Task(kb.schema_text(T8, workloads=[{"n_tokens": n, "n_slots": 65536} for n in H8_TOKENS]))
    k8 = {"h8": kb.load_impl(T8).run, "h8_zero": kb.load_dir(os.path.join(HERE, "h8_zero")).run,
          "h8_fence": kb.load_dir(os.path.join(HERE, "h8_fence")).run}
    for n, case in zip(H8_TOKENS, t8.cases):
        S = _splits8(n)
        arms = dict(k8) if S > 1 else {"h8": k8["h8"]}
        ref = _snr(t8, k8["h8"], case)
        for name, r in arms.items():
            s = _snr(t8, r, case)
            assert s >= ref - 0.5, (n, name, s, ref)   # held to the delivered kernel's own SNR against the baseline
        if S > 1:
            notes.append(f"h8 n{n}: SNR {ref:.1f} dB; bitwise diffs vs delivered {_bitwise(t8, arms, case)}")
        t = kb.time_kernels(t8, case, arms, baseline=True)
        place = {"op": "dsa_sparse_mla_decode", "n_heads": 8, "topk": 2048, "n_tokens": n, "splits": S,
                 "ctas": n * S, "cus": 256}
        points.append(kb.point(place, t["h8"], t["baseline"], labels=(L["h8"], L["baseline"]),
                               claim="a" if S > 1 else None, original=n in (32, 128), line=144))
        if S > 1:
            points.append(kb.point(place, t["h8"], t["h8_fence"], labels=(L["h8"], L["h8_fence"]), claim="a",
                                   line=138))
            points.append(kb.value(dict(place, what="fences"), [b - a for a, b in zip(t["h8"], t["h8_fence"])],
                                   what="h8_fence minus h8, us: an agent-scope release + acquire per arriving wave",
                                   line=138))
            points.append(kb.point(place, t["h8_zero"], t["h8"], labels=(L["h8_zero"], L["h8"]),
                                   claim=None, line=150))
    t16 = kb.Task(kb.schema_text(T16, workloads=[{"n_tokens": n, "n_slots": 65536} for n in H16_TOKENS]))
    k16 = {"h16": kb.load_impl(T16).run, "h16_nozero": kb.load_dir(os.path.join(HERE, "h16_nozero")).run}
    for n, case in zip(H16_TOKENS, t16.cases):
        S = _splits16(n)
        ref = _snr(t16, k16["h16"], case)
        s = _snr(t16, k16["h16_nozero"], case)
        assert s >= ref - 0.5, (n, s, ref)
        notes.append(f"h16 n{n}: SNR {ref:.1f} dB; bitwise diffs {_bitwise(t16, k16, case)}")
        arms = dict(k16)
        if n == 1:
            arms["h16_again"] = k16["h16"]
        t = kb.time_kernels(t16, case, arms)
        place = {"op": "dsa_sparse_mla_decode", "n_heads": 16, "topk": 2048, "n_tokens": n, "splits": S,
                 "ctas": n * S, "cus": 256}
        claim = {1: "a", 32: "tie", 256: "tie"}.get(n)
        points.append(kb.point(place, t["h16"], t["h16_nozero"], labels=(L["h16"], L["h16_nozero"]), claim=claim,
                               original=n in (1, 32, 256), line=150))
        if n == 1:
            points.append(kb.point(place, t["h16"], t["h16_again"], labels=(L["h16"], L["h16"] + " again"),
                                   control=True, line=150))
    return {"points": points, "finding": "; ".join(notes)}
