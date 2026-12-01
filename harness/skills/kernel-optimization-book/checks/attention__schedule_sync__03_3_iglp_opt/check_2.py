"""attention/schedule_sync.md §3 `iglp_opt`, timing of the arms.

line 73: "One strategy per region. Position inside the region and repeated calls compile byte-identically; the only
choices are which regions get a call and which id." (E5)  -> here: does the call pay at all (iglp_opt(1) vs none),
and does a second call in the step's other region (the exp + PV block, strategy 3) change the time.
line 77: "`iglp_opt` and `sched_group_barrier` drive the same LLVM mutation. Where a hand recipe plus fences already
interleaved exps, adding `iglp_opt(2)` gained nothing; replacing a working `iglp_opt` with hand groups started 0.9%
behind." (E6, E2)

The evidence's kernels (gpt-oss D=64 attention forward/backward of another project) are not on this machine. The
relations are measured on the delivered FlyDSL MLA-prefill short-sequence kernel (causal, D_qk 192, D_v 128), whose
every non-diagonal step calls iglp_opt(1); the arms (make_variants.py, folders under arms/) change only that line.
Arms whose final ISA is byte-identical to another (check_1) are not timed twice.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "attention__schedule_sync__03_3_iglp_opt", "page": "attention/schedule_sync.md", "statements": [73, 77]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/mla_prefill/impls/flydsl/mla_prefill_varlen_n_heads12_qk_head_dim192_v_head_dim128/f11f028bedd82c4a.json"
ARMS = {
    "iglp_opt(1) in the S region (delivered)": "iglp1",
    "no iglp_opt": "none",
    "hand groups copying strategy 1: 36x{DS 2, MFMA 1}": "hand_mirror1",
    "hand groups naming every class: 12x{MFMA 1, DS 2, TRANS 1, VALU 2}": "hand_named",
    "hand groups naming every class + iglp_opt(1)": "hand_named_iglp1",
    "iglp_opt(1) in S region + iglp_opt(3) in exp/PV region": "iglp1_pv3",
}
PLACES = [(12, 893, True), (12, 128, False), (12, 512, False), (12, 1024, False), (64, 893, False)]
MIN_SNR = 26.0   # the delivered kernel reads 26.7 dB against the baseline at every place here


def run():
    points, notes = [], []
    kernels = {label: kb.load_dir(HERE / "arms" / folder) for label, folder in ARMS.items()}
    base = "iglp_opt(1) in the S region (delivered)"
    for heads, n_q, original in PLACES:
        axes = {"n_heads": heads} if heads != 12 else {}
        task = kb.Task(kb.schema_text(TEMPLATE, axes=axes, workloads=[{"n_q": n_q, "n_kv": n_q, "n_offsets": 2}]))
        case = task.cases[0]
        for label, k in kernels.items():
            snr = kb.accuracy(task, k.run, case)["output"]["snr_db"]
            assert snr >= MIN_SNR, (label, case, snr)
        runs = {label: k.run for label, k in kernels.items()}
        runs["delivered, second label"] = kernels[base].run
        t = kb.time_kernels(task, case, runs)
        place = {"op": "mla_prefill_varlen", "n_heads": heads, "qk_head_dim": 192, "v_head_dim": 128,
                 "n_q": n_q, "n_kv": n_q, "causal": True, "path": "short_attn (one sequence <= 1024 rows)"}
        points.append(kb.point(place, t[base], t["delivered, second label"], labels=(base, "same arm"),
                               control=True, line=77))
        # 77b: replacing a working iglp_opt with hand groups is slower (claim: iglp arm a faster)
        for hand in ("hand groups copying strategy 1: 36x{DS 2, MFMA 1}",
                     "hand groups naming every class: 12x{MFMA 1, DS 2, TRANS 1, VALU 2}"):
            points.append(kb.point(place, t[base], t[hand], labels=(base, hand), claim="a",
                                   original=False, line=77))
        # 77a: adding iglp_opt on top of a hand recipe gains nothing (claim: tie)
        points.append(kb.point(place, t["hand groups naming every class: 12x{MFMA 1, DS 2, TRANS 1, VALU 2}"],
                               t["hand groups naming every class + iglp_opt(1)"],
                               labels=("hand groups naming every class", "same + iglp_opt(1)"), claim="tie",
                               line=77))
        # 73: which regions get a call is a choice that matters: none vs the call, a second region's call
        points.append(kb.point(place, t[base], t["no iglp_opt"], labels=(base, "no iglp_opt"), claim=None, line=73))
        points.append(kb.point(place, t[base], t["iglp_opt(1) in S region + iglp_opt(3) in exp/PV region"],
                               labels=(base, "+ iglp_opt(3) in exp/PV region"), claim=None, line=73))
    return {"points": points, "finding": "iglp_opt(1) against no call, hand sched_group_barrier recipes and a "
                                         "second region's call on the delivered MLA-prefill short kernel"}
