"""attention/schedule_sync.md §3 `iglp_opt`, the final ISA of the arms (no timing).

line 73: "One strategy per region. Position inside the region and repeated calls compile byte-identically; the only
choices are which regions get a call and which id. A software-pipelining change that merged two regions destroyed
the exp interleave of `iglp_opt(3)`: 32 exps became one bare run, `lgkmcnt(0)` 53 -> 119." (E5)
line 77: "`iglp_opt` and `sched_group_barrier` drive the same LLVM mutation." (E6, E2)

On the delivered FlyDSL MLA-prefill short-sequence kernel (iglp_opt(1) at the head of every non-diagonal step), each
arm under arms/ (make_variants.py) is compiled in its own process with FLYDSL_DEBUG_DUMP_ASM (isa_dump.py), run
once against the baseline, and its final ISA hashed (exact text; registers renamed) and counted per basic block.
A value of 1 = byte-identical to the reference arm named in `what`, 0 = not.
"""
import sys; sys.path.insert(0, "/exp")
import json, subprocess
from pathlib import Path
import kbcheck as kb

META = {"order": "attention__schedule_sync__03_3_iglp_opt", "page": "attention/schedule_sync.md", "statements": [73, 77]}
HERE = Path(__file__).resolve().parent
ARMS = ["iglp1", "iglp1_twice", "iglp1_moved", "none", "iglp0", "iglp2", "iglp3", "hand_mirror1",
        "hand_mirror1_iglp1", "hand_named", "hand_named_iglp1", "iglp1_pv1", "iglp1_pv3", "iglp1_cut"]
SAME = [  # (line, arm, reference arm, what the statement says: 1 identical / 0 different / None nothing)
    (73, "iglp1_twice", "iglp1", 1), (73, "iglp1_moved", "iglp1", 1),
    (73, "none", "iglp1", 0), (73, "iglp1_pv1", "iglp1", None), (73, "iglp1_pv3", "iglp1", None),
    (73, "iglp1_cut", "iglp1", None), (73, "iglp0", "iglp1", None), (73, "iglp2", "iglp3", None),
    (73, "iglp2", "none", None),
    (77, "hand_mirror1", "iglp1", 1), (77, "hand_mirror1", "iglp2", None), (77, "hand_mirror1_iglp1", "iglp1", None),
    (77, "hand_named_iglp1", "iglp1", None), (77, "hand_named_iglp1", "hand_named", None),
]


def isa(arm, n_q):
    out = subprocess.run([sys.executable, str(HERE / "isa_dump.py"), str(HERE / "arms" / arm), str(n_q)],
                         capture_output=True, text=True, timeout=600)
    line = [l for l in out.stdout.splitlines() if l.startswith("{")]
    assert line, out.stderr[-2000:]
    return json.loads(line[-1])


def run():
    points, table = [], {}
    for n_q in (893, 128):
        place = {"op": "mla_prefill_varlen", "n_heads": 12, "qk_head_dim": 192, "v_head_dim": 128, "n_q": n_q,
                 "causal": True, "path": "short_attn", "ruler": "final ISA (FLYDSL_DEBUG_DUMP_ASM)"}
        d = {arm: isa(arm, n_q) for arm in ARMS}
        for arm, r in d.items():
            assert r["accuracy"]["output"]["snr_db"] >= 26.0, (arm, r["accuracy"])
            loop = max(r["blocks[label,mfma,exp,ds_read,max_bare_exp_run,lgkmcnt0]"], key=lambda b: (b[1] == 12, b[3]))
            table[f"{n_q}:{arm}"] = {k: r[k] for k in ("sha_exact", "sha_regnorm", "vgpr", "lgkmcnt0", "s_nop")}
            table[f"{n_q}:{arm}"]["blocks"] = r["blocks[label,mfma,exp,ds_read,max_bare_exp_run,lgkmcnt0]"]
            points.append(kb.value({**place, "arm": arm}, [float(loop[5])],
                                   what="s_waitcnt lgkmcnt(0) in the loop's S-MFMA block", unit="count", line=73))
            exp_block = [b for b in r["blocks[label,mfma,exp,ds_read,max_bare_exp_run,lgkmcnt0]"] if b[1] == 8]
            if exp_block:
                points.append(kb.value({**place, "arm": arm}, [float(exp_block[0][4])],
                                       what="longest run of v_exp with no MFMA between, loop's exp+PV block",
                                       unit="count", line=73))
        for line_no, arm, ref, claimed in SAME:
            same = float(d[arm]["sha_exact"] == d[ref]["sha_exact"])
            points.append(kb.value({**place, "arm": arm}, [same], what=f"final ISA byte-identical to {ref} (1 yes, 0 no; statement says "
                                   f"{ {1: 'yes', 0: 'no', None: 'nothing'}[claimed]})", unit="1=yes", line=line_no))
    return {"points": points, "table": table,
            "finding": "position and repetition of iglp_opt(1) in its region are byte-identical; a hand recipe copying "
                       "strategy 1's groups compiles like iglp_opt(2)/(3) (which do not fire here), not like iglp_opt(1)"}
