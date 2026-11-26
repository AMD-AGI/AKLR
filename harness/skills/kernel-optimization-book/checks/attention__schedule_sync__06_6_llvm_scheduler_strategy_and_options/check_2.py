"""attention/schedule_sync.md §6 "LLVM scheduler strategy and options", lines 137 and 135 (on a decode body), plus the
final-ISA facts of every arm of check_1 and check_2.

L137: "LLVM's SLP vectorizer packs independent scalar f32 FMAs and multiplies into v_pk_fma_f32 and v_pk_mul_f32; the
LLVM option slp-threshold=100000 keeps them scalar. That is no general win: on a HIP decode loop of about 100 VGPRs
without spills the threshold alone was 6-11% slower in three of four cells (E51). (E46) With the softmax exponent
rewritten as one scalar fma per score, together with the threshold: 0 packed ops on the main path, +6.85% on an fp8
MLA decode at 256 VGPRs with 29 spills (the threshold's own share unpriced)."
L135: "On other hand-scheduled bodies no strategy paid ... Price strategies per body."

E46's op is here: the delivered dense fp8 MLA decode (96 heads, page size 1, d 576/512), as delivered now: it already
carries E46's rewrite exp2(fma(s, scale2, -m)) and sets no LLVM option (242 VGPRs, no spill on this stack). Arms
(make_variants.py), each its own folder:
  dec_base      delivered: rewrite, default SLP
  dec_slp       rewrite + slp-threshold=100000            (E46's kept arm)
  dec_norw      exponent written back as exp2(s*scale2 - m), default SLP (E46's 'before', minus later changes)
  dec_norw_slp  no rewrite + slp-threshold=100000         (the threshold alone, E51's relation)
  dec_mmc_post  delivered + max-memory-clause + post-RA scheduling
  dec_ilp       delivered + max-ilp
Places are read from each case string (task.cases is sorted: (8, 4096) comes before (8, 112431)).
Each arm is held to the delivered arm's SNR against AKLR's baseline (within 1 dB) before timing. E51's HIP decode loop is
not on this machine."""
import os, sys, tempfile
sys.path.insert(0, "/exp")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kbcheck as kb
import common as C
import isa as ISA

META = {"order": "attention__schedule_sync__06_6_llvm_scheduler_strategy_and_options",
        "page": "attention/schedule_sync.md", "statements": [137, 135, 132]}

PLACES = [(8, 112431), (48, 112431), (112, 112431), (8, 4096)]
ARMS = {
    "base": "MLA decode, fma exponent, default SLP (delivered)",
    "slp": "MLA decode, fma exponent + slp-threshold=100000",
    "norw": "MLA decode, mul-sub exponent, default SLP",
    "norw_slp": "MLA decode, mul-sub exponent + slp-threshold=100000",
    "mmc_post": "MLA decode + max-memory-clause + post-RA sched",
    "ilp": "MLA decode + max-ilp",
}


def run():
    points, notes = [], []
    # final ISA of every arm (one small launch each in a child process with FlyDSL's IR dump)
    isa = ISA.isa(tempfile.mkdtemp(prefix="isa6_"), [f"dec_{v}" for v in ARMS] +
                  ["fa8_base", "fa8_maxocc", "fa8_mmc_post", "fa8_mmc", "fa8_ilp", "fa8_iterilp", "fa8_slp"])
    flat = {v: list(r.values())[0] for v, r in isa.items()}
    for v, r in flat.items():
        notes.append(f"{v}: {r}")
    ip = {"op": "isa", "what": "final ISA"}
    for v in ("fa8_maxocc", "fa8_slp", "fa8_mmc_post", "fa8_ilp", "fa8_iterilp"):
        points.append(kb.value(dict(ip, kernel="aiter flydsl fp8 dualwave fwd", arm=v), 
                               [1.0 if flat[v]["opcode_md5"] == flat["fa8_base"]["opcode_md5"] else 0.0],
                               what="opcode sequence identical to the deployed options, 1=yes", unit="bool",
                               claimed=(1.0 if v == "fa8_maxocc" else None), line=132))
    for v in ARMS:
        r = flat[f"dec_{v}"]
        points.append(kb.value(dict(ip, kernel="mla decode fp8 96 heads", arm=v), [float(r["pk_fma"] + r["pk_mul"] + r["pk_add"])],
                               what="v_pk_fma/mul/add_f32 in the final ISA (both kernels of the launch)", unit="ops",
                               claimed=None, line=137))
    for v in ("fa8_base", "fa8_slp"):
        r = flat[v]
        points.append(kb.value(dict(ip, kernel="aiter flydsl fp8 dualwave fwd", arm=v), [float(r["pk_fma"] + r["pk_mul"] + r["pk_add"])],
                               what="v_pk_fma/mul/add_f32 in the final ISA", unit="ops", claimed=None, line=137))

    kernels = {v: kb.load_dir(os.path.join(HERE, f"dec_{v}")) for v in ARMS}
    task = C.dec_task(PLACES)
    for case in task.cases:
        # task.cases is sorted by the schema, not in PLACES' order: read the place from the case string
        axes = dict(kv.split("=") for kv in case.split(","))
        b, w = int(axes["batch"]), int(axes["table_width"])
        ref = None
        for v in ARMS:
            acc = kb.accuracy(task, kernels[v].run, case)
            snr = min(x.get("snr_db", -1e9) for x in acc.values())
            notes.append(f"b{b} w{w} {v} snr {snr:.1f} dB")
            ref = snr if ref is None else ref
            assert snr > 20 and snr >= ref - 1.0, (case, v, acc)
        runs = {v: kernels[v].run for v in ARMS}
        runs["base_again"] = kb.load_dir(os.path.join(HERE, "dec_base")).run
        t = kb.time_kernels(task, case, runs)
        place = {"op": "mla_decode", "batch": b, "table_width": w, "n_pages": 760149, "n_heads": 96,
                 "query_length": 1, "page_size": 1, "kv": "fp8"}
        orig = (w == 112431)
        n = lambda v: ARMS[v]
        points.append(kb.point(place, t["base"], t["base_again"], labels=(n("base"), n("base") + " [2nd label]"),
                               control=True, line=137))
        # E46: rewrite + threshold beat the version before (+6.85%)
        points.append(kb.point(place, t["norw"], t["slp"], labels=(n("norw"), n("slp")), claim="b", original=orig, line=137))
        # the threshold's own share with the rewrite in place (E46 left it unpriced)
        points.append(kb.point(place, t["base"], t["slp"], labels=(n("base"), n("slp")), claim=None, line=137))
        # E51's relation: the threshold alone (no rewrite) is slower
        points.append(kb.point(place, t["norw"], t["norw_slp"], labels=(n("norw"), n("norw_slp")), claim="a", line=137))
        # the rewrite alone under default SLP
        points.append(kb.point(place, t["norw"], t["base"], labels=(n("norw"), n("base")), claim=None, line=137))
        # L135: strategies on another hand-built body do not pay
        for v in ("mmc_post", "ilp"):
            points.append(kb.point(place, t["base"], t[v], labels=(n("base"), n(v)), claim="a", line=135))
    return {"points": points, "notes": notes,
            "finding": "SLP threshold, exponent rewrite and LLVM strategies on the delivered fp8 MLA decode; see verdict lines"}
