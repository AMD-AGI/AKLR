"""flydsl/attention.md, schedule_sync §7 Hazards, line 191 (unmarked, no evidence id):
"In v0.3.2 `rocdl.cvt_pk_bf16_f32` is inline asm. An f32 -> bf16 `.to(fx.BFloat16)` on a scalar or a 2-element
vector lowers to the same `v_cvt_pk_bf16_f32` as an ordinary instruction; prefer it."

Kernel: the delivered FlyDSL mla_prefill (dual-wave fp8 FMHA, n_heads 12, qk 192, v 128), whose epilogue and
split combine pack O with rocdl.cvt_pk_bf16_f32 (66 sites in the final ISA). Arms:
  - delivered: rocdl.cvt_pk_bf16_f32 (llvm inline asm)
  - mla_tobf16: the same kernel with every rocdl.cvt_pk_bf16_f32(a, b) replaced by
    Vec.from_elements([a, b], Float32).to(BFloat16).bitcast(Int32)   (2-element vector)
  - mla_tobf16_scalar: the same, with two scalar Float32(x).to(BFloat16) packed into a 2-vector
Part 1 (ISA, via isa_dump.py in a subprocess with FLYDSL_DUMP_IR and a fresh cache): counts of v_cvt_pk_bf16_f32,
inline-asm blocks, s_nop, instructions, fptrunc in LLVM IR. Part 2: paired timing of delivered vs .to at 5 shapes
along n_q (epilogue work) and n_kv (main-loop work: the epilogue's share is largest at small n_kv), plus a control.
"""
import json, os, subprocess, sys, tempfile
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__attention__14_schedule_sync_7_hazards", "page": "flydsl/attention.md", "statements": [191]}
HERE = os.path.dirname(os.path.abspath(__file__))
T = ("/exp/aklr/aklr/plugins/aiter/provider/mla_prefill/impls/flydsl/mla_prefill_varlen_lse_prefix_no_causal_n_heads12_"
     "qk_head_dim192_v_head_dim128/e3e815430c8593a9.json")
PLACES = [{"n_q": 3072, "n_kv": 66048, "n_offsets": 2}, {"n_q": 7680, "n_kv": 33792, "n_offsets": 2},
          {"n_q": 4096, "n_kv": 4096, "n_offsets": 2}, {"n_q": 1024, "n_kv": 1024, "n_offsets": 2},
          {"n_q": 8192, "n_kv": 2048, "n_offsets": 2}]
ARMS = {"delivered (rocdl.cvt_pk_bf16_f32 inline asm)": "delivered",
        ".to(BFloat16) on 2-vector": os.path.join(HERE, "mla_tobf16"),
        ".to(BFloat16) on two scalars": os.path.join(HERE, "mla_tobf16_scalar")}


def isa_counts(src):
    out = subprocess.run([sys.executable, os.path.join(HERE, "isa_dump.py"), src, tempfile.mkdtemp()],
                         capture_output=True, text=True, timeout=600)
    line = [l for l in out.stdout.splitlines() if l.startswith("ISA_JSON ")]
    if not line:
        raise RuntimeError(out.stdout[-2000:] + out.stderr[-2000:])
    return json.loads(line[0][len("ISA_JSON "):])


def run():
    points, isa = [], {}
    place0 = {"op": "mla_prefill", "n_heads": 12, "qk_head_dim": 192, "v_head_dim": 128}
    for label, src in ARMS.items():
        isa[label] = c = isa_counts(src)
        for what in ("v_cvt_pk_bf16_f32", "asm_blocks", "s_nop", "instructions", "llvm_fptrunc"):
            points.append(kb.value(dict(place0, arm=label), [float(c[what])], what=f"final ISA count: {what}",
                                   unit="count", line=191, original=True))
    task = kb.Task(kb.schema_text(T, workloads=PLACES))
    asm = kb.load_impl(T)
    to = kb.load_dir(ARMS[".to(BFloat16) on 2-vector"])
    for case in task.cases:
        axes = dict(kv.split("=") for kv in case.split(","))
        place = dict(place0, **{k: int(v) for k, v in axes.items()})
        acc_a, acc_t = kb.accuracy(task, asm.run, case), kb.accuracy(task, to.run, case)
        assert acc_t["output"]["snr_db"] >= acc_a["output"]["snr_db"] - 0.1, (case, acc_a, acc_t)
        control = place["n_q"] == 3072
        kernels = {"to": to.run, "asm": asm.run}
        if control:
            kernels["asm_again"] = asm.run
        t = kb.time_kernels(task, case, kernels)
        points.append(kb.point(place, t["to"], t["asm"], labels=(".to(BFloat16) 2-vector cvt (no inline asm)",
                                                                  "rocdl.cvt_pk_bf16_f32 inline asm"),
                               claim=None, original=control, line=191,
                               snr_db={"to": acc_t["output"]["snr_db"], "asm": acc_a["output"]["snr_db"]}))
        if control:
            points.append(kb.point(place, t["asm"], t["asm_again"], labels=("inline asm", "inline asm again"),
                                   control=True, line=191))
    d, v = isa["delivered (rocdl.cvt_pk_bf16_f32 inline asm)"], isa[".to(BFloat16) on 2-vector"]
    return {"points": points, "isa": isa,
            "finding": (f"Both forms give {d['v_cvt_pk_bf16_f32']} vs {v['v_cvt_pk_bf16_f32']} v_cvt_pk_bf16_f32; "
                        f"the .to form removes {d['asm_blocks'] - v['asm_blocks']} inline-asm blocks and "
                        f"{d['s_nop'] - v['s_nop']} s_nop; timing per place in points.")}
