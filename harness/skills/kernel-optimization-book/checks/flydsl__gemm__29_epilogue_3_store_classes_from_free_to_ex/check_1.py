"""flydsl/gemm.md, epilogue §3 Store classes, line 362 (unmarked, no evidence id):

  "After `v_cvt_pk_bf16_f32`, storing the pair's high half needs `buffer_store_short_d16_hi`, which FlyDSL's buffer
   store cannot emit, so taking the high half of a packed pair costs one `v_lshrrev_b32`."

Two parts. (1) Codegen: compile, with FlyDSL's ISA dump, a minimal kernel that converts an fp32 pair with one
packed convert and stores the two bf16 halves to rows N apart, written three ways (fx.copy with BufferCopy16b,
rocdl.raw_ptr_buffer_store, fx.copy with UniversalCopy16b to a plain global view), and the delivered FlyDSL GEMM
gemm_n6144_k2048 at m = 1, 256, 4096 (its BufferCopy16b epilogue); count buffer_store_short(_d16_hi),
global_store_short_d16_hi and `v_lshrrev_b32 v, 16, v`. (2) Cost on AKLR's ruler: the buffer probe (cvt_pk +
shift + 2 short stores) against the global probe (cvt_pk + store_short + store_short_d16_hi, but 64-bit
address arithmetic) at 64K and 16M pairs, and a control.
"""
import json, os, subprocess, sys
sys.path.insert(0, "/exp")
import kbcheck as kb
import torch

META = {"order": "flydsl__gemm__29_epilogue_3_store_classes_from_free_to_ex", "page": "flydsl/gemm.md",
        "statements": [362]}
HERE = os.path.dirname(os.path.abspath(__file__))
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n6144_k2048/41a72a4141c9d3ef.json"
NAMES = {0: "BufferCopy16b copy atom", 1: "raw_ptr_buffer_store", 2: "UniversalCopy16b global store"}


def counts(*args):
    out = subprocess.run([sys.executable, os.path.join(HERE, "isa_counts.py"), *map(str, args)],
                         capture_output=True, text=True, timeout=600)
    return json.loads(out.stdout.strip().splitlines()[-1])


def run():
    points, notes = [], []
    for variant in (0, 1, 2):
        c = counts("probe", variant)
        assert c["ok"] is True, c
        place = {"op": "bf16_pair_store_probe", "store": NAMES[variant]}
        notes.append(f"{NAMES[variant]}: {c}")
        points.append(kb.value(place, [c["v_lshrrev_b32_16"]], what="v_lshrrev_b32 by 16 per high-half store",
                               claimed=1.0 if variant < 2 else None, unit="instructions", line=362, original=True))
        points.append(kb.value(place, [c["buffer_store_short_d16_hi"] + c["global_store_short_d16_hi"]],
                               what="store_short_d16_hi emitted", unit="instructions", line=362, original=True))
    for m in (1, 256, 4096):
        c = counts("impl", GEMM, m)
        notes.append(f"gemm n6144 k2048 m={m}: {c}")
        place = {"op": "gemm", "n": 6144, "k": 2048, "m": m, "kernel": "flydsl 41a72a41 BufferCopy16b epilogue"}
        points.append(kb.value(place, [c["buffer_store_short_d16_hi"]], what="buffer_store_short_d16_hi emitted",
                               unit="instructions", line=362))
        points.append(kb.value(place, [c["v_lshrrev_b32_16"]], what="v_lshrrev_b32 by 16", unit="instructions",
                               line=362))
        points.append(kb.value(place, [c["buffer_store_short"]], what="buffer_store_short", unit="instructions",
                               line=362))
        points.append(kb.value(place, [c["v_cvt_pk_bf16_f32"]], what="v_cvt_pk_bf16_f32", unit="instructions",
                               line=362))

    # cost on the ruler: the task only lends AKLR's graph clock
    sys.path.insert(0, os.path.join(HERE, "hi_store"))
    import kernel as K
    task = kb.Task(kb.schema_text(GEMM, workloads=[{"m": 1}]))
    for pairs in (1 << 16, 1 << 24):
        x = torch.randn(2 * pairs, device="cuda")
        ref = torch.cat([x[0::2], x[1::2]]).to(torch.bfloat16)
        outs = {}
        for v in (0, 2):
            outs[v] = torch.empty(2 * pairs, dtype=torch.bfloat16, device="cuda")
            K._launch(x, outs[v], pairs, v, torch.cuda.current_stream())
            torch.cuda.synchronize()
            assert torch.equal(outs[v], ref), f"variant {v} wrong at {pairs} pairs"
        s = torch.cuda.current_stream
        arms = {"buffer: cvt_pk + v_lshrrev + 2 buffer_store_short":
                    lambda: K._launch(x, outs[0], pairs, 0, s()),
                "global: cvt_pk + global_store_short + global_store_short_d16_hi":
                    lambda: K._launch(x, outs[2], pairs, 2, s()),
                "buffer (control copy)": lambda: K._launch(x, outs[0], pairs, 0, s())}
        t = kb.time_arms(task, arms)
        names = list(arms)
        place = {"op": "bf16_pair_store_probe", "pairs": pairs}
        points.append(kb.point(place, t[names[1]], t[names[0]], labels=(names[1], names[0]), claim=None,
                               line=362))
        if pairs == 1 << 24:
            points.append(kb.point(place, t[names[0]], t[names[2]], labels=(names[0], names[2]), control=True,
                                   line=362))
    return {"points": points, "notes": notes,
            "finding": "FlyDSL buffer stores (copy atom and raw intrinsic) never emit buffer_store_short_d16_hi; "
                       "a packed pair's high half goes through one v_lshrrev_b32 16, while a global store gets "
                       "global_store_short_d16_hi; the delivered GEMM's per-element epilogue instead converts each "
                       "element with its own v_cvt_pk_bf16_f32 (x, 0) and needs no shift."}
