"""flydsl/kernels/flydsl_kernel_library.md § MoE (grouped GEMM), line 205 (unmarked):
"`_w{n}` waves per EU, which only pads LDS to 160 KiB / (n + 1) + 1 bytes so that at most n workgroups share a CU
(`mixed_moe_gemm_2stage_common.py:341-348`): it caps no registers. The `rocdl.waves_per_eu` attribute is set only on
heterogeneous-B (FHMoE) builds ..."

Arms: stage 1 of the delivered Kimi-K3 SiTUv2 fused MoE a4476f79 (MXFP8 x MXFP4, 896 experts, top-16, model 3584,
inter 384; its sources carry their own copy of aiter's mixed_moe_gemm_2stage_common.py with the same padding code),
its _plan patched to one stage-1 waves_per_eu at a time. Two stage-1 tiles: 32x128x256 (tokens 128) and
64x128x256 with A read just in time (tokens 2732). Each build is compiled in a fresh process with FlyDSL's ISA dump
on (isa_probe.py) and its final ISA read: .vgpr_count, .group_segment_fixed_size (LDS), scratch. If `_w{n}` capped
registers as the attribute would (512 / n VGPRs per lane), n = 8 would give at most 64 VGPRs. Then the whole call
is timed with stage-1 waves 1 against 4 (tile 32) and 1 against 3 (tile 64, the delivered value), to show what the
padding does to time; the same arm twice is the control.
"""
import sys; sys.path.insert(0, "/exp")
import json, math, os, subprocess, tempfile
import kbcheck as kb

META = {"order": "flydsl__kernels__flydsl_kernel_library__08_moe_grouped_gemm",
        "page": "flydsl/kernels/flydsl_kernel_library.md", "statements": [205]}
HERE = os.path.dirname(os.path.abspath(__file__))
IMPL = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
        "fused_moe_situv2_act_quant8_gate_up_interleaved_model_dim3584_n_experts896_topk16_inter_dim384/"
        "a4476f79f5fc47c8.json")
BUILDS = {128: (1, 2, 4, 8), 2732: (1, 3, 8)}
TIMED = {128: (1, 4), 2732: (1, 3)}
TILE = {128: "32x128x256", 2732: "64x128x256 a_jit"}


def probe(tokens, waves):
    out = subprocess.run([sys.executable, os.path.join(HERE, "isa_probe.py"), "stage1", str(tokens), str(waves)],
                         capture_output=True, text=True, timeout=600)
    for line in out.stdout.splitlines():
        if line.startswith("ISA_PROBE "):
            (facts,) = json.loads(line[10:]).values()
            return facts
    raise RuntimeError(out.stdout[-2000:] + out.stderr[-3000:])


def schema(tokens):
    raw = json.loads(open(IMPL).read())
    raw["workloads"] = [{"axes": {"n_tokens": n}, "scalars": {"beta": 4.0, "linear_beta": 25.0}} for n in tokens]
    raw["kernel"] = {"language": "flydsl", "targets": raw["kernel"]["targets"], "entry_point": "kernel.py::run",
                     "sources": []}
    contract = kb.registry().for_schema_json(raw)
    point = contract.point_from_json(raw, raw["workloads"][0]["axes"])
    return contract.narrow(point, workloads=raw["workloads"], kernel=raw["kernel"]).schema_text()


def variant(waves):
    mod = kb.load_dir(kb.unpack_impl(IMPL, tempfile.mkdtemp(prefix=f"w{waves}_")))
    plan = mod._plan

    def patched(t, i):
        bm, s1, s2 = plan(t, i)
        return bm, {**s1, "waves_per_eu": waves}, s2
    mod._plan = patched
    return mod


def snr(task, ref_run, run, case):
    import torch
    with kb.card():
        call = task.kernel_call(case)
        ref_run(**call); torch.cuda.synchronize()
        ref = call["out"].double().clone()
        call["out"].zero_()
        run(**call); torch.cuda.synchronize()
        got = call["out"].double()
    if not bool(torch.isfinite(got).all()):
        return -math.inf
    noise = float(((got - ref) ** 2).sum())
    return math.inf if noise == 0 else 10 * math.log10(float((ref * ref).sum()) / noise)


def run():
    points, notes = [], []
    for tokens, ws in BUILDS.items():
        facts = {w: probe(tokens, w) for w in ws}
        for w, f in facts.items():
            notes.append(f"tokens {tokens} tile {TILE[tokens]} w{w}: {f}")
            place = {"op": "fused_moe", "stage": 1, "model_dim": 3584, "n_experts": 896, "topk": 16,
                     "inter_dim": 384, "n_tokens": tokens, "stage1_tile": TILE[tokens], "waves_per_eu": w}
            pad = 160 * 1024 // (w + 1) + 1
            points.append(kb.value(place, [float(f["lds"])], what=f"stage-1 LDS bytes (pad floor {pad})",
                                   unit="bytes", line=205, pad_floor=pad, at_least_pad=f["lds"] >= pad))
            points.append(kb.value(place, [float(f["vgpr"])], what="stage-1 VGPRs per lane", unit="regs",
                                   line=205, cap_if_attribute=512 // w, scratch=f["scratch"]))
    task = kb.Task(schema(tuple(TIMED)))
    delivered = kb.load_impl(IMPL)
    for case in task.cases:
        tokens = int(case.split("=")[1])
        lo, hi = TIMED[tokens]
        a, b = variant(lo), variant(hi)
        for w, m in ((lo, a), (hi, b)):
            s = snr(task, delivered.run, m.run, case)
            notes.append(f"{case} w{w}: SNR {s:.1f} dB against the delivered kernel")
            if s < 40:
                raise RuntimeError(f"w{w} at {case} off the delivered output: {s:.1f} dB")
        la = f"stage-1 _w{lo}: LDS padded to 1 workgroup per CU"
        lb = f"stage-1 _w{hi}: LDS padded to {hi} workgroups per CU"
        t = kb.time_kernels(task, case, {la: a.run, lb: b.run, "again": b.run})
        place = {"op": "fused_moe", "stage": 1, "model_dim": 3584, "n_experts": 896, "topk": 16, "inter_dim": 384,
                 "n_tokens": tokens, "stage1_tile": TILE[tokens]}
        points.append(kb.point(place, t[la], t[lb], labels=(la, lb), claim=None, line=205))
        points.append(kb.point(place, t[lb], t["again"], labels=(lb, lb + " (again)"), control=True, line=205))
    return {"points": points, "notes": notes,
            "finding": "stage-1 _w{n}: LDS read in the ISA vs the pad floor, VGPRs vs the 512/n cap an attribute "
                       "would impose, and the whole call's time at two paddings"}
