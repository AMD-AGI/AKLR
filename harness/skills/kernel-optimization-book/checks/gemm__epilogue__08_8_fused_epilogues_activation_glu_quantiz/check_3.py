"""gemm/epilogue.md § 8, line 324 (E28): "An MXFP4 dGELU + dual-quant epilogue cost 101.9 us inside the GEMM. The
standalone quantizer took 100.8 us, so the fusion broke even. The epilogue inherited the GEMM's one workgroup per CU,
which dropped its achieved bandwidth from 4.3 to 2.9 TB/s by the record's account."

The Flux MXFP4 dgrad GEMM of E28 is not on this machine. The general relation (a fused epilogue's tax inside the GEMM,
fused minus bare GEMM, against the standalone pass it replaces) is measured on p3A (/shared/ab_kernels/p3A, bf16 GEMM
N 3072 K 1024, one workgroup per CU) with a SiLU epilogue (silu/, written by make_silu.py) against p3A followed by
torch's in-place SiLU over the bf16 output.
"""
import os
import statistics
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__epilogue__08_8_fused_epilogues_activation_glu_quantiz", "page": "gemm/epilogue.md",
        "statements": [324]}
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
HERE = os.path.dirname(os.path.abspath(__file__))
MS = [512, 2048, 8192, 16384]


def run():
    import torch
    import torch.nn.functional as F

    task = kb.Task(kb.schema_text(GEMM, axes={"n": 3072, "k": 1024}, workloads=[{"m": m} for m in MS]))
    bare = kb.load_dir(os.path.join(HERE, "fma0"))  # p3A as delivered (make_variants.py 0)
    fused = kb.load_dir(os.path.join(HERE, "silu"))
    points, notes = [], []
    for case in task.cases:
        m = int(case.split("=")[1])
        call = task.kernel_call(case)
        call2 = dict(call, out=torch.empty_like(call["out"]))
        call3 = dict(call, out=torch.empty_like(call["out"]))
        # the fused output against the bare GEMM's output put through torch's SiLU, same inputs
        bare.run(**call)
        fused.run(**call2)
        torch.cuda.synchronize()
        ref = F.silu(call["out"].float()).to(torch.bfloat16).double()
        got = call2["out"].double()
        snr = 10 * torch.log10((ref * ref).sum() / ((got - ref) ** 2).sum().clamp_min(1e-30)).item()
        assert snr > 40, (case, snr)
        loose = torch.empty_like(call["out"])
        arms = {
            "p3A, bf16 out (bare GEMM)": lambda: bare.run(**call),
            "p3A, bf16 out (bare GEMM, copy)": lambda: bare.run(**call),
            "p3A with SiLU fused in the epilogue": lambda: fused.run(**call2),
            "p3A, then a standalone SiLU pass": lambda: (bare.run(**call3), F.silu(call3["out"], inplace=True)),
            "standalone SiLU pass alone": lambda: F.silu(loose, inplace=True),
        }
        t = kb.time_arms(task, arms, rounds=16)
        place = {"op": "gemm", "n": 3072, "k": 1024, "m": m, "epilogue": "SiLU bf16",
                 "out_mib": round(m * 3072 * 2 / 2**20, 1), "kernel": "p3A bf16 one tile per WG"}
        b = t["p3A, bf16 out (bare GEMM)"]
        points.append(kb.point(place, b, t["p3A, bf16 out (bare GEMM, copy)"], control=True, line=324,
                               labels=("p3A, bf16 out (bare GEMM)", "p3A, bf16 out (bare GEMM, copy)")))
        # E28: the fusion broke even (fused = unfused chain)
        points.append(kb.point(place, t["p3A with SiLU fused in the epilogue"], t["p3A, then a standalone SiLU pass"],
                               labels=("p3A with SiLU fused in the epilogue", "p3A, then a standalone SiLU pass"),
                               claim="tie", line=324))
        tax = [f - x for f, x in zip(t["p3A with SiLU fused in the epilogue"], b)]
        alone = t["standalone SiLU pass alone"]
        points.append(kb.value(place, tax, what="epilogue tax: fused minus bare GEMM", line=324))
        points.append(kb.value(place, alone, what="standalone SiLU pass", line=324))
        points.append(kb.value(place, [x / y for x, y in zip(tax, alone)], unit="ratio", claimed=101.9 / 100.8,
                               what="tax over standalone pass", tolerance_pct=10.0, line=324))
        notes.append(f"m={m}: bare {statistics.median(b):.2f}, fused {statistics.median(t['p3A with SiLU fused in the epilogue']):.2f}, "
                     f"unfused {statistics.median(t['p3A, then a standalone SiLU pass']):.2f}, silu alone {statistics.median(alone):.2f} us; snr {snr:.0f} dB")
    return {"points": points, "finding": "; ".join(notes)}
