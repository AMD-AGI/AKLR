"""gemm/epilogue.md, section 1 "The facts that set the price", line 47 (E2, E3), inside a real GEMM:

  "Give each workgroup C column blocks that start and end on 128 B lines. The same bytes stored at a 144 B instead of
   a 128 B column pitch cost 2-3% at M=24-96 ..."

The evidence's kernel (bf16 GEMM N 18432 x K 1536, 72-column tiles) is delivered without sources, so it cannot be
varied. Here the same FlyDSL bf16 GEMM (p3A of /shared/ab_kernels, N 3072, K 1024; its own tiles: BN 96 at m 512,
BN 192 at m 4096, BN 256 at m 16384) writes the same C into two tensors: one whose base is 256 B aligned (as torch
allocates; every BN-column block starts on a 128 B line when BN * 2 B is a multiple of 128 B, which BN 96 is not:
half its blocks start mid-line), and a view of a larger buffer whose base sits 16 B past a line, so every block of
every row starts and ends 16 B off the lines. Row pitch, bytes and the kernel are the same; both outputs are checked
against the baseline.
"""
import os
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
META = {"order": "gemm__epilogue__01_1_the_facts_that_set_the_price", "page": "gemm/epilogue.md", "statements": [47]}
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
MIN_SNR_DB = 40.0
BN = {512: 96, 4096: 192, 16384: 256}

ALIGNED = "C base on a 128 B line"
SHIFTED = "C base 16 B off the lines (every block straddles)"


def run():
    import torch

    gemm = kb.load_dir(os.path.join(HERE, "p3a_store"))
    task = kb.Task(kb.schema_text(GEMM, axes={"n": 3072, "k": 1024},
                                  workloads=[{"m": 512}, {"m": 4096}, {"m": 16384}]))
    points = []
    for case in task.cases:
        m = int(case.split("=")[1])
        call = task.kernel_call(case)
        out = call["out"]
        assert out.data_ptr() % 256 == 0
        big = torch.empty(out.numel() + 64, dtype=out.dtype, device=out.device)
        shifted = big[8:8 + out.numel()].view(out.shape)  # 8 bf16 = 16 B past a 256 B aligned base
        assert shifted.data_ptr() % 128 == 16 and shifted.is_contiguous()
        call_s = dict(call, out=shifted)
        reference = task.contract.baseline.baseline(**task.api_call(case))
        expected = reference["out"] if hasattr(reference, "keys") else reference
        snrs = []
        for c in (call, call_s):
            c["out"].zero_()
            gemm.run(**c)
            torch.cuda.synchronize()
            diff = (c["out"].double() - expected.double())
            snr = 10 * torch.log10((expected.double() ** 2).sum() / (diff * diff).sum().clamp_min(1e-30)).item()
            assert snr > MIN_SNR_DB, (case, snr)
            snrs.append(snr)
        arms = {ALIGNED: lambda: gemm.run(**call), SHIFTED: lambda: gemm.run(**call_s)}
        if m == 4096:
            arms[ALIGNED + ", copy"] = lambda: gemm.run(**call)
        times = kb.time_arms(task, arms)
        place = {"op": "gemm", "n": 3072, "k": 1024, "m": m, "bn": BN[m], "c_mib": m * 3072 * 2 >> 20}
        points.append(kb.point(place, times[ALIGNED], times[SHIFTED], labels=(ALIGNED, SHIFTED), claim="a", line=47,
                               snr_db=snrs))
        if m == 4096:
            points.append(kb.point(place, times[ALIGNED], times[ALIGNED + ", copy"],
                                   labels=(ALIGNED, ALIGNED + ", copy"), control=True, line=47))
    return {"points": points, "finding": "a bf16 GEMM's C written 16 B off the 128 B lines against on them"}
