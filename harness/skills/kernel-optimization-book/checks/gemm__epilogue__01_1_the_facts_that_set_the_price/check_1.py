"""gemm/epilogue.md, section 1 "The facts that set the price", on a store-only microbenchmark (stores/kernel.py):

  L39 "In a 16x16 accumulator tile, a lane holds 4 consecutive rows of one column ... A naive bf16 store therefore
       writes 16 lanes x 2 B = 32 B per request."  (no evidence)
  L42 "The gfx950 write request is 64 B ... pairing two columns into one dword already reaches the request floor.
       Wider stores only save instructions."  (E1)
  L47 "Give each workgroup C column blocks that start and end on 128 B lines ... the same bytes stored at a 144 B
       instead of a 128 B column pitch cost 2-3%"  (E2, E3)
  L52 "Pairing pays 64 B / (W x 2 B) for a W-wide fragment. For 32-wide MFMA fragments, the scalar store already
       covers 64 B, so pairing has no request savings left there."  (E4, E5)

The counter (TCP_TCC_WRITE_REQ) cannot be read in this container: rocprofv3 aborts on `import torch` (LLVM option
registered twice). What is measured is the time relation each statement implies, on kbcheck's cold-cache graph
ruler: the same bytes written by wave stores whose lanes form runs of L lanes x W bytes ("16-wide fragment" = runs of
16 lanes, as an MFMA 16x16 tile's 16 neighbouring columns; "32-wide" = runs of 32 lanes), at two sizes of C:
2 MiB (inside the 4 MiB L2), 16 and 64 MiB (inside the 256 MiB MALL) and 512 MiB (beyond it). Row pitch 4096 B.
Pairs of equal W (equal store-instruction count) isolate the run length (the request) from the instruction count.
"""
import os
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
META = {"order": "gemm__epilogue__01_1_the_facts_that_set_the_price", "page": "gemm/epilogue.md",
        "statements": [39, 42, 47, 52]}
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
P = 4096

# label -> (W bytes per lane, L lanes per run, CB column-block stride in bytes, OFF shift of every block in bytes)
ARMS = {
    "scalar bf16, 16-lane runs (32 B)": (2, 16, 32, 0),
    "paired dword, 16-lane runs (64 B)": (4, 16, 64, 0),
    "paired dword, 16-lane runs (64 B), copy": (4, 16, 64, 0),
    "dwordx2, 16-lane runs (128 B)": (8, 16, 128, 0),
    "dwordx4, 16-lane runs (256 B)": (16, 16, 256, 0),
    "dwordx4, 4-lane runs (64 B)": (16, 4, 64, 0),
    "scalar bf16, 32-lane runs (64 B)": (2, 32, 64, 0),
    "paired dword, 32-lane runs (128 B)": (4, 32, 128, 0),
    "paired dword 128 B blocks at 144 B pitch": (4, 32, 144, 0),
    "dwordx4 8-lane 128 B blocks at 128 B pitch": (16, 8, 128, 0),
    "dwordx4 8-lane 128 B blocks at 144 B pitch": (16, 8, 144, 0),
    "dwordx4 8-lane 128 B blocks, contiguous, shifted 16 B off the lines": (16, 8, 128, 16),
}
# (line, arm a, arm b, claim)
PAIRS = [
    # same instruction count, 64 B runs against 32 B runs: what a 32 B segment costs over a 64 B one
    (39, "scalar bf16, 32-lane runs (64 B)", "scalar bf16, 16-lane runs (32 B)", "a"),
    # same instruction count, 128 B runs against 64 B runs: a 128 B request would make the 128 B runs faster
    (42, "paired dword, 32-lane runs (128 B)", "paired dword, 16-lane runs (64 B)", "tie"),
    (42, "dwordx4 8-lane 128 B blocks at 128 B pitch", "dwordx4, 4-lane runs (64 B)", "tie"),
    (47, "dwordx4 8-lane 128 B blocks at 128 B pitch", "dwordx4 8-lane 128 B blocks, contiguous, shifted 16 B off the lines", "a"),
    (39, "paired dword, 16-lane runs (64 B)", "scalar bf16, 16-lane runs (32 B)", "a"),
    (52, "paired dword, 32-lane runs (128 B)", "scalar bf16, 32-lane runs (64 B)", "tie"),
    (42, "paired dword, 16-lane runs (64 B)", "dwordx2, 16-lane runs (128 B)", "tie"),
    (42, "paired dword, 16-lane runs (64 B)", "dwordx4, 16-lane runs (256 B)", "tie"),
    (47, "paired dword, 32-lane runs (128 B)", "paired dword 128 B blocks at 144 B pitch", "a"),
    (47, "dwordx4 8-lane 128 B blocks at 128 B pitch", "dwordx4 8-lane 128 B blocks at 144 B pitch", "a"),
]


def run():
    K = kb.load_dir(os.path.join(HERE, "stores"))
    import torch

    task = kb.Task(kb.schema_text(GEMM, axes={"n": 896, "k": 7168}, workloads=[{"m": 1}]))
    points = []
    for total in (2 << 20, 16 << 20, 64 << 20, 512 << 20):
        grid = max(128, total >> 16)
        arms = {}
        for label, (W, L, CB, OFF) in ARMS.items():
            fn, c = K.make(W, L, CB, P, total, grid, OFF)
            c.zero_()
            fn()
            torch.cuda.synchronize()
            written = int((c.view(torch.int16) != 0).sum()) * 2  # every arm writes nonzero halves...
            expect = total if W == 2 else total // 2  # ...f32 1.0 has one zero bf16 half per word
            assert written == expect, (label, written, expect)
            arms[label] = fn
        times = kb.time_arms(task, arms)
        mib = total >> 20
        for line, a, b, claim in PAIRS:
            place = {"op": "c_store", "c_bytes_mib": mib, "row_pitch_b": P, "arm_b": b}
            points.append(kb.point(place, times[a], times[b], labels=(a, b), claim=claim, line=line))
        a = "paired dword, 16-lane runs (64 B)"
        points.append(kb.point({"op": "c_store", "c_bytes_mib": mib, "row_pitch_b": P, "arm_b": "control"},
                               times[a], times[a + ", copy"], labels=(a, a + ", copy"), control=True, line=42))
    return {"points": points, "finding": "store-only kernel: time of the same bytes by store width, run length "
                                         "and 128 B vs 144 B column-block pitch"}
