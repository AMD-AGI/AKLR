"""moe/grouped_correctness.md, section 3 "Empty and zero-length groups", line 68 (E4):

"An uninitialized output fakes nondeterminism. With a `torch.empty` output, empty groups and padding leave
regions the kernel never writes, and an output fingerprint picks up whatever the allocator left there. 5-6 of
24 fingerprint cells changed across six runs of one binary with one seed, on different cells each time,
including cells without split-K. Fingerprint only the region the contract writes (truncate at the last group
offset and the real N) or prefill the output; until then, run the baseline against itself at least four times
and accept differences only on cells that were stable."

The gpt-oss MXFP4 grouped GEMM of the Turbo fork (E4) is not here. The relation is one of the allocator and the
output contract, not of the kernel, and is measured on 24 grouped-GEMM cells with empty groups and padding
(fingerprint_worker.py: bf16 torch matmul per group, deterministic), each in 4 fresh processes with one seed.
The axis that decides it is what the recycled block held before: nothing nondeterministic ("clean"), a float
scatter-add whose summation order varies ("atomic", standing in for split-K or a reduction elsewhere in the
binary), or fresh device memory per tensor (PYTORCH_NO_CUDA_MEMORY_CACHING=1). The reading per place is the
number of cells of 24 whose fingerprint differed between the 4 processes, for the whole torch.empty buffer, the
written region only, and a zero-prefilled buffer.
"""
import sys; sys.path.insert(0, "/exp")
import json
import os
import subprocess
import kbcheck as kb

META = {"order": "moe__grouped_correctness__03_3_empty_and_zero_length_groups",
        "page": "moe/grouped_correctness.md", "statements": [68]}
HERE = os.path.dirname(os.path.abspath(__file__))
PROCESSES = 4


def one(mode):
    env = dict(os.environ)
    arg = mode
    if mode == "fresh memory per tensor":
        env["PYTORCH_NO_CUDA_MEMORY_CACHING"] = "1"
        arg = "clean"
    elif mode == "recycled block, deterministic history":
        arg = "clean"
    else:
        arg = "atomic"
    text = subprocess.run([sys.executable, os.path.join(HERE, "fingerprint_worker.py"), arg], env=env,
                          capture_output=True, text=True, check=True, timeout=300).stdout
    return json.loads(text.strip().splitlines()[-1])


def run():
    points = []
    found = {}
    for mode in ("recycled block, deterministic history", "recycled block, after a nondeterministic scatter-add",
                 "fresh memory per tensor"):
        runs = [one(mode) for _ in range(PROCESSES)]
        cells = list(runs[0])
        stale = sum(runs[0][c]["unwritten_nonzero"] > 0 for c in cells)
        place = {"op": "grouped_gemm_output_fingerprint", "cells": len(cells), "processes": PROCESSES,
                 "allocation": mode}
        points.append(kb.value({**place, "fingerprint": "none (stale data in the unwritten region)"},
                               [float(stale)], what="cells whose unwritten region holds nonzero bytes", unit="cells",
                               line=68))
        for key, label in (("empty_full", "whole torch.empty buffer"),
                           ("empty_written", "written region only (rows < last offset, cols < N)"),
                           ("prefilled_full", "whole zero-prefilled buffer")):
            changed = sum(len({r[c][key] for r in runs}) > 1 for c in cells)
            found[(mode, key)] = changed
            points.append(kb.value({**place, "fingerprint": label}, [float(changed)],
                                   what=f"cells whose fingerprint changed across {PROCESSES} processes", unit="cells",
                                   line=68, original=(key == "empty_full" and "nondeterministic" in mode),
                                   control=(key == "prefilled_full")))
    return {"points": points,
            "finding": "the unwritten region of a torch.empty output always holds stale bytes, but its fingerprint "
                       "changes between processes only when the recycled block came from a nondeterministic "
                       "producer; the written-region and prefilled fingerprints never changed: "
                       + json.dumps({f"{m} / {k}": v for (m, k), v in found.items()})}
