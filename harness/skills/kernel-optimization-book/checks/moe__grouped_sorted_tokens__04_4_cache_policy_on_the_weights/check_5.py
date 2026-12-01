"""moe/grouped_sorted_tokens.md § 4 "Cache policy on the weights", line 200 (E45 part).

line 200 (E45): "In a microbenchmark, 4-byte `nt` loads whose lines were split across 4 waves sent 1.5–2.1× the
TCP→TCC requests and ran 3–27% slower; read as whole lines by one load they gained up to 10%: the load width does not
decide it." E45: "each 128 B line read whole by one load 0.901 alone ...; split across 4 waves 1.272 ..." (nt / default
per round, `buffer_load_dword` microbenchmark, HIP, rocprofv3).

Arms: nt_micro/kernel.py, a FlyDSL streaming kernel (1024 workgroups of 4 waves, every dword of a 512 MiB buffer read
once by a 4-byte buffer load, xor-reduced per thread), the loads cached (cache modifier 0) or non-temporal (2), each
128 B line read whole by one wave's load or split 32 B a wave across the 4 waves. Timed on kbcheck's ruler (CUDA
graph, cache flushed before each call); the TCP→TCC request counts E45 read with rocprofv3 are not read here.
Also at 64 MiB (fits the 256 MiB MALL; the flush empties it before each call).
"""
import sys

sys.path.insert(0, "/exp")
from pathlib import Path

import kbcheck as kb

META = {"order": "moe__grouped_sorted_tokens__04_4_cache_policy_on_the_weights",
        "page": "moe/grouped_sorted_tokens.md", "statements": [200]}

HERE = Path(__file__).resolve().parent
CLOCK = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_shuffled_16x16_model_dim6144_n_experts33_"
         "topk9_inter_dim2048/fa7e6f02d24a4982.json")


def run():
    import torch

    mod = kb.load_dir(HERE / "nt_micro")
    task = kb.Task(kb.schema_text(CLOCK, workloads=[{"n_tokens": 16}]))  # its clock only
    points = []
    for mib in (512, 64):
        src = None
        arms = {}
        for split in (0, 1):
            for cache in (0, 2):
                fn = mod.make(split, cache, mib, src)
                src = fn.src
                arms[(split, cache)] = fn
        want = mod.reference(src)
        with kb.card():
            for key, fn in arms.items():
                out = fn().view(mod.GRID, 256)
                got = out[:, 0].clone()
                for j in range(1, 256):
                    got ^= out[:, j]
                torch.cuda.synchronize()
                if not torch.equal(got, want):
                    raise RuntimeError(f"{mib} MiB {key}: wrong xor")
        named = {f"{'split' if s else 'whole'} {'nt' if c else 'cached'}": fn for (s, c), fn in arms.items()}
        if mib == 512:
            named["whole cached (again)"] = named["whole cached"]
        T = kb.time_arms(task, named)
        place = {"op": "stream 4-byte buffer loads", "bytes_mib": mib, "workgroups": 1024, "waves": 4}
        points.append(kb.point({**place, "lines": "whole by one load"}, T["whole nt"], T["whole cached"],
                               labels=("4 B loads nt, lines whole", "4 B loads cached, lines whole"),
                               claim="a", original=False, line=200))
        points.append(kb.point({**place, "lines": "split across 4 waves"}, T["split nt"], T["split cached"],
                               labels=("4 B loads nt, lines split", "4 B loads cached, lines split"),
                               claim="b", original=False, line=200))
        if "whole cached (again)" in T:
            points.append(kb.point(place, T["whole cached"], T["whole cached (again)"],
                                   labels=("whole cached", "whole cached, same arm"), control=True, line=200))
    return {"points": points, "finding": "4-byte nt against cached loads, lines whole or split across waves"}
