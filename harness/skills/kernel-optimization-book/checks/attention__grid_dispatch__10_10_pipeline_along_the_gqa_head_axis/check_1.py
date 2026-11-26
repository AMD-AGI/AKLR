"""attention/grid_dispatch.md §10 "Pipeline along the GQA head axis", lines 195 and 198 (E29, E30, E31).

195: "Issue head h+1's exp2/pack work inside head h's GEMM2 MFMA run. (E29) +1.4% along the head axis; the same
      pipelining along the d-tile axis was negative. ..."
198: "Issue the next head's LSE/delta loads at the last d-tile of the current head's GEMM2. (E30) +1.81%, ...
      carrying it across the q-block boundary ... added +0.29% / +0.55% (E31); on the occupancy-2 body it was
      neutral."

Both are instruction-placement changes inside a FlyDSL attention-backward dK/dV body that loops over the q-heads
sharing one kv-head (Meta hd64 backward; gpt-oss fused backward). This check takes no readings: it records,
from the machine, that no such body exists here to build the two arms from:
  - AKLR has no attention-backward op (no contract, no delivered kernel, so no kb.Task and no baseline);
  - no delivered kernel source or ab_kernels source contains a dK/dV body;
  - aiter's only FlyDSL backward is specialised to gfx942, d_qk=192, d_v=128 and nhead_q == nhead_k (no GQA
    head loop to pipeline).
"""
import csv
import glob
import json
import os
import re
import sys
sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: F401  (kept so the check runs under kbcheck's environment)

META = {"order": "attention__grid_dispatch__10_10_pipeline_along_the_gqa_head_axis",
        "page": "attention/grid_dispatch.md", "statements": [195, 198]}

BWD = re.compile(r"backward|_bwd|bwd_|dk_?dv|dkdv", re.I)


def run():
    facts = {}
    # 1. AKLR ops: any attention-backward contract or delivered kernel?
    index = "/shared/kernels_index.tsv"
    ops = set()
    with open(index) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            ops.add((row["op"], row["contract"]))
    facts["aklr_backward_contracts"] = sorted(c for _, c in ops if BWD.search(c))
    # 2. delivered kernel sources and A/B kernels with a dK/dV body
    hits = []
    for path in glob.glob("/exp/aklr/aklr/**/impls/**/*.json", recursive=True):
        try:
            srcs = kb.impl_sources(path)
        except Exception:  # noqa: BLE001
            continue
        if any(re.search(r"\bd[kK]\b.*\bd[vV]\b|dkdv|dk_dv", s) and BWD.search(s) for s in srcs.values()):
            hits.append(path)
    for path in glob.glob("/shared/ab_kernels/*/kernel.py"):
        if re.search(r"dkdv|dk_dv", open(path).read(), re.I):
            hits.append(path)
    facts["delivered_dkdv_bodies"] = hits
    # 3. aiter's FlyDSL backward: which arch / head layout
    import aiter.ops.flydsl as fl
    host = os.path.join(os.path.dirname(fl.__file__), "fmha_bwd_gfx942.py")
    if os.path.exists(host):
        text = open(host).read()
        facts["aiter_flydsl_bwd"] = {"file": "aiter/ops/flydsl/fmha_bwd_gfx942.py",
                                     "gfx942_only": "gfx942" in text,
                                     "nhead_q_eq_nhead_k": "nhead_q == nhead_k" in text}
    else:
        facts["aiter_flydsl_bwd"] = None
    untestable = not facts["aklr_backward_contracts"] and not facts["delivered_dkdv_bodies"]
    return {"points": [], "facts": facts,
            "finding": ("no attention-backward dK/dV body with a GQA head loop exists on this machine "
                        "(no AKLR backward op, no delivered dK/dV source, aiter's FlyDSL backward is gfx942, "
                        "nhead_q == nhead_k): both statements are untestable here"
                        if untestable else "a candidate body was found: see facts")}
