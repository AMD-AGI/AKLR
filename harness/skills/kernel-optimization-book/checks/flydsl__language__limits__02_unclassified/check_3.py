"""flydsl/language/limits.md, section "Unclassified", line 114 (E19, E20, E21), what the split costs in time:

"A 16-byte LDS load declared 4- or 8-byte aligned is split. At an address with a runtime offset, alignment 4 gave
two `ds_read2_b32` ... 16 one `ds_read_b128` ... Build `vector.LoadOp(..., alignment=16)` yourself ... On two
fused-MoE C-shuffle epilogues this cut `SQ_LDS_BANK_CONFLICT` 4.2x and 4.9x (field, E21)."

The page gives the ISA change and a counter; an author acts on it for time. Probe kernel lds_bw.py (LDS-read
bound: 64 16-byte loads per thread at a runtime-offset address, 256 threads a workgroup), built twice: llvm.load
alignment 16 (ds_read_b128) and 4 (2 x ds_read2_b32; the ISA of each is checked in check_1's line-114 points and
was read here: 64 ds_read_b128 / 128 ds_read2_b32). Places: lane stride 16 B (consecutive lanes read consecutive
16-byte words, the C-shuffle pattern) and 32 B; 2048 workgroups (8 a CU, throughput) and 256 (1 a CU, latency).
The kernel time is read on AKLR's ruler with the rms_norm task's clock (a ruler only: the arms are the probe's).
Control: the alignment-4 arm under two labels.
"""
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

META = {"order": "flydsl__language__limits__02_unclassified", "page": "flydsl/language/limits.md", "statements": [114]}
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
RULER = "/exp/aklr/aklr/plugins/aiter/provider/rms_norm/impls/triton/rmsnorm_hidden_size6144/bda995cb29a0eb2b.json"


def run():
    import torch
    import lds_bw

    task = kb.Task(kb.schema_text(RULER, workloads=[{"n_tokens": 4}]))
    pts, notes = [], []
    for stride in (16, 32):
        for blocks in (2048, 256):
            a16, y16 = lds_bw.build(16, stride, 64, blocks)
            a4, y4 = lds_bw.build(4, stride, 64, blocks)
            a16(); a4(); torch.cuda.synchronize()
            same = bool(torch.equal(y16, y4))
            assert same, "the two alignments' outputs differ"
            arms = {"align16": a16, "align4": a4}
            if blocks == 2048 and stride == 16:
                arms["align4_again"] = a4
            t = kb.time_arms(task, arms)
            place = {"op": "lds_read_probe", "lane_stride_bytes": stride, "workgroups": blocks, "reads_per_thread": 64}
            pts.append(kb.point(place, t["align16"], t["align4"],
                                labels=("alignment 16: ds_read_b128", "alignment 4: 2 x ds_read2_b32"),
                                claim="a", line=114))
            if "align4_again" in t:
                pts.append(kb.point(place, t["align4"], t["align4_again"],
                                    labels=("alignment 4", "alignment 4 (same arm)"), control=True, line=114))
            notes.append(f"stride {stride} wg {blocks}: " + ", ".join(f"{k} {sorted(v)[len(v)//2]:.2f}us" for k, v in t.items()))
    return {"points": pts, "finding": " | ".join(notes)}
