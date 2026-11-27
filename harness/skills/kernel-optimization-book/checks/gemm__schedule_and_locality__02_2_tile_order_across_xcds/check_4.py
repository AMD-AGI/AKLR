"""gemm/schedule_and_locality.md §2, line 75 (E38):

"The hardware hands workgroup ids to the XCDs round-robin, so ids equal mod 8 share an XCD; `block_id % 8` names that
group, not the physical XCD, which varies with the stream (field, E38)."

Measured with a Triton probe (xccprobe/kernel.py) that writes s_getreg HW_REG_XCC_ID per workgroup: per launch, the
number of distinct values of (XCC_ID - workgroup id) mod 8 (1 = round-robin with one offset), and over launches the
number of distinct offsets (more than 1 = the offset moves). Launches on the null stream and 9 created streams, grids
of 4096 (a multiple of 8) and 4099 workgroups. No timing: the readings are counts (unit "count").
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "gemm__schedule_and_locality__02_2_tile_order_across_xcds", "page": "gemm/schedule_and_locality.md",
        "statements": [75]}
HERE = Path(__file__).resolve().parent


def run():
    import torch
    probe = kb.load_dir(HERE / "xccprobe")
    points, notes = [], []
    with kb.card():
        for grid in (4096, 4099):
            out = torch.zeros(grid, dtype=torch.int32, device="cuda")
            ids = torch.arange(grid, device="cuda", dtype=torch.int32)
            streams = [torch.cuda.current_stream()] + [torch.cuda.Stream() for _ in range(9)]
            per_launch, offsets, same_stream = [], [], []
            for rep in range(5):
                for s, stream in enumerate(streams):
                    with torch.cuda.stream(stream):
                        out.fill_(-1)
                        probe.run(out)
                        torch.cuda.synchronize()
                        assert int(out.min()) >= 0
                        seen = torch.unique((out - ids) % 8).tolist()
                        per_launch.append(float(len(seen)))
                        offsets.append(seen[0])
                        if s == 0:
                            same_stream.append(seen[0])
            notes.append(f"grid {grid}: offsets per launch (null stream first, 10 streams x 5) {offsets}")
            place = {"op": "xcc_probe", "grid": grid, "streams": 10, "launches": len(per_launch)}
            points.append(kb.value(place, per_launch, what="distinct (XCC_ID - wid) mod 8 within one launch",
                                   claimed=1, unit="count", tolerance_pct=0.0, original=grid == 4096, line=75))
            points.append(kb.value(place, [float(len(set(offsets)))],
                                   what="distinct offsets over all launches and streams", unit="count", line=75))
    return {"points": points, "notes": notes,
            "finding": "the XCC of a workgroup is (wid + offset) mod 8 with one offset per launch; the offset "
                       "differs between launches and streams (see notes)"}
