"""moe/grouped_group_mapping.md, section 7, line 220 (E18):
"Clamp a record count at zero whenever a tile offset is subtracted from it (a signed max, FP8:3442-3451). For an
empty group, `M_g × stride − tile_offset` is negative; the descriptor builder reads it as unsigned, saturates at
`0xFFFFFFFF`, and the loads are no longer bounded. They silently return whatever is mapped past the group
(another group's rows, or the next tensor in the same allocation) and fault only where the address is unmapped."

Turbo's kernel is not on this machine; the relation is the buffer descriptor's, measured with one wave of
grouped_desc.hip `empty_group`: base = the empty group's start, num_records = 0*stride - tile_off (tile_off =
256 B) as int32 read unsigned (unclamped) or max(0, .) (clamped); lane i loads 2 bytes at tile_off + dist + 2i.
  in-process: inside a 64 MiB allocation of a [4096, 8192] 16-bit tensor (nonzero hash per element), empty group at
    row 256, and into a second tensor carved from the same allocation; fraction of the 64 loads that returned the
    bytes stored there (unclamped) / returned 0 (clamped).
  child processes (probe_fault.py): a 4 MiB tensor alone in its process (the torch caching allocator gives a
    request under 10 MiB a 20 MiB segment, so its first 16 MiB past are mapped), empty group at its end, dist past it; the child's
    exit status says whether the GPU faulted (its GPU core dump goes to a temp dir and is deleted).
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb
import json, os, shutil, subprocess, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gd

META = {"order": "moe__grouped_group_mapping__07_7_64_bit_group_bases_32_bit_in_tile_offs",
        "page": "moe/grouped_group_mapping.md", "statements": [220]}
STRIDE, ROWS, EMPTY_AT, TILE_OFF = 8192, 4096, 256, 256


def run():
    import torch
    L = gd.lib()
    points = []
    x = torch.zeros(ROWS * STRIDE, dtype=torch.int16, device="cuda")       # 64 MiB
    assert L.launch_fill(x.data_ptr(), ROWS, STRIDE) == 0
    base_off = EMPTY_AT * STRIDE * 2
    host = x.view(torch.uint16).cpu() if hasattr(torch, "uint16") else x.cpu()
    out = torch.zeros(64, dtype=torch.int16, device="cuda")
    nrec = torch.zeros(1, dtype=torch.int32, device="cuda")
    for dist in (256, 65536, 1 << 20, 16 << 20, 56 << 20):
        start = (base_off + TILE_OFF + dist) // 2
        want = x[start:start + 64]
        for clamp in (0, 1):
            out.zero_()
            assert L.launch_empty(x.data_ptr(), base_off, 0, TILE_OFF, dist, clamp, out.data_ptr(), nrec.data_ptr()) == 0
            frac = float((out == want).float().mean()) if not clamp else float((out == 0).float().mean())
            place = {"op": "grouped_gemm", "m_g": 0, "row_stride": STRIDE, "tile_offset_bytes": TILE_OFF,
                     "distance_bytes": dist, "where": "inside a 64 MiB allocation (later groups' rows)",
                     "record_count": "clamped max(0, .)" if clamp else "unclamped int32 read unsigned"}
            points.append(kb.value(place, [frac], what="fraction of loads returning the data mapped there" if not clamp
                                   else "fraction of loads returning 0", claimed=1.0, unit="fraction", line=220,
                                   original=dist == 256, num_records=int(nrec.item()) & 0xFFFFFFFF))
    # the next tensor in the same allocation: a 4 MiB tensor and a second one right after it, carved from one buffer
    buf = torch.empty(8 << 20, dtype=torch.uint8, device="cuda")
    a, b = buf[:4 << 20].view(torch.int16), buf[4 << 20:].view(torch.int16)
    a.zero_(); b.fill_(0x3C3C)
    for clamp in (0, 1):
        out.zero_()
        assert L.launch_empty(a.data_ptr(), 4 << 20, 0, TILE_OFF, 4096, clamp, out.data_ptr(), nrec.data_ptr()) == 0
        frac = float((out == 0x3C3C).float().mean()) if not clamp else float((out == 0).float().mean())
        place = {"op": "grouped_gemm", "m_g": 0, "tile_offset_bytes": TILE_OFF, "distance_bytes": 4096,
                 "where": "next tensor in the same allocation",
                 "record_count": "clamped max(0, .)" if clamp else "unclamped int32 read unsigned"}
        points.append(kb.value(place, [frac], what="fraction of loads returning the next tensor's data" if not clamp
                               else "fraction of loads returning 0", claimed=1.0, unit="fraction", line=220))
    del x, buf, a, b
    torch.cuda.synchronize()
    # past a lone 4 MiB allocation, in child processes (a GPU fault kills its process)
    for dist, clamp in ((256, 0), (2 << 20, 0), (64 << 20, 0), (1 << 30, 0), (1 << 30, 1)):
        tmp = tempfile.mkdtemp(prefix="kbcheck_fault_")
        try:
            env = dict(os.environ, KBCHECK_NO_TRACER="1", HSA_COREDUMP_PATTERN=os.path.join(tmp, "core.%p"))
            done = subprocess.run([sys.executable, str(HERE / "probe_fault.py"), str(4 << 20), str(dist), str(clamp)],
                                  cwd=tmp, env=env, capture_output=True, text=True, timeout=180)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        lines = [l for l in done.stdout.splitlines() if l.startswith("{")]
        got = json.loads(lines[-1]) if done.returncode == 0 and lines else None
        place = {"op": "grouped_gemm", "m_g": 0, "tile_offset_bytes": TILE_OFF, "distance_bytes": dist,
                 "where": "past a 4 MiB torch tensor alone in its process (torch places it in a 20 MiB segment)",
                 "record_count": "clamped max(0, .)" if clamp else "unclamped int32 read unsigned"}
        points.append(kb.value(place, [0.0 if got else 1.0], what="GPU memory fault (1) or none (0)",
                               claimed=None, unit="fault", line=220, exit_status=done.returncode,
                               loads_nonzero=None if got is None else got["nonzero"]))
    return {"points": points, "finding": "unclamped, the empty group's descriptor (num_records 2^32-256) returns "
            "whatever is mapped up to 56 MiB past the group and the next tensor's data; clamped, every load returns 0; "
            "past a lone allocation see the fault points."}


if __name__ == "__main__":
    for p in run()["points"]:
        print(json.dumps({k: p.get(k) for k in ("place", "what", "median", "num_records", "exit_status", "loads_nonzero")}))
