"""What the time above the byte bound is at m 64-256, N 896 x K 7168; order structure__gemm_small_m_n896_k7168,
statement 4: "Both kernels read 7.0-11.9 us at m 64-256 against a byte bound of 2.1-2.6 us: what the time above
the bound is (the fold, the store, the loads of B not overlapping, the K split) and which change removes most of it."

Floor on this ruler: p1B's ring at m 1 (B's 12.8 MB read once, nothing else of note) at the same N x K.
Arms at m 64 and 256, each one knob of p1A's table (copy beside this file):
  tile N width (how often A is re-read: N / TN times) and tile M height, at the table's split and fold
  K-split depth (how many partials a tile folds)
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "structure__gemm_small_m_n896_k7168", "page": "gemm/small_m.md", "statements": [4]}
HERE = Path(__file__).resolve().parent
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
N, K = 896, 7168
# (TM, TN, S, R, WM, WN, BM, PK, CF, FOLD, MAP)
TABLE = {64: (64, 32, 8, 8, 4, 2, 1, 2, 4, 1, 0), 256: (64, 64, 4, 7, 4, 2, 1, 2, 4, 2, 1)}
VARIANTS = {
    64: {"p1A 64x64 tile, split 8 (A re-read 14x, 112 WGs + pad)": (64, 64, 8, 8, 4, 2, 1, 2, 4, 1, 0),
         "p1A 64x32 tile, split 4 (224 -> 112 WGs + pad)": (64, 32, 4, 8, 4, 2, 1, 2, 4, 1, 0)},
    256: {"p1A 64x32 tile, split 4 (A re-read 28x, 448 WGs)": (64, 32, 4, 7, 4, 2, 1, 2, 4, 2, 1),
          "p1A 128x64 tile, split 4 (A re-read 14x, 112 WGs)": (128, 64, 4, 6, 4, 2, 1, 2, 4, 2, 1),
          "p1A 64x64 tile, split 8 (448 WGs)": (64, 64, 8, 7, 4, 2, 1, 2, 4, 2, 1)},
}
A_LABEL = {64: "p1A table: 64x32 tile, split 8, splits on one XCD (A re-read 28x, 224 WGs)",
           256: "p1A table: 64x64 tile, split 4, splits over XCDs, arrival counter (A re-read 14x, 224 WGs)"}


def variant(m, cfg):
    mod = kb.load_dir(HERE / "p1A")
    mod._SR_CONFIG[m] = cfg
    mod._launcher.cache_clear()
    return mod


def run():
    points, notes = [], []
    ring = kb.load_dir(HERE / "p1B")
    p1a = kb.load_dir(HERE / "p1A")
    task = kb.Task(kb.schema_text(GEMM, axes={"n": N, "k": K}, workloads=[{"m": 1}, {"m": 64}, {"m": 256}]))
    floor = kb.time_kernels(task, "m=1", {"ring": ring.run, "ring_again": ring.run})
    place1 = {"op": "gemm", "n": N, "k": K, "m": 1}
    points.append(kb.value(place1, floor["ring"], what="floor: p1B ring at m 1 (B read once)", line=4,
                           claimed=round(N * K * 2 / 6.5e6, 2), tolerance_pct=10.0))
    points.append(kb.point(place1, floor["ring"], floor["ring_again"], labels=("p1B ring m 1", "p1B ring m 1 (again)"),
                           control=True, line=4))
    for m in (64, 256):
        case = f"m={m}"
        place = {"op": "gemm", "n": N, "k": K, "m": m}
        arms = {"table": p1a}
        for name, cfg in VARIANTS[m].items():
            try:
                mod = variant(m, cfg)
                acc = kb.accuracy(task, mod.run, case)["out"]
                notes.append(f"{case} {name} snr {acc['snr_db']:.1f} dB")
                assert acc["snr_db"] > 40, acc
                arms[name] = mod
            except Exception as error:  # noqa: BLE001
                notes.append(f"{case} {name} failed: {type(error).__name__}: {str(error)[:200]}")
        t = kb.time_kernels(task, case, {name: mod.run for name, mod in arms.items()})
        bound = (N * K + m * K + m * N) * 2 / 6.5e6
        points.append(kb.value(place, t["table"], what="p1A time (its table)", line=4, claimed=round(bound, 2)))
        for name in arms:
            if name != "table":
                points.append(kb.point(place, t["table"], t[name], labels=(A_LABEL[m], name), line=4))
    return {"points": points, "notes": notes,
            "finding": "p1A at m 64, 256 against its own tile and split-depth changes, and the m-1 floor"}
