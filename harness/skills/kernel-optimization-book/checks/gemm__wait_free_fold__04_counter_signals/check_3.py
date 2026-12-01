"""gemm/wait_free_fold.md, section Counter-signals, line 211 (E2):
"A pairwise tree in fixed order does not help: each level waits for its own stores to be acknowledged, and the splits
of a tile finish close together, so the last split pays every level. It was no faster than the flat fold at m=128 and
1.7-2.9% slower at m=32, 64, 256 and 512 (field, E2)."

E2's kernel is the N 6144 x K 16384 counter-fold GEMM; its tree arm is not delivered. Arms here:
  ctr_*   the delivered gemm_n6144_k16384/bcdd859c59f09017 source (shape constants set; m <= 256 row added):
          flat fold, the last split to arrive reads the other SPLIT-1 planes
  tree_*  the same source with the flat fold replaced by a fixed-order pairwise tree: per level, s_waitcnt vmcnt(0)
          and a barrier, an agent-scope add on the node's counter, the second split of a pair adds the other
          half's plane (left + right), publishes the sum packed in the pair's left plane and climbs
At m <= 64 the kernel runs split 4 (2 levels), at m 65-256 split 8 (3 levels).
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "gemm__wait_free_fold__04_counter_signals", "page": "gemm/wait_free_fold.md", "statements": [211]}
HERE = Path(__file__).resolve().parent
DELIVERED = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n6144_k16384/bcdd859c59f09017.json"
PLACES = {(6144, 16384): [32, 64, 128, 256], (6144, 4096): [64, 128], (3072, 8192): [128]}
FLAT = "flat fold, last arriver reads all other planes"
TREE = "fixed-order pairwise tree, node counter per level"


def run():
    points, notes = [], []
    for (n, k), ms in PLACES.items():
        task = kb.Task(kb.schema_text(DELIVERED, axes={"n": n, "k": k}, workloads=[{"m": m} for m in ms]))
        flat = kb.load_dir(HERE / f"ctr_n{n}_k{k}")
        tree = kb.load_dir(HERE / f"tree_n{n}_k{k}")
        for case in task.cases:
            m = int(case.split("=")[1])
            ref = kb.accuracy(task, flat.run, case)["out"]
            acc = kb.accuracy(task, tree.run, case)["out"]
            notes.append(f"n{n} k{k} m{m} flat snr {ref['snr_db']:.1f} dB, tree {acc.get('snr_db')}")
            # the tree repacks its intermediate sums to 24 bits: held to the flat fold's SNR less 3 dB
            if not (acc.get("nonfinite_match") and acc.get("snr_db", 0) >= ref["snr_db"] - 3.0):
                notes.append(f"n{n} k{k} m{m}: tree fails the bound, not timed")
                continue
            arms = {"flat": flat.run, "tree": tree.run}
            if (n, k, m) == (6144, 16384, 128):
                arms["flat2"] = flat.run
            times = kb.time_kernels(task, case, arms)
            place = {"op": "gemm", "n": n, "k": k, "m": m, "splits": 4 if m <= 64 else 8}
            points.append(kb.point(place, times["flat"], times["tree"], labels=(FLAT, TREE),
                                   claim="tie" if m == 128 else "a", original=(n, k) == (6144, 16384)))
            if "flat2" in times:
                points.append(kb.point(dict(place, control=1), times["flat"], times["flat2"],
                                       labels=(FLAT, FLAT + " (again)"), control=True))
    return {"points": points, "notes": notes,
            "finding": "fixed-order pairwise tree vs flat last-arriver fold on the N6144 K16384 counter-fold kernel"}
