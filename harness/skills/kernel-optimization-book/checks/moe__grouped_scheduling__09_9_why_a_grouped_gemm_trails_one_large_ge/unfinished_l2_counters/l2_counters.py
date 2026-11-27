"""Run under rocprofv3 --pmc by check_2.py: each arm of check_1 once per repeat, the L2 (and MALL) flushed by a
1 GiB write before each call, inside kb.quiet() so the pad issues nothing meanwhile. Writes the dispatch order
(which _msplit dispatches belong to which arm) to the JSON file named by argv[1]."""
import json
import sys
from pathlib import Path
sys.path.insert(0, "/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import kbcheck as kb
import grouped as gr

PLACES = [(8, 2048, 2048), (8, 8192, 1024), (4, 16384, 4096), (32, 512, 2048), (64, 128, 2048)]
REPEATS = 3


def main(out):
    flush = torch.empty(2 ** 30, dtype=torch.uint8, device="cuda")
    manifest = []
    for G, per, nk in PLACES:
        prob = gr.MSplit([per] * G, nk, nk, seed=G + per)
        T, tpg = prob.T, prob.T // G
        arms = {"one launch, group-major order": [gr.identity(range(T))],
                "one launch, groups interleaved by GROUP_M band": [gr.interleave(G, tpg, 2 * prob.tiles_per_mblock)],
                "per-group launches": [list(range(g * tpg, (g + 1) * tpg)) for g in range(G)]}
        perms = {k: [torch.tensor(p, dtype=torch.int32, device="cuda") for p in v] for k, v in arms.items()}
        for k, ps in perms.items():          # compile/warm outside the counted repeats
            for p in ps:
                gr._msplit[(len(p),)](prob.x, prob.w, prob.y, p, prob.tg, prob.tm0, prob.tm1, prob.tn0, prob.N,
                                      prob.K, BM=gr.BM, BN=gr.BN, BK=gr.BK, num_warps=8, num_stages=2)
        torch.cuda.synchronize()
        for r in range(REPEATS):
            for k, ps in perms.items():
                with kb.quiet():
                    flush.fill_(r + 1)
                    for p in ps:
                        gr._msplit[(len(p),)](prob.x, prob.w, prob.y, p, prob.tg, prob.tm0, prob.tm1, prob.tn0,
                                              prob.N, prob.K, BM=gr.BM, BN=gr.BN, BK=gr.BK, num_warps=8,
                                              num_stages=2)
                    torch.cuda.synchronize()
                manifest.append({"G": G, "per": per, "nk": nk, "arm": k, "repeat": r, "dispatches": len(ps),
                                 "warm": False})
        manifest.insert(len(manifest) - REPEATS * len(perms),
                        {"G": G, "per": per, "nk": nk, "arm": "warm", "dispatches": sum(len(v) for v in perms.values()),
                         "warm": True})
        del prob
        torch.cuda.empty_cache()
    Path(out).write_text(json.dumps(manifest))


if __name__ == "__main__":
    main(sys.argv[1])
