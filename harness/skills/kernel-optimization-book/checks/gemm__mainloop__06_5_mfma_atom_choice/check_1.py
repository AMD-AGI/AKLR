"""gemm/mainloop.md § 5. MFMA atom choice.

  l.274 "bf16 MFMA atoms: race 16x16x32 and 32x32x16 on the target kernel and ruler, including at the power cap. ...
  (field, E18) In one bf16 grouped GEMM with 256x256 tiles at the power cap, the swap [32x32x16 -> 16x16x32] ...
  cut the Down projection's dispatch time 10.8% ... race both atoms rather than prefer one."
  l.283 "Rank atoms on wall time and energy, never on utilization counters."

E18's kernel (Primus-Turbo's grouped bf16 forward GEMM, gpt-oss-20b MoE) is not on this machine. The relation it
states (the 16x16x32 atom beats 32x32x16 in an 8-wave 256x256 bf16 tile at large M) is raced here on one delivered
FlyDSL bf16 GEMM mainloop (gemm_n6144_k1536, d98f240e6ff6c6bb, whose builder has the MFMA32 knob), N and K freed in
atom/kernel.py, the same tile, stages, warps and K depth in both arms; only the atom changes. Dense GEMMs at the
expert shape of E18 (M 4096 per expert = 131072 / 32, K 2816 for 2880) stand in for the grouped one.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "gemm__mainloop__06_5_mfma_atom_choice", "page": "gemm/mainloop.md", "statements": [274, 283]}

TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n6144_k1536/d98f240e6ff6c6bb.json"
HERE = Path(__file__).resolve().parent

T256 = (256, 256, 64, 2, 2, 4)      # 8 waves, 256x256 tile: E18's tile
T128 = (128, 128, 64, 2, 2, 2)      # 4 waves, 128x128 tile

# (m, n, k, tile row, shared options, note)
PLACES = [
    (4096, 6144, 2816, T256, {}, "E18 expert shape: M 4096 per expert, K 2816 for 2880 (the contract takes K % 128 == 0), N 6144 for 5760"),
    (4096, 3072, 2816, T256, {}, "E18 Down-like: N 3072 for 2880, 192 tiles < 256 CUs"),
    (16384, 6144, 2816, T256, {}, "1536 tiles, sustained power"),
    (4096, 6144, 512, T256, {}, "8 K steps"),
    (1024, 6144, 1536, T128, {}, "128x128 4-wave tile, 384 tiles"),
    (512, 6144, 1536, T128, {}, "128x128 4-wave tile, 192 tiles"),
]


def run():
    mod = kb.load_dir(HERE / "atom")
    points = []
    for m, n, k, row, opts, note in PLACES:
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        case = task.cases[0]
        a16 = mod.make_run(row, {**opts, "MFMA32": False, **({} if not opts.get("EARLY") else {"EARLY": False, "C_SPLIT": 1})})
        a32 = mod.make_run(row, {**opts, "MFMA32": True})
        acc = {}
        for label, fn in (("16x16x32", a16), ("32x32x16", a32)):
            r = kb.accuracy(task, fn, case)["out"]
            acc[label] = r["snr_db"]
            assert r["snr_db"] > 40, (m, n, k, label, r)
        arms = {"16x16x32 atom": a16, "32x32x16 atom": a32}
        if m == 4096 and n == 6144 and k == 2816:
            arms["16x16x32 atom (copy)"] = a16
        times = kb.time_kernels(task, case, arms)
        tile = f"{row[0]}x{row[1]}x{row[2]} {row[4] * row[5]} waves {row[3]} stages"
        if opts.get("EARLY"):
            tile += " +EARLY/C_SPLIT2 (32 arm only)"
        place = {"op": "gemm", "m": m, "n": n, "k": k, "tile": tile,
                 "tiles": (m // row[0]) * (n // row[1]), "k_steps": k // row[2]}
        points.append(kb.point(place, times["16x16x32 atom"], times["32x32x16 atom"],
                               labels=(f"16x16x32 bf16 atom, {tile}", f"32x32x16 bf16 atom, {tile}"),
                               claim="a", original=(m == 4096 and k == 2816), snr_db=acc, note=note))
        if "16x16x32 atom (copy)" in times:
            points.append(kb.point(place, times["16x16x32 atom"], times["16x16x32 atom (copy)"],
                                   labels=("16x16x32 atom", "16x16x32 atom (copy)"), control=True))
    wins = {p["winner"] for p in points if not p.get("control")}
    return {"points": points, "finding": f"winners over places: {sorted(wins)}"}


if __name__ == "__main__":
    for p in run()["points"]:
        print(kb.place_text(p["place"]), p["labels"], round(p["a_median"], 1), round(p["b_median"], 1),
              round(p["ratio"], 3), p["winner"], p.get("snr_db"))
