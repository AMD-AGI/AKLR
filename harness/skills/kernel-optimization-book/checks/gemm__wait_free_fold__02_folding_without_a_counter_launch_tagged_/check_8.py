"""gemm/wait_free_fold.md, section "Folding without a counter: launch-tagged slots", line 164 (E15), its N=256 places:
"- *(field, E15)* At M 512-4096 on narrow N, at a full round of 256 workgroups, where the split bought a wider tile
(`grid_pricing.md` §2): N=256, K=6144, m=512 (split 2: +4.8% at that m with a compare-and-swap arrival, and +5.6% more
with the exchange arrival) and m=1024 (split 2, then 4: +2.8% and +2.2% at that m). These N256 changes came with new
rotations/PRO and own-partial retention; the numbers are not isolated exchange or split effects. ... It lost at ...
N=256 at m=256 ..."

Arms from the delivered N=256 K=6144 builder (gemm_n256_k6144/e144986609f2bd34; n256_arms/ adds a factory only): the
same _build with K split over KS workgroups of one XCD box (tagged per-wave counter words, last arriver folds) or not
(KS=1), each with the delivered K-walk rotation of the bucket its tile comes from. At each m the split arm and the
unsplit arm fill the same number of workgroups where the builder allows it:
  m=256  split 2, 32x32 tiles, 128 workgroups   | unsplit 16x16 tiles, 256 workgroups (the delivered m-256 config)
  m=512  split 2, 32x32 tiles, 256 workgroups (delivered) | unsplit 32x16 tiles, 256 workgroups
  m=1024 split 4, 64x64 tiles, 256 workgroups (delivered) | unsplit 32x32 tiles, 256 workgroups
  m=2048 split 4, 64x64 tiles, 512 workgroups  | unsplit 32x32 tiles, 512 workgroups
"""
import os, sys; sys.path.insert(0, "/exp")
import kbcheck as kb

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n256_k6144/e144986609f2bd34.json"
META = {"order": "gemm__wait_free_fold__02_folding_without_a_counter_launch_tagged_",
        "page": "gemm/wait_free_fold.md", "statements": [164]}
SNR_MIN = 45.0
PLACES = {  # m -> ((split cfg, krot bucket), (unsplit cfg, krot bucket))
    256: (((32, 32, 128, (4, 4), 2, True), 512), ((16, 16, 128, (4, 8), 1, False), 256)),
    512: (((32, 32, 128, (8, 4), 2, True), 512), ((32, 16, 128, (4, 8), 1, False), 512)),
    1024: (((64, 64, 64, (8, 4), 4, False), 1024), ((32, 32, 128, (8, 4), 1, True), 512)),
    2048: (((64, 64, 64, (16, 4), 4, False), 1024), ((32, 32, 128, (16, 4), 1, True), 512)),
}


def label(cfg):
    BM, BN, BK, box, ks, rebase = cfg
    return (f"split {ks} over workgroups, tagged per-wave counter, {BM}x{BN} tiles" if ks > 1
            else f"unsplit, {BM}x{BN} tiles, 4 waves split K in the workgroup")


def run():
    mod = kb.load_dir(os.path.join(HERE, "n256_arms"))
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"m": m} for m in PLACES]))
    points, acc = [], {}
    for case in task.cases:
        m = int(case.split("=")[1])
        (sk, skr), (uk, ukr) = PLACES[m]
        arms = {"split": mod.make_run(m, sk, skr), "unsplit": mod.make_run(m, uk, ukr)}
        for name, fn in arms.items():
            snr = kb.accuracy(task, fn, case)["out"]["snr_db"]
            acc[f"{case} {name}"] = round(snr, 1)
            assert snr >= SNR_MIN, (case, name, snr)
        if m == 512:
            arms["split (copy)"] = arms["split"]
        t = kb.time_kernels(task, case, arms)
        wg = lambda c: (m // c[0]) * (256 // c[1]) * c[4]
        place = {"op": "gemm", "n": 256, "k": 6144, "m": m, "split_workgroups": wg(sk), "unsplit_workgroups": wg(uk)}
        claim = {256: "b", 512: "a", 1024: "a"}.get(m)
        points.append(kb.point(place, t["split"], t["unsplit"], labels=(label(sk), label(uk)), claim=claim,
                               original=m in (256, 512, 1024), line=164))
        if m == 512:
            points.append(kb.point(place, t["split"], t["split (copy)"], labels=(label(sk), label(sk) + " (copy)"),
                                   control=True, line=164))
    return {"points": points, "accuracy_snr_db": acc,
            "finding": "split over workgroups with a wider tile against an unsplit narrower tile at equal workgroup count, N=256 K=6144"}
