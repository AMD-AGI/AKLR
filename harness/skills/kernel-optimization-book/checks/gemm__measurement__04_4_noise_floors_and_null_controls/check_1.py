"""gemm/measurement.md, section 4 "Noise floors and null controls", lines 121, 124, 129.

121: "The floor belongs to a ruler and a cell, and it moves between sessions. Measure it every session with a
      same-binary arm; never estimate it from two reads (... two reads of one arm differed by 0.13%; three reads of
      another arm spread ~0.5% (E15))."
124: "Use cells the change cannot touch as a free drift ruler. Prove they are untouched (identical ISA hash), then
      subtract their mean movement. (E16, E17) Untouched cells moved +0.21...0.37% in one direction ..."
129: "Report per cell, not only the geometric mean: an 18-cell gm can sit inside 0.02 pp while one cell moved 3%
      (E18)."

The evidence is training-side (gpt-oss MXFP4 grouped GEMM, Llama FP8 GEMM, a scored bench): none of those kernels
is on this machine. The relations are general ones about a ruler, so they are measured here on AKLR's ruler
(CUDA graph, cache flushed per call, paired shuffled rounds) with the delivered FP8 a8w8 GEMM n=6288 k=7168 at six
cells, m=8..8192 (about 10 us to 1 ms). One time_arms call is one "bench batch": every cell read twice, by two
labels of the same binary (a same-binary null arm). Three batches per process, on fresh tensors each.

Read per process:
 - per cell, the same-binary control (copy2 over copy1): the floor of that cell (121), and the spread of the first
   2 reads against all 16 reads of one arm (121: "never estimate from two reads");
 - per cell, the movement of its median from batch 1 to batch 2, the common mode over cells and the residual after
   subtracting it (124: does an untouched-cell reference remove drift on this ruler);
 - the gm over the six cells of the null ratio and of the batch movement, beside the largest single cell (129).
"""
import math
import statistics
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__measurement__04_4_noise_floors_and_null_controls", "page": "gemm/measurement.md",
        "statements": [121, 124, 129]}

ROOT = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_a8w8_a_float8_e4m3fn_b_shuffled_n6288_k7168/"
SMALL = ROOT + "2d5f180c8ce22cf3.json"   # delivered for m 8..240
LARGE = ROOT + "c8b27d9562fb0f36.json"   # delivered for m 320..8192
MS = [8, 64, 240, 320, 2048, 8192]
OP = {"op": "gemm_a8w8", "n": 6288, "k": 7168}


def pct(x):
    return 100.0 * (x - 1.0)


def run():
    task = kb.Task(kb.schema_text(SMALL, workloads=[{"m": m} for m in MS]))
    small, large = kb.load_impl(SMALL), kb.load_impl(LARGE)
    kernel_of = {}
    for case in task.cases:
        m = int(kb._case_axes(case)["m"])
        kernel_of[case] = small if m <= 240 else large
        acc = kb.accuracy(task, kernel_of[case].run, case)
        snr = min(v.get("snr_db", -1) for v in acc.values())
        assert snr > 20, (case, acc)   # the delivered kernel against the baseline: a working arm, not a variant

    batches = []
    for batch in range(3):
        arms, cases = {}, {}
        for case in task.cases:
            call = task.kernel_call(case)          # fresh tensors per batch
            run_ = kernel_of[case].run
            for copy in ("copy1", "copy2"):
                arms[f"{case}|{copy}"] = (lambda run_=run_, call=call: run_(**call))
        times = kb.time_arms(task, arms, rounds=16, seed=batch)
        batches.append({label: kb._at_case(values, label.split("|")[0]) for label, values in times.items()})

    points, null_ratios, moves = [], [], []
    for case in task.cases:
        m = int(kb._case_axes(case)["m"])
        place = {**OP, "m": m}
        b1, b2 = batches[0], batches[1]
        c1, c2 = b1[f"{case}|copy1"], b1[f"{case}|copy2"]
        ctrl = kb.point(place, c1, c2, labels=("same binary, label 1", "same binary, label 2"), control=True,
                        line=121, claim="tie")
        points.append(ctrl)
        null_ratios.append(ctrl["ratio"])
        # 121: the floor of this cell in this process, as the half-width of the paired bound
        points.append(kb.value(place, [100.0 * (ctrl["ratio_high"] - ctrl["ratio_low"]) / 2], unit="%",
                               what="same-binary null: half-width of the paired 95% bound (%)", line=121))
        points.append(kb.value(place, [abs(pct(ctrl["ratio"]))], unit="%",
                               what="same-binary null: |gap| of 16 paired rounds (%)", line=121))
        # 121: two reads against sixteen reads of one arm
        two = 100.0 * abs(c1[1] - c1[0]) / statistics.median(c1)
        sixteen = kb.summary(list(c1))["spread_pct"]
        points.append(kb.value(place, [two], unit="%", what="spread of the first 2 reads of one arm (%)", line=121))
        points.append(kb.value(place, [sixteen], unit="%", what="spread of 16 reads of one arm (%)", line=121))
        # 124: movement of this untouched cell's median from batch 1 to batches 2 and 3 of one process
        first = statistics.median(list(c1) + list(c2))
        cell_moves = [statistics.median(list(b[f"{case}|copy1"]) + list(b[f"{case}|copy2"])) / first
                      for b in batches[1:]]
        moves.append(cell_moves)
        points.append(kb.value(place, [pct(x) for x in cell_moves], unit="%",
                               what="median movement of batches 2, 3 vs batch 1 (%)", line=124))
        points.append(kb.point({**place, "compare": "batch1_vs_batch2"}, list(c1), list(batches[1][f"{case}|copy1"]),
                               labels=("same binary, batch 1", "same binary, batch 2"), line=124, claim=None))

    # 124: a cell's movement read raw, and net of the other five cells' gm movement (the inert-cell reference)
    raw, net, commons, same_sign = [], [], [], []
    for j in range(2):
        col = [mv[j] for mv in moves]
        commons.append(math.exp(statistics.fmean(math.log(x) for x in col)))
        same_sign.append(int(all(x > 1 for x in col) or all(x < 1 for x in col)))
        for i, x in enumerate(col):
            others = math.exp(statistics.fmean(math.log(y) for k, y in enumerate(col) if k != i))
            raw.append(abs(pct(x)))
            net.append(abs(pct(x / others)))
    all_place = {**OP, "m": "8,64,240,320,2048,8192"}
    points.append(kb.value(all_place, [pct(c) for c in commons], unit="%",
                           what="common-mode (gm) batch movement over 6 cells (%)", line=124))
    points.append(kb.value(all_place, [statistics.fmean(raw)], unit="%",
                           what="mean |per-cell batch movement|, raw (%)", line=124))
    points.append(kb.value(all_place, [statistics.fmean(net)], unit="%",
                           what="mean |per-cell batch movement| net of the other 5 cells' gm (%)", line=124))
    points.append(kb.value(all_place, same_sign, unit="count",
                           what="all 6 cells moved in one direction between batches (1 yes, 0 no)", line=124))
    points.append(kb.value(all_place, [statistics.fmean(abs(pct(x)) for x in null_ratios)], unit="%",
                           what="mean |same-binary null gap|, paired in one batch (%)", line=124))
    # 129: gm against the largest cell, for the same-binary null and for the batch movement
    gm_null = math.exp(statistics.fmean(math.log(x) for x in null_ratios))
    points.append(kb.value(all_place, [abs(pct(gm_null))], unit="%", what="same-binary null: |gm gap| over 6 cells (%)",
                           line=129))
    points.append(kb.value(all_place, [max(abs(pct(x)) for x in null_ratios)], unit="%",
                           what="same-binary null: largest |cell gap| (%)", line=129))
    points.append(kb.value(all_place, [abs(pct(c)) for c in commons], unit="%",
                           what="batch movement: |gm| over 6 cells (%)", line=129))
    points.append(kb.value(all_place, [max(abs(pct(mv[j])) for mv in moves) for j in range(2)], unit="%",
                           what="batch movement: largest |cell| (%)", line=129))
    return {"points": points,
            "finding": f"null gm {pct(gm_null):+.3f}%, max null cell {max(abs(pct(x)) for x in null_ratios):.3f}%; "
                       f"batch common mode {', '.join(f'{pct(c):+.3f}%' for c in commons)}, raw |move| "
                       f"{statistics.fmean(raw):.3f}% -> {statistics.fmean(net):.3f}% net of the other cells"}
