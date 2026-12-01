"""cases/fp8_paged_mqa_logits.md, section Result.

line 250: "| Speedup *(field, E5)* | 1.046-1.110 | 1.206-1.301 | 1.327-1.390 | 1.296-1.311 | 1.203-1.257 | 1.241-1.269 |
           1.434-1.674 | 1.572-1.727 | 1.796-1.837 |"  (batch 1..256, E5)
line 252: "61 of the 61 sizes read 1.03 or more ... 262,144-page sizes at 1.030 (batch 1), 1.240 (16) and 1.409 (64)"
          (E1: the replaced kernel, not in this repository; E4: this kernel on FlyDSL 0.3.4.1)

The delivered kernel (db2a94175bd6e1d0) against aiter's deepgemm_fp8_paged_mqa_logits (the op's baseline) at one
pool size per batch of the table, at the 262,144-page pool, and outside the measured range: the DeepSeek-V4-Pro pool
sizes (6621 / 52289 pages, which fit the 256 MiB MALL or nearly) the page says were not timed, and batch 512.
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "cases__fp8_paged_mqa_logits__03_result", "page": "cases/fp8_paged_mqa_logits.md",
        "statements": [250, 252]}

KERNEL = "/exp/aklr/aklr/plugins/aiter/provider/mla/impls/flydsl/fp8_paged_mqa_logits_page_size64_n_heads64/db2a94175bd6e1d0.json"
MB = 4097
# (batch, n_pages, statement line, original place of the evidence)
PLACES = [
    (1, 111670, 250, True), (2, 111670, 250, True), (4, 111670, 250, True), (8, 111670, 250, True),
    (16, 111670, 250, True), (32, 111670, 250, True), (64, 111670, 250, True), (128, 111670, 250, True),
    (256, 111670, 250, True),
    (1, 262144, 252, True), (16, 262144, 252, True), (64, 262144, 252, True),
    (1, 6621, 250, False), (64, 6621, 250, False), (256, 52289, 250, False), (512, 111670, 250, False),
]
SNR_DB = 30.0  # the page's accuracy bound


def run():
    kernel = kb.load_impl(KERNEL)
    task = kb.Task(kb.schema_text(KERNEL, workloads=[
        {"batch": b, "n_pages": p, "max_blocks": MB, "max_seq_len": 64 * MB} for b, p, _, _ in PLACES]))
    points, notes = [], []
    for case, (b, p, line, original) in zip(task.cases, PLACES):
        place = {"op": "fp8_paged_mqa_logits", "n_heads": 64, "page_size": 64, "batch": b, "n_pages": p,
                 "max_blocks": MB}
        try:
            acc = kb.accuracy(task, kernel.run, case)["logits"]
        except Exception as e:  # noqa: BLE001
            notes.append(f"{case}: kernel failed: {type(e).__name__}: {e}")
            continue
        if not acc.get("snr_db", 0) >= SNR_DB:
            notes.append(f"{case}: accuracy {acc} below {SNR_DB} dB, not timed")
            continue
        control = (b, p) == (1, 111670)
        arms = {"flydsl whole-page kernel": kernel.run}
        if control:
            arms["flydsl whole-page kernel (2nd label)"] = kernel.run
        times = kb.time_kernels(task, case, arms, baseline=True)
        points.append(kb.point(place, times["flydsl whole-page kernel"], times["baseline"],
                               labels=("flydsl whole-page kernel (db2a9417)", "aiter deepgemm_fp8_paged_mqa_logits"),
                               claim="a", original=original, line=line, snr_db=acc["snr_db"]))
        if control:
            points.append(kb.point(place, times["flydsl whole-page kernel"], times["flydsl whole-page kernel (2nd label)"],
                                   labels=("flydsl whole-page kernel", "same kernel, 2nd label"), control=True,
                                   line=line))
    ratios = ", ".join(f"b{pt['place']['batch']}/p{pt['place']['n_pages']}: {pt['ratio']:.3f} "
                       f"[{pt['ratio_low']:.3f}]" for pt in points if not pt.get("control"))
    return {"points": points, "finding": f"aiter/kernel time ratio (lower bound): {ratios}. {' '.join(notes)}"}
