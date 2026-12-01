"""pitfalls/speedup_from_another_ruler.md, section Scope, line 85 (evidence E1):

"The lower-bound speedups of the N 512 x K 4096 kernel at m=32 and m=4096 stayed within 4% over four runs (E1), so
that kernel's disagreement is not the ruler's noise. Other sizes moved more across the same four runs, which also
changed the image and the ruler's settings: the 15 kernels' 195 sizes by a median 6.4% and up to 36%, and by up to
9.5% between the two runs on one image (field, E1). A gap of a few percent at one size can be the ruler's own spread."

What this check reads, on kbcheck's ruler (AKLR graph timer, flush before each call, 16 paired rounds a process):
per place, the delivered FlyDSL kernel against aiter's baseline (one kb.point), and that process's own speedup
numbers as kb.value points (geometric-mean ratio and its 95% lower bound). Run in 3 fresh processes, the merged
values' min-max is the run-to-run spread of the speedup on one image, which is what the statement is about.
Places: the N512 K4096 row-major-a_scale kernel (E1's kernel) at m=1, 32, 256, 4096; the N4096 K4096 preshuffled
kernel at m=1 (E1's largest mover, 1.666-2.271) and m=4096;
the N4096 K1024 kernel at m=128 (E2: 0.807) and the N4096 K512 kernel at m=1 (E2: 1.019), gaps of a few percent; a control (the N512 kernel against itself at m=32).
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "pitfalls__speedup_from_another_ruler__04_scope", "page": "pitfalls/speedup_from_another_ruler.md",
        "statements": [85]}

ROOT = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/"
KERNELS = [
    ("N512 K4096, b preshuffled, a_scale row-major",
     ROOT + "gemm_a8w8_blockwise_scaled_b_shuffled_row_major_a_scale_n512_k4096/28f1ec94b60ce6b4.json",
     [1, 32, 256, 4096], {1: 4.374, 32: 5.400, 256: 2.999, 4096: 1.492}),
    ("N4096 K4096, b preshuffled",
     ROOT + "gemm_a8w8_blockwise_scaled_b_shuffled_n4096_k4096/78e6bbcadf087b68.json",
     [1, 4096], {}),
    ("N4096 K1024, b preshuffled",
     ROOT + "gemm_a8w8_blockwise_scaled_b_shuffled_n4096_k1024/ad38f325b185a922.json",
     [128], {}),
    ("N4096 K512, b preshuffled",
     ROOT + "gemm_a8w8_blockwise_scaled_b_shuffled_n4096_k512/a3a340bda94329c4.json",
     [1], {}),
]


def run():
    points = []
    notes = []
    for name, path, ms, claimed in KERNELS:
        task = kb.Task(kb.schema_text(path, workloads=[{"m": m} for m in ms]))
        kernel = kb.load_impl(path)
        n = int(path.split("_n")[-1].split("_k")[0]); k = int(path.split("_k")[-1].split("/")[0])
        for case in task.cases:
            m = int(kb._case_axes(case)["m"])
            acc = kb.accuracy(task, kernel.run, case)
            notes.append(f"{name} m={m} accuracy {acc}")
            place = {"op": "gemm_a8w8_blockwise_scaled", "n": n, "k": k, "m": m, "kernel": name}
            arms = {"flydsl": kernel.run}
            control = (n == 512 and m == 32)
            if control:
                arms["flydsl_again"] = kernel.run
            t = kb.time_kernels(task, case, arms, baseline=True)
            orig = n == 512 and m in (32, 4096)
            points.append(kb.point(place, t["flydsl"], t["baseline"], labels=("delivered FlyDSL kernel", "aiter baseline"),
                                   claim="a" if n == 512 else None, original=orig, line=85))
            mean, low, high = kb.ratio_bounds(t["flydsl"], t["baseline"])
            points.append(kb.value(place, kb._at_case([low], case), what="this run's lower-bound speedup (16 rounds)",
                                   claimed=claimed.get(m), unit="x", original=orig, line=85))
            points.append(kb.value(place, kb._at_case([mean], case), what="this run's geomean speedup (16 rounds)",
                                   unit="x", original=orig, line=85))
            if control:
                points.append(kb.point(place, t["flydsl"], t["flydsl_again"],
                                       labels=("delivered FlyDSL kernel", "same kernel, second label"),
                                       control=True, line=85))
    return {"points": points, "notes": notes,
            "finding": "per-run speedup of the delivered fp8 blockwise GEMMs vs aiter; the merged values' min-max "
                       "is the run-to-run spread on one image"}
