"""gemm/correctness.md §8 "Reproducibility and tolerance", line 235 (no evidence cited):
"Split-K with atomics is not bitwise reproducible once an output receives three or more partials (two on a C not
zeroed first). A split-K that adds its partials into the bf16 output with packed atomics (buffer_atomic_pk_add_bf16)
sums in arrival order and rounds each partial to bf16 as it lands; runs that repeated bit for bit do not show the
order is fixed. Gate it on a calibrated tolerance against an independent reference, not on bit equality with the
previous build. Where the caller requires two runs to give the same bytes, check that first: atomic split-K can fail
it on any run, so reduce the splits in a fixed order."

Arm: aiter's FlyDSL split-K HGEMM (splitk_hgemm.py, carried by the delivered gemm_n3584_k512 kernel), at SPLIT_K
1..14: split 0 zeroes C (or writes a bias into it), then every split adds its bf16-rounded partial with packed bf16
atomic fadd. Ruler: bytes of the output over REPEATS launches on the same inputs (no timing); the count of distinct
outputs is the reading. Accuracy of each variant against AKLR's baseline (SNR dB) is recorded beside it.
"""
import os
import sys
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__correctness__08_8_reproducibility_and_tolerance", "page": "gemm/correctness.md",
        "statements": [235]}
HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1536_k7168/033eae1b7b36c5ae.json"
REPEATS = 200
# (k, m, split, c_init): partials per output = split, plus one if C starts at a bias instead of zero
PLACES = [
    (7168, 1, 1, "zero"), (7168, 1, 2, "zero"), (7168, 1, 4, "zero"), (7168, 1, 14, "zero"),
    (7168, 64, 2, "zero"), (7168, 64, 4, "zero"), (7168, 64, 14, "zero"),
    (7168, 256, 2, "zero"), (7168, 256, 4, "zero"),
    (6144, 1, 3, "zero"), (6144, 64, 3, "zero"),
    (7168, 1, 1, "bias"), (7168, 1, 2, "bias"), (7168, 64, 2, "bias"), (7168, 256, 2, "bias"),
]


def repeat_bytes(run, call, out, bias):
    import torch
    first, distinct, worst_elems, worst_abs = None, set(), 0, 0.0
    with kb.card():
        for i in range(REPEATS):
            if i % 50 == 0:  # one quiet block per 50 launches (each ~20 us; the copies stay on the GPU)
                block = kb.quiet(); block.__enter__()
            out.fill_(float("nan"))
            run(**{**call, "bias": bias, "out": out})
            bits = out.view(torch.int16).clone()
            if i % 50 == 49:
                torch.cuda.synchronize(); block.__exit__(None, None, None)
            distinct.add(hash(bits.cpu().numpy().tobytes()))
            if first is None:
                first, first_val = bits, out.float().clone()
            else:
                diff = bits != first
                worst_elems = max(worst_elems, int(diff.sum()))
                worst_abs = max(worst_abs, float((out.float() - first_val).abs().max()))
    return len(distinct), worst_elems, worst_abs, float(first_val.abs().max())


def run():
    import torch
    mod = kb.load_dir(os.path.join(HERE, "skatomic"))
    points, notes = [], []
    tasks = {}
    for k in sorted({p[0] for p in PLACES}):
        ms = sorted({p[1] for p in PLACES if p[0] == k})
        tasks[k] = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1536, "k": k}, workloads=[{"m": m} for m in ms]))
    for k, m, split, c_init in PLACES:
        task = tasks[k]
        case = next(c for c in task.cases if kb._case_axes(c)["m"] == m)
        run_fn = mod.make(split, has_bias=(c_init == "bias"))
        call = task.kernel_call(case)
        out = call["out"]
        bias = None
        if c_init == "bias":
            g = torch.Generator(device="cuda").manual_seed(1)
            bias = torch.randn(1536, generator=g, device="cuda").to(torch.bfloat16)
            # correctness against an fp32 reference with the bias
            run_fn(**{**call, "bias": bias})
            torch.cuda.synchronize()
            ref = call["a"].float() @ call["b"].float().T + bias.float()
            noise = float(((out.float() - ref) ** 2).sum()); sig = float((ref ** 2).sum())
            snr = 10 * __import__("math").log10(sig / noise) if noise else float("inf")
        else:
            snr = kb.accuracy(task, run_fn, case)["out"]["snr_db"]
        n_distinct, elems, worst_abs, ref_max = repeat_bytes(run_fn, call, out, bias)
        partials = split + (1 if c_init == "bias" else 0)
        place = {"op": "gemm", "n": 1536, "k": k, "m": m, "split_k": split, "c_init": c_init,
                 "terms_per_output": partials}
        arm = f"atomic bf16 split-K {split}, C {'zeroed' if c_init == 'zero' else 'preloaded with bias'}"
        points.append(kb.value(place, [n_distinct], what=f"distinct outputs over {REPEATS} launches ({arm})",
                               unit="outputs", line=235, original=False,
                               expect="1" if partials <= 2 else ">1", snr_db=snr,
                               worst_elems_differing=elems, worst_abs_diff=worst_abs, max_abs_out=ref_max,
                               control=(split == 1)))
        notes.append(f"k{k} m{m} S{split} {c_init}: {n_distinct} distinct, worst {elems} elems, "
                     f"|d|max {worst_abs:.3g} of {ref_max:.3g}, snr {snr:.1f} dB")
        print(notes[-1], flush=True)
    # the prescribed alternative: the delivered n1536 k7168 kernel, whose split-K sums its fp32 partial planes in
    # split order in the last-arriving workgroup
    delivered = kb.load_impl(TEMPLATE)
    task = tasks[7168]
    for case in task.cases:
        m = int(kb._case_axes(case)["m"])
        call = task.kernel_call(case)
        snr = kb.accuracy(task, delivered.run, case)["out"]["snr_db"]
        n_distinct, elems, worst_abs, ref_max = repeat_bytes(delivered.run, call, call["out"], call.get("bias"))
        place = {"op": "gemm", "n": 1536, "k": 7168, "m": m, "split_k": "delivered", "c_init": "fold"}
        points.append(kb.value(place, [n_distinct], what=f"distinct outputs over {REPEATS} launches (delivered "
                               "split-K, fp32 planes folded in split order)", unit="outputs", line=235,
                               original=False, expect="1", snr_db=snr, worst_elems_differing=elems))
        notes.append(f"delivered fixed-order fold m{m}: {n_distinct} distinct, snr {snr:.1f} dB")
        print(notes[-1], flush=True)
    return {"points": points, "finding": "; ".join(notes)}


if __name__ == "__main__":
    print(run()["finding"])
