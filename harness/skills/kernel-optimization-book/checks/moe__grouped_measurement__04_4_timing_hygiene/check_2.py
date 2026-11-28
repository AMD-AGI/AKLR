"""moe/grouped_measurement.md §4 Timing hygiene, line 114 (unmarked):
"Give beta=1 a fresh accumulator every repetition. Reusing one accumulator across repetitions keeps adding into
it, so later repetitions run on values the deployment never sees; a bf16 accumulator can overflow."

Not a timing: what the accumulator holds after R repetitions of a beta=1 epilogue (C = A^T B + C, the wgrad
shape of a grouped GEMM: K = tokens of the group), with no reset, against one repetition. The product is computed
in fp32 (torch.matmul on the GPU) and added into a C of the accumulator's dtype, rounded each repetition, as a
beta=1 epilogue does. Read: max |C| / max |one repetition|, and the count of non-finite elements, for bf16, fp16
and fp32 accumulators, with the product scaled by 1 (unit-size inputs), 1e6, 1e33 and 1e35 (to find where a
bf16 accumulator overflows at all).
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb
import torch

META = {"order": "moe__grouped_measurement__04_4_timing_hygiene", "page": "moe/grouped_measurement.md",
        "statements": [114]}

N_OUT, K_OUT, TOKENS = 512, 512, 2048
REPS = (1, 3, 20, 100, 1000)


def run():
    points = []
    torch.manual_seed(0)
    x = torch.randn(TOKENS, N_OUT, device="cuda").bfloat16()
    dy = torch.randn(TOKENS, K_OUT, device="cuda").bfloat16()
    lines = []
    base = x.float().t() @ dy.float()
    for scale in (1.0, 1e6, 1e33, 1e35):  # the product's scale: |one repetition| is ~45 x scale at K = 2048
        product = base * scale
        one = product.abs().max().item()
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            acc = torch.zeros_like(product, dtype=dtype)
            done = 0
            for reps in REPS:
                while done < reps:
                    acc = (acc.float() + product).to(dtype)
                    done += 1
                finite = torch.isfinite(acc)
                growth = (acc.float()[finite].abs().max().item() / one) if finite.any() and one > 0 else float("nan")
                nonfinite = int((~finite).sum().item())
                place = {"op": "beta1_accumulate", "acc_dtype": str(dtype).split(".")[1], "input_scale": scale,
                         "reps": reps, "tokens": TOKENS}
                points.append(kb.value(place, [growth], what="max|C after reps| / max|one repetition|",
                                       unit="ratio", line=114))
                points.append(kb.value(dict(place, read="nonfinite"), [float(nonfinite)],
                                       what="non-finite elements of C", unit="count", line=114))
                lines.append(f"{place['acc_dtype']} scale {scale:g} reps {reps}: growth {growth:.1f}, "
                             f"nonfinite {nonfinite}")
                print(lines[-1], flush=True)
    return {"points": points, "finding": "; ".join(l for l in lines if "reps 1000" in l)}
