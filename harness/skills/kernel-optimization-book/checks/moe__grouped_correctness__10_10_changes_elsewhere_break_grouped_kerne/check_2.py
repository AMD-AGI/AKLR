"""moe/grouped_correctness.md section 10, lines 152-153:
"Probes built from contiguous tensors never reach strided branches."
"(field, E16) On a dense MXFP4 GEMM, a rule that took one operand's allocated row stride for both operands ran only
on rows padded past K/2 bytes, which no contiguous probe has."

E16's kernel (Turbo fork dense MXFP4 GEMM) is not on this machine. The general relation is measured here on
delivered dense GEMMs: (1) AKLR's own probes (the timing inputs every gate here is built from) have no padded row
stride; (2) the same kernel, fed the same values with A (or B) rows padded past K, gives an output a contiguous
probe cannot predict. Values: SNR in dB of the output against the baseline (contiguous probe vs padded probe), and
the count of inputs of AKLR's probes whose row stride exceeds their row length."""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb
import torch

META = {"order": "moe__grouped_correctness__10_10_changes_elsewhere_break_grouped_kerne",
        "page": "moe/grouped_correctness.md", "statements": [152, 153]}

ROOT = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/"
KERNELS = [
    ("gemm_n1024_k4096/8558eb8e9b001462.json", {"n": 1024, "k": 4096}, [16, 256]),
    ("gemm_n1024_k7168/339a1e8f35d37e20.json", {"n": 1024, "k": 7168}, [1, 128]),
    ("gemm_n1280_k7168/67a621bfd7700a60.json", {"n": 1280, "k": 7168}, [64, 2048]),
]
PAD = 64  # elements of padding per row: 128 bytes, the kind of padding an allocator or a slice of a fused buffer leaves


def padded(t, pad):
    rows, cols = t.shape
    buf = torch.zeros(rows, cols + pad, dtype=t.dtype, device=t.device)
    buf[:, :cols] = t
    return buf[:, :cols]


def snr_of(task, run, case, operand):
    def wrapped(**call):
        if operand:
            call[operand] = padded(call[operand], PAD)
            assert call[operand].stride(0) == call[operand].shape[1] + PAD
        try:
            return run(**call)
        except Exception as exc:  # a refusal is a correct answer to a strided input; record it
            print(f"[{case} {operand}] raised {type(exc).__name__}: {exc}"[:300])
            raise
    try:
        return kb.accuracy(task, wrapped, case)["out"]["snr_db"]
    except Exception:
        return None


def run():
    points = []
    notes = []
    for rel, axes, ms in KERNELS:
        path = ROOT + rel
        task = kb.Task(kb.schema_text(path, workloads=[{"m": m} for m in ms]))
        kernel = kb.load_impl(path)
        for case in task.cases:
            m = int(case.split("=")[1])
            place = {"op": "gemm", **axes, "m": m, "kernel": rel.split("/")[0]}
            call = task.kernel_call(case)
            strided = sum(1 for v in call.values() if torch.is_tensor(v) and v.dim() == 2
                          and v.stride(0) != v.shape[1])
            points.append(kb.value({**place, "probe": "AKLR timing inputs"}, [float(strided)], unit="count",
                                   what="inputs with a padded row stride in AKLR's own probe", claimed=None,
                                   line=152))
            for operand, label in ((None, "contiguous A and B"), ("a", f"A rows padded by {PAD} elements"),
                                   ("b", f"B rows padded by {PAD} elements")):
                snr = snr_of(task, kernel.run, case, operand)
                if snr is None:
                    notes.append(f"{place} {label}: raised")
                    snr = float("nan")
                snr = min(snr, 200.0)
                points.append(kb.value({**place, "probe": label}, [snr], unit="dB", what="output SNR vs baseline",
                                       line=153, original=False))
                notes.append(f"{place['kernel']} m={m} {label}: {snr:.1f} dB")
        if rel == KERNELS[0][0]:
            case = task.cases[0]
            times = kb.time_kernels(task, case, {"delivered": kernel.run, "delivered again": kernel.run})
            points.append(kb.point({"op": "gemm", **axes, "m": int(case.split("=")[1])}, times["delivered"],
                                   times["delivered again"], labels=("delivered", "delivered again"),
                                   control=True, line=153))
    print("\n".join(notes))
    return {"points": points, "finding": "; ".join(notes)}
