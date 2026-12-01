"""gemm/datapath.md section 10, line 321 (E26): "Keep every operand row on a 128 B line. Take the row stride from the
tensor, not from K, so a caller can pad rows (row_bytes, FP4). For MXFP4, K % 256 == 0 is what puts the row stride K/2
on a 128 B line ... With the block count fixed, row phases of 64, 32 and 96 B cost +8.4%, +11.6% and +12.0%. Pad K
when memory allows."  E26 was measured on Primus-Turbo's MXFP4 dense GEMM (not on this machine). The relation is a
general one, measured here on aiter's Triton MXFP4 GEMM (gemm_afp4wfp4, which takes the row stride from the tensor):
the same K, the same data, A and B rows laid out with a row stride of K/2 + phase bytes (phase 0, 32, 64, 96).
Arms share one set of inputs (copied into padded buffers), so they differ only in row phase."""
import sys; sys.path.insert(0, "/exp")
import torch
import kbcheck as kb

META = {"order": "gemm__datapath__10_10_operand_layout_preshuffle_or_permute_", "page": "gemm/datapath.md",
        "statements": [321]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
LINE = 321
# (m, n, k): E26's place; fewer tiles than CUs; small K (few K steps); decode-like m (memory bound); larger N.
PLACES = [(32768, 5120, 3072), (2048, 5120, 3072), (32768, 5120, 512), (64, 5120, 3072), (8192, 16384, 7168)]
PHASES = [0, 32, 64, 96]


def _padded(t, phase):
    """t (rows, cols) uint8 copied into a buffer of row stride cols + phase; returns the (rows, cols) view."""
    rows, cols = t.shape
    buf = torch.zeros((rows, cols + phase), dtype=t.dtype, device=t.device)
    buf[:, :cols] = t
    return buf[:, :cols]


def run():
    from aiter.ops.triton.gemm.basic.gemm_afp4wfp4 import gemm_afp4wfp4
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))  # ruler holder
    points = []
    torch.manual_seed(0)
    arms, ref = {}, {}
    for m, n, k in PLACES:
        x = torch.randint(0, 256, (m, k // 2), dtype=torch.uint8, device="cuda")
        w = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device="cuda")
        xs = torch.randint(120, 132, (m, k // 32), dtype=torch.uint8, device="cuda")
        ws = torch.randint(120, 132, (n, k // 32), dtype=torch.uint8, device="cuda")
        for phase in PHASES:
            xp, wp = _padded(x, phase), _padded(w, phase)
            assert xp.stride(0) == k // 2 + phase
            y = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
            fn = (lambda xp=xp, wp=wp, xs=xs, ws=ws, y=y: gemm_afp4wfp4(xp, wp, xs, ws, torch.bfloat16, y))
            fn(); torch.cuda.synchronize()
            if phase == 0:
                ref[(m, n, k)] = y.clone()
            else:  # same data, same config: the result must be bit-identical to the unpadded arm
                assert torch.equal(y, ref[(m, n, k)]), f"phase {phase} differs at {(m, n, k)}"
            arms[f"m{m}_n{n}_k{k}_p{phase}"] = fn
        arms[f"m{m}_n{n}_k{k}_p0_again"] = arms[f"m{m}_n{n}_k{k}_p0"]
    times = kb.time_arms(task, arms)
    for m, n, k in PLACES:
        base = f"m{m}_n{n}_k{k}"
        for phase in PHASES[1:]:
            place = {"op": "gemm_afp4wfp4", "m": m, "n": n, "k": k, "row_phase_bytes": phase}
            # the statement: rows on a 128 B line (phase 0, arm a) are faster than rows at phase p
            points.append(kb.point(place, times[f"{base}_p0"], times[f"{base}_p{phase}"],
                                   labels=("row phase 0 B (stride K/2)", f"row phase {phase} B (stride K/2+{phase})"),
                                   claim="a", original=False, line=LINE))
        if (m, n, k) == (32768, 5120, 3072):
            points.append(kb.point({"op": "gemm_afp4wfp4", "m": m, "n": n, "k": k, "row_phase_bytes": 0},
                                   times[f"{base}_p0"], times[f"{base}_p0_again"],
                                   labels=("row phase 0 B", "row phase 0 B, same arm again"), control=True, line=LINE))
    return {"points": points, "finding": "aiter Triton MXFP4 GEMM, same K and data, A/B row stride K/2 + phase: "
            "the cost of rows off a 128 B line per place (see points)"}
