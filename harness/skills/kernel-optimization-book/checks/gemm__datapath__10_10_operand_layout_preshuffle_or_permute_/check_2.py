"""gemm/datapath.md section 10, line 321 (E26), the advice: "Take the row stride from the tensor, not from K, so a
caller can pad rows ... Pad K when memory allows."  E26's own K values (2944 / 2880 / 3008: fp4 row phases 64 / 32 /
96 B, 12 K blocks of 256 either way) on aiter's Triton MXFP4 GEMM (gemm_afp4wfp4, row stride from the tensor, masked
K tail). Three arms per place: K-tight rows (stride K/2, off the 128 B line); the same K with rows padded to a 1536 B
stride (row_bytes padding: no extra work); and K zero-padded to 3072 (zero fp4 codes, scale 127: extra MACs, rows
on the line). All three compute the same product (checked against a dequantised reference)."""
import sys; sys.path.insert(0, "/exp")
import torch
import kbcheck as kb

META = {"order": "gemm__datapath__10_10_operand_layout_preshuffle_or_permute_", "page": "gemm/datapath.md",
        "statements": [321]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
LINE = 321
N, KPAD = 5120, 3072
MS = [32768, 2048, 64]          # E26's m (compute bound, many tiles); fewer tiles than 256 CUs x 2; decode-like
KS = [2944, 2880, 3008]         # row phase 64, 32, 96 B
LUT = [0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6]


def _deq(q, s):
    lut = torch.tensor(LUT, device=q.device)
    v = torch.stack([lut[(q & 15).long()], lut[(q >> 4).long()]], -1).reshape(q.shape[0], -1)
    return v * torch.pow(2.0, s.float() - 127).repeat_interleave(32, 1)


def _into(t, rows, cols, fill):
    buf = torch.full((rows, cols), fill, dtype=t.dtype, device=t.device)
    buf[:, :t.shape[1]] = t
    return buf


def run():
    from aiter.ops.triton.gemm.basic.gemm_afp4wfp4 import gemm_afp4wfp4
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))  # ruler holder
    torch.manual_seed(0)
    arms, err = {}, {}
    for m in MS:
        for k in KS:
            x = torch.randint(0, 256, (m, k // 2), dtype=torch.uint8, device="cuda")
            w = torch.randint(0, 256, (N, k // 2), dtype=torch.uint8, device="cuda")
            xs = torch.randint(120, 132, (m, k // 32), dtype=torch.uint8, device="cuda")
            ws = torch.randint(120, 132, (N, k // 32), dtype=torch.uint8, device="cuda")
            variants = {
                "tight": (x, w, xs, ws),
                "rowpad": (_into(x, m, KPAD // 2, 0)[:, :k // 2], _into(w, N, KPAD // 2, 0)[:, :k // 2], xs, ws),
                "kpad": (_into(x, m, KPAD // 2, 0), _into(w, N, KPAD // 2, 0),
                         _into(xs, m, KPAD // 32, 127), _into(ws, N, KPAD // 32, 127)),
            }
            ref = _deq(x[:512], xs[:512]) @ _deq(w, ws).T
            for name, (a, b, sa, sb) in variants.items():
                y = torch.empty((m, N), dtype=torch.bfloat16, device="cuda")
                fn = (lambda a=a, b=b, sa=sa, sb=sb, y=y: gemm_afp4wfp4(a, b, sa, sb, torch.bfloat16, y))
                fn(); torch.cuda.synchronize()
                e = ((y[:512].float() - ref).norm() / ref.norm()).item()
                assert e < 5e-3, f"{name} m={m} k={k}: relative error {e}"   # bf16 output rounding is ~1.7e-3
                err[f"m{m}_k{k}_{name}"] = round(e, 5)
                arms[f"m{m}_k{k}_{name}"] = fn
            del ref
    arms["m2048_k2944_tight_again"] = arms["m2048_k2944_tight"]
    times = kb.time_arms(task, arms)
    points = []
    for m in MS:
        for k in KS:
            phase = (k // 2) % 128
            place = {"op": "gemm_afp4wfp4", "m": m, "n": N, "k": k, "row_phase_bytes": phase}
            t = {v: times[f"m{m}_k{k}_{v}"] for v in ("tight", "rowpad", "kpad")}
            points.append(kb.point(dict(place, fix="row stride padded to 1536 B"), t["rowpad"], t["tight"],
                                   labels=("rows padded to 1536 B stride, same K", f"K-tight rows, phase {phase} B"),
                                   claim="a", original=False, line=LINE))
            points.append(kb.point(dict(place, fix="K zero-padded to 3072"), t["kpad"], t["tight"],
                                   labels=("K zero-padded to 3072", f"K-tight rows, phase {phase} B"),
                                   claim="a", original=(m == 32768), line=LINE))
    points.append(kb.point({"op": "gemm_afp4wfp4", "m": 2048, "n": N, "k": 2944, "row_phase_bytes": 64},
                           times["m2048_k2944_tight"], times["m2048_k2944_tight_again"],
                           labels=("K-tight rows", "K-tight rows, same arm again"), control=True, line=LINE))
    return {"points": points, "errors": err,
            "finding": "aiter Triton MXFP4 GEMM at E26's K values: padding rows to a 128 B stride, or zero-padding "
                       "K to 3072, against K-tight rows off the line (see points)"}
