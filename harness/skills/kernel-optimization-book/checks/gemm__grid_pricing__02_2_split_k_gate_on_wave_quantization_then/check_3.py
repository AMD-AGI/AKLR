"""gemm/grid_pricing.md section 2, the split-K reduce launched after the GEMM.

line 175 (unmarked, quoting Primus-Turbo's _fold_mxfp4_partials): "Reduce with pairwise torch.add(out=) launched
after the GEMM ... It 'runs at the pure write floor where sum(dim=0) reaches half of it'".
line 214 (E14, E51): "Try one wave per workgroup first, then race 2-8 waves ... In a Triton split-K reduce, one wave
was best or within 3% in 31 of 48 cells and 5.6-41% slower in 10, all at 4 or more splits."

fp32 partials [S, M, N] reduced to a bf16 [M, N] output, on the graph timer with the cache flushed (partials read
from HBM, as after a GEMM that spilled them; on the real path part of them may still sit in the 256 MiB MALL).
Arms:
  pairwise torch.add   torch.add(P[0], P[1], out=acc); torch.add(acc, P[i], out=acc) ...; the last add writes bf16 out
  sum(dim=0)           torch.sum(P, dim=0, out=acc); out.copy_(acc)
  triton w1/w2/w4/w8   one Triton kernel, BLOCK 2048 outputs a program, loop over S in order, num_warps the only knob
"""
import os
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb
import torch
import triton
import triton.language as tl

META = {"order": "gemm__grid_pricing__02_2_split_k_gate_on_wave_quantization_then", "page": "gemm/grid_pricing.md",
        "statements": [175, 214]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
N = 4096
MS = [256, 4096]
SS = [2, 4, 16]
BLOCK = 2048


@triton.jit
def _reduce(p_ptr, out_ptr, numel, S: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    acc = tl.load(p_ptr + offs, mask=mask, other=0.0)
    for s in tl.static_range(1, S):
        acc += tl.load(p_ptr + s * numel + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, acc.to(tl.bfloat16), mask=mask)


def _arms(m, s, gen, keep):
    """The arms at (m, s), keyed '<form>|S=<s>'; tensors are kept alive in ``keep``."""
    P = torch.randn((s, m, N), device="cuda", dtype=torch.float32, generator=gen)
    acc = torch.empty((m, N), device="cuda", dtype=torch.float32)
    outs = {name: torch.empty((m, N), device="cuda", dtype=torch.bfloat16)
            for name in ("pw", "sum", "w1", "w2", "w4", "w8")}
    keep.append((P, acc, outs))

    def pairwise():
        if s == 2:
            torch.add(P[0], P[1], out=outs["pw"])
            return
        torch.add(P[0], P[1], out=acc)
        for i in range(2, s - 1):
            torch.add(acc, P[i], out=acc)
        torch.add(acc, P[s - 1], out=outs["pw"])

    def sum0():
        torch.sum(P, dim=0, out=acc)
        outs["sum"].copy_(acc)

    arms = {f"pairwise|S={s}": pairwise, f"sum|S={s}": sum0}
    for w in (1, 2, 4, 8):
        o = outs[f"w{w}"]
        arms[f"w{w}|S={s}"] = (lambda o=o, w=w: _reduce[(triton.cdiv(m * N, BLOCK),)](
            P, o, m * N, S=s, BLOCK=BLOCK, num_warps=w))
    for fn in arms.values():
        fn()
    torch.cuda.synchronize()
    ref = P.double().sum(0)
    for name, o in outs.items():
        err = (o.double() - ref).abs().max().item()
        assert err <= 0.02 * ref.abs().max().item(), (m, s, name, err)  # bf16 rounding of the sum
    return arms


def run():
    points, notes = [], []
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"m": 1}]))  # holds the ruler only
    gen = torch.Generator(device="cuda").manual_seed(0)
    for m in MS:
        keep, arms = [], {}
        for s in SS:
            arms.update(_arms(m, s, gen, keep))
        times = kb.time_arms(task, arms)  # every S of this m in one set of rounds
        for s in SS:
            t = {form: times[f"{form}|S={s}"] for form in ("pairwise", "sum", "w1", "w2", "w4", "w8")}
            place = {"op": "splitk_reduce", "n": N, "m": m, "splits": s, "partial_bytes": 4, "out_bytes": 2}
            gbytes = (s * m * N * 4 + m * N * 2) / 1e9
            med = {k: sorted(v)[len(v) // 2] for k, v in t.items()}
            notes.append(f"m={m} S={s}: " + ", ".join(f"{k} {med[k]:.1f}us ({gbytes / med[k] * 1e6:.0f} GB/s)"
                                                       for k in med))
            if m == 4096 and s == 4:
                points.append(kb.point(dict(place, control=True), t["w1"], t["w1"],
                                       labels=("triton w1", "triton w1 again"), control=True, line=214))
            points.append(kb.point(place, t["pairwise"], t["sum"],
                                   labels=("pairwise torch.add(out=)", "torch.sum(dim=0) + copy to bf16"),
                                   claim="a", line=175))
            points.append(kb.value(place, [gbytes / x * 1e6 for x in t["pairwise"]],
                                   what="pairwise torch.add effective bandwidth (S*M*N*4 + M*N*2 bytes / time)",
                                   unit="GB/s", line=175))
            points.append(kb.value(place, [gbytes / x * 1e6 for x in t["sum"]],
                                   what="sum(dim=0)+copy effective bandwidth", unit="GB/s", line=175))
            for w in (2, 4, 8):
                points.append(kb.point(place, t["w1"], t[f"w{w}"],
                                       labels=("triton reduce, 1 wave (BLOCK 2048)",
                                               f"triton reduce, {w} waves (BLOCK 2048)"), claim=None, line=214))
            points.append(kb.point(place, t["w1"], t["pairwise"],
                                   labels=("triton reduce, 1 wave (BLOCK 2048)", "pairwise torch.add(out=)"),
                                   claim=None, line=175))
        del keep, arms
    return {"points": points, "finding": " | ".join(notes)}


if __name__ == "__main__":
    r = run()
    for p in r["points"]:
        if p["kind"] == "comparison":
            print(p["place"], p["labels"], round(p["a_median"], 2), round(p["b_median"], 2), p["winner"])
    print(r["finding"])
