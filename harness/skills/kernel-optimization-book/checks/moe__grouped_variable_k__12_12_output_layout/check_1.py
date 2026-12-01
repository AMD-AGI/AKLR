"""moe/grouped_variable_k.md §12 "Output layout", line 237 (E29):
"Pad free dims in the producer. A free dim that is 64 mod 128 elements leaves every other 1-byte operand row
straddling two 128 B lines and the last output tile ragged. Padding that dim in the quantizer and slicing the
result is byte-correct for any pad value, since the pad lands in sliced-off output columns, and lets the compile
prove the per-column store bound dead (_COL_SAFE). (field, E29) +3%."

The evidence's kernel (Primus-Turbo's tensorwise fp8 grouped wgrad) is not on this machine. The relation is measured
on a minimal Triton tensorwise-fp8 grouped wgrad kept beside this check (wgrad/kernel.py): C[g] = A[g]^T B[g],
operands [tokens, free] fp8 with the free dim contiguous, as the wgrad reads them. Arms, same kernel and tile:
  "pitch 2880, bounds compiled"        operands at the real free dim, M/N masks on loads and stores
  "pad 2944, tight C, store bound"     operands padded to 2944 (pad = garbage), C at the real 2880 pitch, masked store
  "pad 2944, padded C, no bounds"      operands and C padded to 2944, no masks at all, the result sliced (a view)
Line 231 (E28) is a correctness bug report in that same absent kernel: see the report.
"""
import sys; sys.path.insert(0, "/exp")
import os
import kbcheck as kb

META = {"order": "moe__grouped_variable_k__12_12_output_layout", "page": "moe/grouped_variable_k.md",
        "statements": [237]}
HERE = os.path.dirname(os.path.abspath(__file__))
CLOCK = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"

# (free dim M, free dim N, tokens per expert, experts): gpt-oss down projection 2880 x 2880 with 4 local experts at
# several token counts (K steps per tile), one aligned control dim (2816 = 22 x 128, no straddle) and one larger
# M x N where the tile count is far past 256 CUs.
# Tiles: 128x128x128 (4 waves) and 128x256x128 (8 waves), both 3 stages: the two fastest of a small sweep of this
# kernel; at BN = 256 a pad to 128 still leaves the last N tile ragged (2944 = 11.5 x 256).
T128 = dict(BM=128, BN=128, BK=128, num_warps=4, num_stages=3)
T256 = dict(BM=128, BN=256, BK=128, num_warps=8, num_stages=3)
PLACES = [(2880, 2880, 4096, 4, T128), (2880, 2880, 4096, 4, T256), (2880, 2880, 1024, 4, T128),
          (2880, 2880, 16384, 4, T256), (2880, 5760, 4096, 4, T256), (2816, 2816, 4096, 4, T128)]
PAD = 128


def run():
    import torch
    wg = kb.load_dir(os.path.join(HERE, "wgrad"))
    task = kb.Task(kb.schema_text(CLOCK, axes={"n": 1024, "k": 7168}, workloads=[{"m": 64}]))
    points = []
    notes = []
    torch.manual_seed(0)
    for M, N, T, G, cfg in PLACES:
        Mp, Np = -(-M // PAD) * PAD, -(-N // PAD) * PAD
        K = T * G
        offs = torch.arange(0, K + 1, T, dtype=torch.int32, device="cuda")
        a32 = torch.randn(K, M, device="cuda")
        b32 = torch.randn(K, N, device="cuda")
        sa, sb = float(a32.abs().max() / 448), float(b32.abs().max() / 448)
        a8 = (a32 / sa).to(torch.float8_e4m3fn)
        b8 = (b32 / sb).to(torch.float8_e4m3fn)
        # padded producer: the pad holds garbage (any value is byte-correct)
        a8p = torch.full((K, Mp), 1.0, device="cuda").to(torch.float8_e4m3fn)
        b8p = torch.full((K, Np), -3.0, device="cuda").to(torch.float8_e4m3fn)
        a8p[:, :M] = a8
        b8p[:, :N] = b8
        c_real = torch.empty(G * M, N, dtype=torch.bfloat16, device="cuda")
        c_tight = torch.empty(G * M, N, dtype=torch.bfloat16, device="cuda")
        c_pad = torch.empty(G * Mp, Np, dtype=torch.bfloat16, device="cuda")
        arms = {
            "pitch real, bounds compiled": lambda: wg.launch(a8, b8, c_real, offs, sa, sb, M, N, M, **cfg),
            "pad to 128, tight C, store bound": lambda: wg.launch(a8p, b8p, c_tight, offs, sa, sb, M, N, M, **cfg),
            "pad to 128, padded C, no bounds": lambda: wg.launch(a8p, b8p, c_pad, offs, sa, sb, Mp, Np, Mp, **cfg),
        }
        for f in arms.values():
            f()
        torch.cuda.synchronize()
        ref = torch.stack([(a8[i*T:(i+1)*T].float().t() @ b8[i*T:(i+1)*T].float()) * (sa * sb) for i in range(G)])
        outs = {"pitch real, bounds compiled": c_real.view(G, M, N),
                "pad to 128, tight C, store bound": c_tight.view(G, M, N),
                "pad to 128, padded C, no bounds": c_pad.view(G, Mp, Np)[:, :M, :N]}
        for label, out in outs.items():
            d = out.float() - ref
            snr = 10 * torch.log10((ref * ref).sum() / (d * d).sum()).item()
            notes.append(f"M{M} N{N} T{T} G{G} {label}: SNR {snr:.1f} dB")
            assert snr > 40, (label, snr)   # bf16 output rounding of an fp32 sum is ~50 dB
        times = kb.time_arms(task, {**arms, "pitch real (again)": arms["pitch real, bounds compiled"]})
        place = {"op": "grouped_wgrad_fp8_tensorwise", "m_free": M, "n_free": N, "tokens_per_expert": T,
                 "experts": G, "tile": f"{cfg['BM']}x{cfg['BN']}x{cfg['BK']}"}
        a = "pad to 128, padded C, no bounds"
        b = "pitch real, bounds compiled"
        c = "pad to 128, tight C, store bound"
        aligned = (M % PAD == 0 and N % PAD == 0)
        points.append(kb.point(place, times[a], times[b], labels=(a, b), claim=None if aligned else "a",
                               original=(M, N, T, G) == (2880, 2880, 4096, 4), line=237))
        notes.append(f"M{M} N{N} T{T} G{G} {place['tile']}: real {kb.summary(times[b])['median']:.1f} us")
        points.append(kb.point(dict(place, compare="tight C"), times[c], times[b], labels=(c, b),
                               claim=None if aligned else "a", original=False, line=237))
        if (M, N, T, G) == (2880, 2880, 4096, 4) and cfg is T128:
            points.append(kb.point(dict(place, compare="control"), times[b], times["pitch real (again)"],
                                   labels=(b, "pitch real (again)"), control=True, line=237))
        del a8, b8, a8p, b8p, c_real, c_tight, c_pad, a32, b32
    return {"points": points, "finding": "; ".join(notes)}
