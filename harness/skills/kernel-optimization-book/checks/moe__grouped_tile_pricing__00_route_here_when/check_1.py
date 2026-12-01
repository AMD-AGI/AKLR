"""moe/grouped_tile_pricing.md, section "Route here when", line 41 (no evidence cited):
  "- A grouped kernel runs its main loop at dense speed and still trails dense by 10% or more."

The line is a routing condition, not a relation. What it presupposes, and what this check measures, is the size
of the gap a grouped GEMM keeps to dense when its main loop is the dense one: aiter's Triton grouped GEMM
(sonicmoe _grouped_gemm_kernel, bf16, rows split evenly over G groups, G weights [K, N]) against the SAME kernel
with the SAME config at E = 1 (one weight, the same [G*m, K] rows, same FLOPs). Only the group dimension differs:
G weights, the per-tile group lookup, the +G-1 dead M blocks of the launch bound, ragged tiles. hipBLASLt
(torch.mm) is read as a second dense reference. Claim 'a': the dense arm is faster.
The timing task is only AKLR's clock (graph replay, cache flushed before each call)."""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_tile_pricing__00_route_here_when", "page": "moe/grouped_tile_pricing.md",
        "statements": [41]}

CLOCK = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_a8w8_a_float8_e4m3fn_b_shuffled_n6288_k7168/2d5f180c8ce22cf3.json"

# (G, m per group, N, K): many tokens per group (compute-bound), the 256-row tile boundary, few tokens per
# group (m < 128, weight-bytes-bound), a short K (few K iterations per tile)
PLACES = [(8, 4096, 4096, 4096), (8, 2048, 4096, 4096), (8, 1024, 4096, 4096), (8, 512, 4096, 4096), (8, 256, 7168, 2048), (32, 128, 4096, 4096),
          (64, 32, 2048, 4096), (8, 2048, 4096, 512)]


def run():
    import torch
    import aiter.ops.triton.moe.sonicmoe as sm
    pick = sm.get_grouped_gemm_fwd_config
    task = kb.Task(kb.schema_text(CLOCK, workloads=[{"m": 8}]))
    points = []
    for G, m, N, K in PLACES:
        cfg = pick(N, K, G, False, False)
        sm.get_grouped_gemm_fwd_config = lambda *args, cfg=cfg: dict(cfg)   # one config for both arms
        torch.manual_seed(0)
        a = torch.randn(G * m, K, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(G, K, N, device="cuda", dtype=torch.bfloat16) / K ** 0.5
        w1 = w[:1].contiguous()
        cu = torch.arange(0, G + 1, device="cuda", dtype=torch.int32) * m
        cu1 = torch.tensor([0, G * m], device="cuda", dtype=torch.int32)
        out_g = torch.empty(G * m, N, device="cuda", dtype=torch.bfloat16)
        out_d = torch.empty(G * m, N, device="cuda", dtype=torch.bfloat16)
        w_copy = torch.empty_like(w)
        sm.grouped_gemm(a, w, cu, out=out_g)
        sm.grouped_gemm(a, w1, cu1, out=out_d)
        ref_g = torch.cat([a[i * m:(i + 1) * m].float() @ w[i].float() for i in range(G)])
        ref_d = a.float() @ w1[0].float()
        for name, y, ref in (("grouped", out_g, ref_g), ("dense", out_d, ref_d)):
            snr = 10 * torch.log10(ref.pow(2).mean() / (y.float() - ref).pow(2).mean()).item()
            assert snr > 40, f"{name} triton grouped_gemm SNR {snr:.1f} dB at {G, m, N, K}"
        del ref_g, ref_d
        arms = {"triton grouped, E=G weights": lambda: sm.grouped_gemm(a, w, cu, out=out_g),
                "triton same kernel, E=1 (dense)": lambda: sm.grouped_gemm(a, w1, cu1, out=out_d),
                "hipBLASLt mm, one weight": lambda: torch.mm(a, w1[0], out=out_d),
                "copy of the G weights": lambda: w_copy.copy_(w)}
        if (G, m) == (8, 512):
            arms["triton same kernel, E=1 (control)"] = lambda: sm.grouped_gemm(a, w1, cu1, out=out_d)
        t = kb.time_arms(task, arms, rounds=16)
        place = {"op": "grouped_gemm", "dtype": "bf16", "groups": G, "m_per_group": m, "n": N, "k": K,
                 "tiles": (G * m // cfg["BLOCK_M"] + G - 1) * -(-N // cfg["BLOCK_N"]),
                 "block": f"{cfg['BLOCK_M']}x{cfg['BLOCK_N']}x{cfg['BLOCK_K']}"}
        points.append(kb.point(place, t["triton same kernel, E=1 (dense)"], t["triton grouped, E=G weights"],
                               labels=("triton same kernel, E=1 (dense)", "triton grouped, E=G weights"),
                               claim="a", original=False, line=41))
        points.append(kb.point(place, t["hipBLASLt mm, one weight"], t["triton grouped, E=G weights"],
                               labels=("hipBLASLt mm, one weight", "triton grouped, E=G weights"),
                               original=False, line=41))
        # the HBM floor of reading the G weights once: half a copy (a copy reads and writes them)
        points.append(kb.value(place, [x / 2 for x in t["copy of the G weights"]],
                               what="weight-read floor (half a copy of the G weights)", line=41))
        if "triton same kernel, E=1 (control)" in t:
            points.append(kb.point(place, t["triton same kernel, E=1 (dense)"],
                                   t["triton same kernel, E=1 (control)"],
                                   labels=("triton same kernel, E=1 (dense)", "triton same kernel, E=1 (control)"),
                                   control=True, line=41))
        sm.get_grouped_gemm_fwd_config = pick
        del a, w, w1, out_g, out_d, w_copy
    return {"points": points,
            "finding": "gap of aiter's Triton grouped GEMM (bf16) to the same kernel and config at one group, per place"}
