"""gemm/mainloop.md §4, line 259 (evidence E17):
"At unchanged occupancy, freed registers are not a gain by themselves. In one attention kernel, a change that freed 72
VGPRs and 72 AGPRs by re-reading an operand from LDS (256 more reads, still one wave per SIMD) cost -2.05%. Name the
specific gain the headroom is for before building it."

E17's kernel (gpt-oss D=64 attention backward, knob g3_kreg) is not on this machine. The relation is measured on a
microkernel built here (rule259_src.py, HIP 7.15 clang, gfx950): 4 waves, one per SIMD (128 KiB LDS, occupancy 1
in both arms, read from the ISA), REP=64 repetitions of KS=16 K steps, NB B fragments per step from LDS. Arm "hold":
the A fragments stay in VGPRs; arm "reread": re-read from LDS every step (frees ~34-46 VGPRs). Axis: NB (1, 2, 4),
the MFMAs per extra LDS read; and the grid, 256 or 1024 workgroups (1 or 4 workgroups per CU in sequence).
Timed with kbcheck's graph ruler (kernel time, cache flushed), 16 rounds. Both arms' outputs must be bitwise equal
to each other and to a host reference (small-integer bf16 inputs)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import hipmicro as hm  # noqa: E402
import rule259_src  # noqa: E402

kb = common.kb
META = {"order": "gemm__mainloop__05_4_register_plan_and_inline_asm_constrain", "page": "gemm/mainloop.md",
        "statements": [259]}
KS, REP = 16, 64


def reference(A, B, nb, groups):
    """C[(g*4+w)*nb+n][j*64+l] for the MFMA 16x16x32 layout: lane l holds row l%16, k-group l/16 of A and B."""
    import torch
    a = A.view(4, KS, 64, 8).float()  # [w][s][lane][8 bf16]
    b = B.view(KS, 4, 64, 8).float()
    am = a.view(4, KS, 4, 16, 8).permute(0, 3, 1, 2, 4).reshape(4, 16, KS * 32)   # [w][row][k]
    bm = b.view(KS, 4, 4, 16, 8).permute(1, 3, 0, 2, 4).reshape(4, 16, KS * 32)   # [n][col][k]
    out = torch.einsum("wrk,nck->wnrc", am, bm[:nb]) * REP                         # [w][n][row][col]
    # C index j*64+l for lane l, element j: row = (l//16)*4 + j, col = l % 16
    lane = torch.arange(64)
    rows = (lane // 16)[None, :] * 4 + torch.arange(4)[:, None]                   # [j][l]
    per = out[:, :, rows, (lane % 16)[None, :].expand(4, 64)].reshape(4, nb, 256)   # [w][n][j*64+l]
    return per.unsqueeze(0).expand(groups, 4, nb, 256).reshape(-1)


def run():
    import torch
    points, seen = [], []
    task = kb.Task(kb.schema_text(common.GEMM_TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 16}]))
    g = torch.Generator().manual_seed(0)
    A = torch.randint(-2, 3, (4 * KS * 64 * 8,), generator=g).to(torch.bfloat16).cuda()
    B = torch.randint(-2, 3, (KS * 4 * 64 * 8,), generator=g).to(torch.bfloat16).cuda()
    for nb in (1, 2, 4):
        for groups in (256, 1024):
            kernels, facts = {}, {}
            ref = reference(A.cpu(), B.cpu(), nb, groups).cuda()
            outs = {}
            for arm in ("hold", "reread"):
                hsaco, isa, _ = hm.build(rule259_src.source(arm, nb), tag=arm)
                facts[arm] = {"vgpr": hm.meta(isa, "vgpr_count"), "lds": hm.meta(isa, "group_segment_fixed_size")}
                kern = hm.Kernel(hsaco, f"k_{arm}_{nb}")
                outs[arm] = torch.full((groups * 4 * nb * 256,), float("nan"), device="cuda")
                kern(groups, 256, A, B, outs[arm], ("i", REP))
                wrong = int((outs[arm] != ref).sum())
                assert wrong == 0, f"{arm} nb={nb}: {wrong} outputs differ from the reference"
                kernels[arm] = kern.launcher(groups, 256, A, B, outs[arm], ("i", REP))
            times = kb.time_arms(task, {"A in VGPRs": kernels["hold"], "A re-read from LDS": kernels["reread"]})
            place = {"op": "LDS-fed MFMA loop (HIP microkernel)", "mfmas_per_extra_lds_read": nb,
                     "workgroups": groups, "waves_per_simd": 1, "vgpr_hold": facts["hold"]["vgpr"],
                     "vgpr_reread": facts["reread"]["vgpr"]}
            points.append(kb.point(place, times["A in VGPRs"], times["A re-read from LDS"],
                                   labels=("A in VGPRs", "A re-read from LDS"), claim=None, line=259))
            seen.append(f"nb={nb} groups={groups}: hold {kb.summary(times['A in VGPRs'])['median']:.1f} us "
                        f"({facts['hold']['vgpr']} VGPRs), reread {kb.summary(times['A re-read from LDS'])['median']:.1f}"
                        f" us ({facts['reread']['vgpr']} VGPRs)")
            if nb == 1 and groups == 256:
                again = kb.time_arms(task, {"A in VGPRs": kernels["hold"], "A in VGPRs again": kernels["hold"]})
                points.append(kb.point(place, again["A in VGPRs"], again["A in VGPRs again"],
                                       labels=("A in VGPRs", "A in VGPRs again"), control=True, line=259))
    return {"points": points, "finding": "; ".join(seen)}
