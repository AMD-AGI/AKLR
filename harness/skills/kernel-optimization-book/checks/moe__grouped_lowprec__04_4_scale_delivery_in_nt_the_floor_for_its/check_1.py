"""moe/grouped_lowprec.md section 4 "Scale delivery in NT: the floor for its scale-slab layout", line 115
(evidence E14, E41):

  115: "On independent accumulators the scaled form of an fp8 MFMA costs no extra cycles. (field, E14, E41) Dense:
        scaled 3068 vs unscaled 3093 TF/s; grouped wgrad 807 -> 807 us with the scale operand removed: there scale
        cost is load issue and registers. (field, E41) Back-to-back fp4 16x16x128 scaled MFMAs took ~18.5 instead
        of ~17 cycles each, and VALU from the same wave between scaled MFMAs cost 1.5-31% more cycles per MFMA than
        between unscaled ones."

E14's kernels (Turbo's dense MXFP8 down projection, the grouped MXFP8 wgrad) are not on this machine. E41's relation
is rebuilt in mfma.hip: four independent accumulator chains of v_mfma_scale_f32_*_f8f6f4 against the same loop with
v_mfma_f32_*_f8f6f4 (inline asm, same registers, same order), NV independent-chain v_fma_f32 after each MFMA.
Ruler: kbcheck's graph timer on the whole kernel (not s_memtime of one wave as E41): 256 workgroups of 4 waves is
one wave per SIMD (E41's single-wave case, every SIMD at once); 1024 workgroups is four waves per SIMD, where a
second wave's MFMAs may fill the issue gaps. The scaled arm runs with scale 127 (2^0) and is checked bit-identical
to the unscaled arm before timing.
"""
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb
import torch

from hipmod import Module

META = {"order": "moe__grouped_lowprec__04_4_scale_delivery_in_nt_the_floor_for_its", "page": "moe/grouped_lowprec.md",
        "statements": [115]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
ITERS = 2048
FORMATS = {0: "fp8", 4: "fp4"}
SHAPES = {16: "16x16x128", 32: "32x32x64"}
NVS = [0, 4, 12]
WAVES_PER_SIMD = {1: 256, 4: 1024}   # workgroups of 256 threads


def claim_of(fmt, shape, nv):
    """What line 115 / E41 says at this place: fp8 back-to-back equal; fp4 16x16x128 back-to-back scaled slower;
    with VALU between them scaled slower for fp8 16x16x128, fp4 16x16x128 and fp4 32x32x64; nothing else."""
    if nv == 0:
        return "tie" if fmt == 0 else ("a" if shape == 16 else None)
    return None if (fmt == 0 and shape == 32) else "a"


def run():
    torch.manual_seed(0)
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))  # for the clock only
    src = (torch.randint(-2**31, 2**31 - 1, (65536,), dtype=torch.int32, device="cuda") & 0x37373737).contiguous()
    points, notes = [], []
    for fmt, fname in FORMATS.items():
        for shape, sname in SHAPES.items():
            mods = {(sc, nv): Module(HERE / "mfma.hip", (f"FMT={fmt}", f"SHAPE={shape}", f"SCALED={sc}", f"NV={nv}"))
                    for sc in (0, 1) for nv in NVS}
            for waves, grid in WAVES_PER_SIMD.items():
                arms, keep = {}, []
                for nv in NVS:
                    outs = {}
                    for sc in (0, 1):
                        out = torch.zeros(grid * 256 * 17, dtype=torch.float32, device="cuda")
                        keep.append(out)
                        launch = mods[(sc, nv)].launcher("mfma_loop", grid, 256, src, out, ITERS, 127, 127)
                        launch()
                        torch.cuda.synchronize()
                        outs[sc] = out.clone()
                        arms[f"{'scaled' if sc else 'unscaled'} nv{nv}"] = launch
                    a, b = outs[0][:grid * 256 * 17], outs[1]
                    if not torch.equal(a, b) or not torch.isfinite(a).all():
                        raise RuntimeError(f"{fname} {sname} nv{nv}: scaled (scale 2^0) and unscaled outputs differ")
                if waves == 1 and fmt == 4 and shape == 16:
                    arms["unscaled nv0 (again)"] = arms["unscaled nv0"]
                times = kb.time_arms(task, arms)
                for nv in NVS:
                    place = {"op": "mfma_loop", "format": fname, "instr": sname, "valu_per_mfma": nv,
                             "waves_per_simd": waves, "chains": 4}
                    points.append(kb.point(place, times[f"unscaled nv{nv}"], times[f"scaled nv{nv}"],
                                           labels=(f"unscaled {sname} {fname}", f"scaled {sname} {fname}"),
                                           claim=claim_of(fmt, shape, nv), original=(waves == 1),
                                           line=115))
                    notes.append(f"{fname} {sname} nv{nv} w{waves}: unscaled {kb.summary(times[f'unscaled nv{nv}'])['median']:.1f} us, "
                                 f"scaled {kb.summary(times[f'scaled nv{nv}'])['median']:.1f} us")
                if "unscaled nv0 (again)" in times:
                    points.append(kb.point({"op": "mfma_loop", "format": fname, "instr": sname, "valu_per_mfma": 0,
                                            "waves_per_simd": waves, "chains": 4, "control": True},
                                           times["unscaled nv0"], times["unscaled nv0 (again)"],
                                           labels=("unscaled", "unscaled (again)"), control=True, line=115))
    return {"points": points, "finding": "; ".join(notes)}
