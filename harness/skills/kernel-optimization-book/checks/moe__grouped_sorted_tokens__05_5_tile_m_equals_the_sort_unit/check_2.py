"""moe/grouped_sorted_tokens.md, section 5 "Tile-M equals the sort unit", on E19's own kernel.

line 228 (E19): "Skip the padding rows a capped sort leaves. On an fp8 x MXFP4 MoE at 8-32 tokens whose sort capped
  each 32-row block at 16 routes, 16-row stage-2 tiles strided 32 rows cut stage 2 by 0.8-2.4% (unstrided: +68-73%),
  and skipping stage 1's MFMAs on the padding rows, occupancy re-raced, gained 1.6%."

Kernel: delivered b170772dab5a90d6 (SiTUv2, model dim 3584, inter 384, 896 experts, top-16, 8-32 tokens; its fold path
caps each 32-row sort block at 16 routes, stage 2 runs BM 16 with m_stride 32, BN 128). Arms are the same kernel with
the stage-2 dispatcher's arguments overridden (BM 32 = whole sort block; BN 256), and a stage-1 variant whose
``live_m_repeat`` is patched to the full tile (the padding-row MFMAs and epilogue run again), at the delivered waves
per EU. Readings are the whole MoE call. On this stack every inter-384 SiTUv2 kernel delivered (b170..., d4c3...)
reads about -3 dB SNR against aiter's baseline at every case, so variants are held to the delivered kernel's output
instead (same inputs): SNR >= 35 dB.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
from common import kb  # noqa: E402

META = {"order": "moe__grouped_sorted_tokens__05_5_tile_m_equals_the_sort_unit",
        "page": "moe/grouped_sorted_tokens.md", "statements": [228]}
FOLD_TOKENS = [8, 16, 32]
BIG_TOKENS = []  # 2048 and 9397 tokens were tried: tile-M 32 and tile-M 64 in a 64-row unit agree to only 22 dB
# with each other (25-26 dB against the baseline) on this inter-384 kernel, so no timing there; check_1 covers 218
INTER = 384
MIN_SNR = 35.0
SKIP_LINE = "live_m_repeat = FOLD_BLOCK_ROUTES // 16 if fold_tokens else m_repeat"
S1_64 = dict(tile_m=64, tile_n=128, tile_k=256, waves_per_eu=2, b_nt=0, xcd_swizzle=4)


def no_skip_variant():
    folder = kb.unpack_impl(c.B170)
    path = folder / "mixed_moe_gemm_2stage_common.py"
    text = path.read_text()
    assert text.count(SKIP_LINE) == 1, "the stage-1 padding-row skip moved: re-read the kernel"
    path.write_text(text.replace(SKIP_LINE, "live_m_repeat = m_repeat"))
    return kb.load_dir(folder)


def s2(bm, sbm=None):
    return dict(kind="layout", BM=bm, BN=256, BK=128, epilog="atomic", use_nt=False, SBM=sbm or bm, spart=None,
                fp8_route=False)


def run():
    mod = c.load(c.B170)
    noskip = no_skip_variant()
    task = c.task(c.B170, FOLD_TOKENS + BIG_TOKENS)
    points, snrs = [], {}
    base = {"op": "fused_moe", "model_dim": 3584, "inter_dim": INTER, "n_experts": 896, "topk": 16,
            "dtype": "mxfp8 x mxfp4"}
    for case, tokens in zip(task.cases, FOLD_TOKENS + BIG_TOKENS):
        place = dict(base, n_tokens=tokens, routes_per_expert=round(tokens * 16 / 896, 2))
        if tokens in FOLD_TOKENS:
            place["sort"] = "32-row unit capped at 16 routes"
            arms = {
                "stage-2 BM 16 strided 32 (padding rows skipped), BN 128": mod.run,
                "stage-2 BM 32 (whole sort block), BN 128": c.gemm2_arm(mod, BM=32, SBM=32),
                "stage-2 BM 16 strided 32, BN 256": c.gemm2_arm(mod, BN=256),
                "stage-2 BM 32 (whole sort block), BN 256": c.gemm2_arm(mod, BM=32, SBM=32, BN=256),
                "stage 1 MFMAs on padding rows (no skip)": noskip.run,
            }
            for label, fn in list(arms.items())[1:]:
                snr = c.snr_against(task, case, fn, mod.run)
                snrs[f"{tokens}: {label}"] = round(snr, 1)
                assert snr >= MIN_SNR, f"{label} at {case}: SNR {snr:.1f} dB against the delivered kernel"
            # an unstrided 16-row tile: this stage-2 GEMM owns one 32-row scale chunk per 16-row block (is_bm16),
            # so unstrided it reads the wrong scales; recorded, not timed
            snrs[f"{tokens}: stage-2 BM 16 unstrided"] = round(
                c.snr_against(task, case, c.gemm2_arm(mod, m_stride=None), mod.run), 1)
            if tokens == 8:
                arms["delivered (second label)"] = mod.run
            t = kb.time_kernels(task, case, arms)
            a16, a32 = "stage-2 BM 16 strided 32 (padding rows skipped), BN 128", "stage-2 BM 32 (whole sort block), BN 128"
            points.append(kb.point(dict(place, stage2_bn=128), t[a16], t[a32], labels=(a16, a32), claim="a",
                                   line=228, original=True))
            b16, b32 = "stage-2 BM 16 strided 32, BN 256", "stage-2 BM 32 (whole sort block), BN 256"
            points.append(kb.point(dict(place, stage2_bn=256), t[b16], t[b32], labels=(b16, b32), claim="a",
                                   line=228, original=True))
            n = "stage 1 MFMAs on padding rows (no skip)"
            points.append(kb.point(dict(place, part="stage-1 padding-row MFMA skip"), t[a16], t[n],
                                   labels=("stage 1 skips padding-row MFMAs", n), claim="a", line=228,
                                   original=True))
            if tokens == 8:
                points.append(kb.point(dict(place, arm=a16), t[a16], t["delivered (second label)"],
                                       labels=(a16, "same, second label"), control=True, line=228))
        else:
            place["sort"] = "64-row unit"
            ref = c.plan_arm(mod, tokens, INTER, 64, S1_64, **s2(64))
            arms = {"unit 64, tile-M 64, cached B": ref,
                    "unit 64, tile-M 32 (2 M-tiles/block), cached B": c.plan_arm(mod, tokens, INTER, 64, S1_64,
                                                                                 **s2(32, 64))}
            snr = c.snr_against(task, case, arms["unit 64, tile-M 32 (2 M-tiles/block), cached B"], ref)
            snrs[f"{tokens}: tile-M 32 vs tile-M 64"] = round(snr, 1)
            assert snr >= MIN_SNR, f"tile-M 32 at {case}: SNR {snr:.1f} dB against tile-M 64"
            t = kb.time_kernels(task, case, arms)
            a, b = arms
            points.append(kb.point(place, t[a], t[b], labels=(a, b), claim="a", line=218))
    return {"points": points, "snr_db": snrs,
            "finding": "whole-MoE readings of E19's stage-2 tile / stride and stage-1 padding skip, and tile-M 32 in a 64-row unit"}
