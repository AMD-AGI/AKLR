"""moe/grouped_sorted_tokens.md section 2, stage 2 of moe_2stage_a16wmix.

line 125: "Persistent stage 2, capped at the CU count. mxfp_moe (...) and moe_2stage_a16wmix (optional) launch
min(work, NUM_CU) workgroups when the padded upper-bound work exceeds 4 * NUM_CU, and stride through [0, bound) by the
grid (...); with many experts the padded grid would otherwise over-launch mostly empty workgroups (...). *(field, E3)*
A persistent loop with no barrier between tiles, C staged per wave, beat one tile per workgroup by 3-5% on a dense
GEMM: race that form too."
line 133: "The non-persistent atomic stage 2 is HBM-bound: each tile reads a full fp4 weight column block with about 4%
L2 reuse; ..."
line 135: "Mask the padding rows out of the atomic scatter. ... *(field, E42)* By its source comment, FlyDSL's a16wmix
stage 2 ran ~13x slower at 896 experts, 39 -> ~490 us, when that guard was lost and its atomics fired on the padding
rows."

Arms: aiter's copy of FlyDSL's moe_2stage_a16wmix stage 2 (bf16 activations x MXFP4 weights, atomic bf16 epilogue,
tile 32x256xK), called as aiter's flydsl_a16w4_gemm2 calls it, on the sorted ids of the FlyDSL sort (block 32):
- one tile per workgroup over the padded upper-bound grid (persist=False, aiter's default);
- persistent: min(work, 256) workgroups striding over [0, bound), a barrier at the top of the loop (persist=True);
- the guard lost: E42's change (`@flyc.jit` taken off `_atomic_bf16_epilog`) does not trace on FlyDSL 0.5.0 ("cannot
  evaluate dynamic 'Boolean' as Python bool during tracing"), so the guard is widened instead: `token_id <= M` lets
  exactly the padding rows (token M) through to the atomic scatter (patched at run time from the installed file into
  a module of its own name). The output buffer has one spare row M so that their atomics land in memory of the check.
Places: TP8 (896 local experts, inter 384, tile_k 128) at 16 .. 9397 tokens; EP8 (112 of 896 local, inter 3072,
tile_k 256) at 112 and 2732 tokens. For line 133: bytes of w2 and scales of the experts the routes touch over the
non-persistent time, in TB/s (MI355X HBM: 8 TB/s).
"""
import gc
import importlib.util
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb  # noqa: E402
import moe_common as mc  # noqa: E402

META = {"order": "moe__grouped_sorted_tokens__02_2_how_the_work_is_mapped", "page": "moe/grouped_sorted_tokens.md",
        "statements": [125, 133, 135]}

PLACES = [("tp8", 16), ("tp8", 112), ("tp8", 893), ("tp8", 9397), ("ep8", 112), ("ep8", 2732)]
PKG = "aiter.ops.flydsl.kernels.moe_2stage_a16wmix"


def _unguarded():
    """aiter's a16wmix gemm2 whose atomic epilogue lets the padding rows (token M) through."""
    spec = importlib.util.find_spec(PKG + ".gemm2")
    text = Path(spec.origin).read_text()
    old = "        if token_id < i32_M:\n"
    assert text.count(old) == 1
    text = text.replace(old, "        if token_id <= i32_M:\n")
    old_name = '_name = f"gemm2_a16w4{_wd_tag}_port_'
    assert text.count(old_name) == 1
    text = text.replace(old_name, '_name = f"gemm2_a16w4{_wd_tag}_noguard_port_')
    path = Path(tempfile.mkdtemp(prefix="kb_a16_")) / "gemm2_noguard.py"
    path.write_text(text)
    name = PKG + ".gemm2_noguard"
    module = importlib.util.module_from_spec(importlib.util.spec_from_file_location(name, path))
    sys.modules[name] = module
    module.__spec__.loader.exec_module(module)
    return module


def _launcher(gemm2, st, inter_bf16, w2, w2_scale, out, tile_k, persist):
    import torch
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
    from flydsl.runtime.device import get_rocm_arch

    ne, hidden, inter = w2.shape[0], out.shape[1], inter_bf16.shape[1]
    launch = gemm2.compile_gemm2_a16w4_port(
        BM=32, NE=ne, N_OUT=hidden, D_INTER=inter, TILE_N=256, TILE_K=tile_k, b_cache_mod=0, xcd_swizzle=1,
        waves_per_eu=None, w_dtype="fp4", persist=persist, rocm_arch=str(get_rocm_arch()), epilog="atomic",
        topk=st.topk, reuse_lds=False, use_valid_token_count=False)
    max_m_blocks = int(st.sorted_expert_ids.numel())
    grid = gemm2.gemm2_a16w4_grid(32, N_OUT=hidden, TILE_N=256, max_m_blocks=max_m_blocks, persist=persist)

    def go():
        _run_compiled(launch, inter_bf16.data_ptr(), w2.data_ptr(), w2_scale.data_ptr(),
                      st.sorted_expert_ids.data_ptr(), st.num_valid_ids.data_ptr(), st.sorted_ids.data_ptr(),
                      st.sorted_weights.data_ptr(), int(st.tokens), max_m_blocks, int(grid), out.data_ptr(),
                      torch.cuda.current_stream())
    return go, grid


def run():
    import torch

    gemm2 = importlib.import_module(PKG + ".gemm2")
    loose = _unguarded()
    points, notes = [], []
    D = mc.delivered()
    k = D["kernel"]
    tasks = {"tp8": mc.tp_task(sorted({t for kind, t in PLACES if kind == "tp8"})),
             "ep8": mc.ep_task(sorted({t for kind, t in PLACES if kind == "ep8"}))}
    for kind, tokens in PLACES:
        task = tasks[kind]
        call = task.kernel_call(f"n_tokens={tokens}")
        inter = call["w1"].shape[1] // 2
        tile_k = 128 if inter % 256 else 256
        plan = (32, {}, k._layout2(32, 256, 128, "atomic"))
        st = mc.Staged(D, call, plan, run_stage1=False)
        torch.manual_seed(0)
        inter_bf16 = (torch.randn(st.padded, inter, device="cuda") * 0.25).to(torch.bfloat16)
        w2, w2s = call["w2"].view(torch.uint8), call["w2_scale"].view(torch.uint8)
        dim = call["out"].shape[1]
        outs, arms, grids = {}, {}, {}
        one, per, loose_l = ("a16wmix stage 2, one tile per workgroup over the padded grid",
                             "a16wmix stage 2, persistent min(work, 256)",
                             "a16wmix stage 2, padding rows not masked (guard lost)")
        for label, module, persist in ((one, gemm2, False), (per, gemm2, True), (loose_l, loose, False)):
            buf = torch.zeros(tokens + 1, dim, dtype=torch.bfloat16, device="cuda")
            go, grids[label] = _launcher(module, st, inter_bf16, w2, w2s, buf, tile_k, persist)
            go()
            torch.cuda.synchronize()
            outs[label] = buf
            arms[label] = go
        for label in (per, loose_l):
            acc = mc.same(outs[one][:tokens].float(), outs[label][:tokens].float())
            spare = float(outs[label][tokens].float().abs().sum())
            notes.append(f"{kind} {tokens}: {label} against one tile per workgroup: SNR {acc['snr_db']:.1f} dB on "
                         f"the token rows; |row M| sum {spare:.3g}; grid {grids[label]}")
            assert acc["snr_db"] > 30, (kind, tokens, label, acc)
        nan = int(torch.isnan(outs[one][:tokens]).sum())
        assert nan == 0 and float(outs[one][:tokens].float().abs().max()) > 0, (kind, tokens)
        arms[one + " (2)"] = arms[one]
        # line 133 is about the fp8-activation atomic stage 2: the delivered layout GEMM (aiter's mxfp_moe port) at
        # the delivered plan's stage-2 tile (atomic; at 9397 tokens, where the plan reduces, the 64x256x128 atomic tile)
        plan8 = k._plan(tokens, inter)
        if plan8[2]["epilog"] != "atomic":
            plan8 = (plan8[0], plan8[1], k._layout2(plan8[0], 256, 128, "atomic"))
        st8 = mc.Staged(D, call, plan8)
        fp8_l = "fp8 x MXFP4 layout stage 2 (delivered), one tile per workgroup"
        out8 = torch.zeros_like(call["out"])
        st8.stage2(out=out8)
        torch.cuda.synchronize()
        nan8 = int(torch.isnan(out8).sum())
        notes.append(f"{kind} {tokens}: {fp8_l}: {nan8} NaN")
        if nan8 == 0:
            arms[fp8_l] = lambda: st8.stage2()
        times = kb.time_arms(task, arms, rounds=16)
        experts = 112 if kind == "ep8" else 896
        nb = st.sorted_expert_ids.numel()
        place = {"op": "fused_moe", "stage": "stage2", "kernel": "a16wmix (bf16 x MXFP4)", "n_tokens": tokens,
                 "n_experts": experts, "global_experts": 896, "inter_dim": inter, "topk": 16, "model_dim": 3584,
                 "tile": f"32x256x{tile_k}", "padded_m_blocks": nb, "valid_m_blocks": int(st.num_valid_ids[0]) // 32,
                 "padded_tiles": nb * (dim // 256)}
        points.append(kb.point(place, times[one], times[one + " (2)"], labels=(one, one + " (2)"), control=True,
                               line=125))
        # the page offers the persistent grid against over-launching "mostly empty workgroups" with many experts
        many = nb * (dim // 256) > 4 * 256
        points.append(kb.point(place, times[per], times[one], labels=(per, one), claim="a" if many else None,
                               line=125))
        points.append(kb.point(place, times[one], times[loose_l], labels=(one, loose_l), claim="a", line=135,
                               original=(kind == "tp8")))
        ids = call["topk_ids"]
        if kind == "ep8":
            ids = mc.localize(call)["topk_ids"]
            ids = ids[ids < experts]
        touched = int(torch.unique(ids).numel())
        w2_bytes = touched * (dim * inter // 2 + dim * inter // 32)
        points.append(kb.value({**place, "experts_touched": touched}, [w2_bytes / (t * 1e-6) / 1e12 for t in times[one]],
                               what="w2 bytes of touched experts / stage-2 time (TB/s; HBM peak 8)", unit="TB/s",
                               line=133))
        if fp8_l in times:
            b2 = plan8[2]
            points.append(kb.value({**place, "kernel": "layout GEMM (fp8 x MXFP4)",
                                    "tile": f"{b2['BM']}x{b2['BN']}x{b2['BK']}", "experts_touched": touched},
                                   [w2_bytes / (t * 1e-6) / 1e12 for t in times[fp8_l]],
                                   what="w2 bytes of touched experts / stage-2 time (TB/s; HBM peak 8)", unit="TB/s",
                                   line=133))
        del st, st8, call, outs, arms, inter_bf16
        gc.collect()
        torch.cuda.empty_cache()
    return {"points": points, "notes": notes,
            "finding": "a16wmix stage 2: persistent against one tile per workgroup, the padding guard lost, and the "
                       "weight bandwidth"}


if __name__ == "__main__":
    import json

    result = run()
    for line in kb.verdict_lines(result["points"]):
        print(line)
    print(json.dumps(result["notes"], indent=1))
