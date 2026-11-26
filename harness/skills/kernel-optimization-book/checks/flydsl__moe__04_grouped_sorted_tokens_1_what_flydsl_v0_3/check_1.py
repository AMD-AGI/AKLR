"""flydsl/moe.md, grouped_sorted_tokens §1 "What FlyDSL v0.3.2 ships", line 117 (unmarked):
"| `moe_2stage_a16wmix/` | ... | the same design (persistent above `4 · NUM_CU`, opt-in; aiter's `fused_moe` never
passes `persist` to it ...); the builder defaults `b_cache_mod=2`, but aiter's stage-2 host passes the row's `b_nt`,
0 when unset; line numbers differ |"

The code part is checked by reading (asserted below, no GPU): compile_gemm2_a16w4_port defaults b_cache_mod=2 and
persist=False; gemm2_a16w4_grid caps the grid only when persist and work > 4*NUM_CU; aiter's _flydsl_moe_stage2_impl
defaults b_nt=0 and its a16w branch forwards b_nt but no persist; flydsl_a16w4_gemm2 maps b_nt None -> 0.
What the difference does to the time is measured: aiter's copy of FlyDSL's a16wmix stage 2 (bf16 activations x
MXFP4 w2, atomic bf16 epilogue, tile 32x256xK, one tile per workgroup) built with b_cache_mod 0 (w2 loads cached,
what aiter's host passes when the row has no bnt) against b_cache_mod 2 (w2 loads non-temporal, the builder's
default). Places: TP8 (896 local experts, inter 384) at 16 / 893 / 9397 tokens; EP8 (112 of 896 local, inter 3072)
at 112 / 2732 tokens; model dim 3584, top-16. Moe sort and stage-1 inputs come from the delivered SiTUv2 kernel
(moe_common.py, copied from the order moe__grouped_sorted_tokens__02); stage-2 input is seeded random bf16.
"""
import gc
import importlib
import inspect
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb  # noqa: E402
import moe_common as mc  # noqa: E402

META = {"order": "flydsl__moe__04_grouped_sorted_tokens_1_what_flydsl_v0_3", "page": "flydsl/moe.md",
        "statements": [117]}

PLACES = [("tp8", 16), ("tp8", 893), ("tp8", 9397), ("ep8", 112), ("ep8", 2732)]
PKG = "aiter.ops.flydsl.kernels.moe_2stage_a16wmix"


def code_facts():
    gemm2 = importlib.import_module(PKG + ".gemm2")
    pkg = importlib.import_module(PKG)
    mk = importlib.import_module("aiter.ops.flydsl.moe_kernels")
    sig = inspect.signature(gemm2.compile_gemm2_a16w4_port).parameters
    facts = {"builder b_cache_mod default": sig["b_cache_mod"].default,
             "builder persist default": sig["persist"].default,
             "grid persistent only above NUM_CU*4": "if persist and total_work > NUM_CU * 4" in
             inspect.getsource(gemm2.gemm2_a16w4_grid), "NUM_CU": gemm2.NUM_CU,
             "stage2 host b_nt default": inspect.signature(mk._flydsl_moe_stage2_impl).parameters["b_nt"].default}
    src = inspect.getsource(mk._flydsl_moe_stage2_impl)
    call = src[src.index("flydsl_a16w4_gemm2("):]
    call = call[:call.index("\n        )")]
    facts["a16w call forwards b_nt"] = "b_nt=b_nt" in call
    facts["a16w call forwards persist"] = "persist" in call
    w = inspect.getsource(pkg.flydsl_a16w4_gemm2)
    facts["wrapper b_nt None -> 0"] = "_b_cache_mod = 0 if b_nt is None else b_nt" in w
    facts["line of compile_gemm1_a16w4_port"] = inspect.getsourcelines(
        importlib.import_module(PKG + ".gemm1").compile_gemm1_a16w4_port)[1]
    facts["line of compile_gemm2_a16w4_port"] = inspect.getsourcelines(gemm2.compile_gemm2_a16w4_port)[1]
    return facts


def _launcher(gemm2, st, inter_bf16, w2, w2_scale, out, tile_k, bcm):
    import torch
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
    from flydsl.runtime.device import get_rocm_arch

    ne, hidden, inter = w2.shape[0], out.shape[1], inter_bf16.shape[1]
    launch = gemm2.compile_gemm2_a16w4_port(
        BM=32, NE=ne, N_OUT=hidden, D_INTER=inter, TILE_N=256, TILE_K=tile_k, b_cache_mod=bcm, xcd_swizzle=1,
        waves_per_eu=None, w_dtype="fp4", persist=False, rocm_arch=str(get_rocm_arch()), epilog="atomic",
        topk=st.topk, reuse_lds=False, use_valid_token_count=False)
    max_m_blocks = int(st.sorted_expert_ids.numel())
    grid = gemm2.gemm2_a16w4_grid(32, N_OUT=hidden, TILE_N=256, max_m_blocks=max_m_blocks, persist=False)

    def go():
        _run_compiled(launch, inter_bf16.data_ptr(), w2.data_ptr(), w2_scale.data_ptr(),
                      st.sorted_expert_ids.data_ptr(), st.num_valid_ids.data_ptr(), st.sorted_ids.data_ptr(),
                      st.sorted_weights.data_ptr(), int(st.tokens), max_m_blocks, int(grid), out.data_ptr(),
                      torch.cuda.current_stream())
    return go


def run():
    import torch

    facts = code_facts()
    assert facts["builder b_cache_mod default"] == 2 and facts["stage2 host b_nt default"] == 0, facts
    assert facts["a16w call forwards b_nt"] and not facts["a16w call forwards persist"], facts
    gemm2 = importlib.import_module(PKG + ".gemm2")
    points, notes = [], [f"code: {facts}"]
    D = mc.delivered()
    k = D["kernel"]
    tasks = {"tp8": mc.tp_task(sorted({t for kind, t in PLACES if kind == "tp8"})),
             "ep8": mc.ep_task(sorted({t for kind, t in PLACES if kind == "ep8"}))}
    cached, nt = ("a16wmix stage 2, w2 loads cached (b_cache_mod 0, aiter host default)",
                  "a16wmix stage 2, w2 loads non-temporal (b_cache_mod 2, builder default)")
    for kind, tokens in PLACES:
        task = tasks[kind]
        call = task.kernel_call(f"n_tokens={tokens}")
        inter = call["w1"].shape[1] // 2
        tile_k = 128 if inter % 256 else 256
        st = mc.Staged(D, call, (32, {}, k._layout2(32, 256, 128, "atomic")), run_stage1=False)
        torch.manual_seed(0)
        inter_bf16 = (torch.randn(st.padded, inter, device="cuda") * 0.25).to(torch.bfloat16)
        w2, w2s = call["w2"].view(torch.uint8), call["w2_scale"].view(torch.uint8)
        dim = call["out"].shape[1]
        outs, arms = {}, {}
        for label, bcm in ((cached, 0), (nt, 2)):
            buf = torch.zeros(tokens, dim, dtype=torch.bfloat16, device="cuda")
            go = _launcher(gemm2, st, inter_bf16, w2, w2s, buf, tile_k, bcm)
            go()
            torch.cuda.synchronize()
            outs[label], arms[label] = buf, go
        assert int(torch.isnan(outs[cached]).sum()) == 0 and float(outs[cached].float().abs().max()) > 0
        acc = mc.same(outs[cached].float(), outs[nt].float())
        notes.append(f"{kind} {tokens}: nt against cached output SNR {acc['snr_db']:.1f} dB")
        assert acc["snr_db"] > 30, (kind, tokens, acc)
        arms[cached + " (2)"] = arms[cached]
        times = kb.time_arms(task, arms, rounds=16)
        nb = st.sorted_expert_ids.numel()
        place = {"op": "fused_moe", "stage": "stage2", "kernel": "a16wmix (bf16 x MXFP4), atomic, one tile per WG",
                 "n_tokens": tokens, "n_experts": 112 if kind == "ep8" else 896, "global_experts": 896,
                 "inter_dim": inter, "topk": 16, "model_dim": dim, "tile": f"32x256x{tile_k}",
                 "padded_m_blocks": nb, "valid_m_blocks": int(st.num_valid_ids[0]) // 32}
        points.append(kb.point(place, times[cached], times[cached + " (2)"], labels=(cached, cached + " (2)"),
                               control=True, line=117))
        points.append(kb.point(place, times[cached], times[nt], labels=(cached, nt), line=117))
        del st, call, outs, arms, inter_bf16
        gc.collect()
        torch.cuda.empty_cache()
    return {"points": points, "notes": notes,
            "finding": "a16wmix stage 2: w2 loads cached (aiter's host default b_nt 0) against non-temporal "
                       "(the builder's default b_cache_mod 2)"}


if __name__ == "__main__":
    import json

    result = run()
    for line in kb.verdict_lines(result["points"]):
        print(line)
    print(json.dumps(result["notes"], indent=1))
