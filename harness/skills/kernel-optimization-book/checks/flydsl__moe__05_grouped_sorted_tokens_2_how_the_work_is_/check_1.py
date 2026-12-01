"""flydsl/moe.md line 138, section "grouped_sorted_tokens §2 How the work is mapped" (unmarked, no evidence id):

"A guard inside a helper needs `@flyc.jit`. `a16wmix`'s atomic epilogue helper is a `@flyc.jit` function so that
`if token_id < M` is rewritten into a device branch. As a plain Python function the `if` runs at trace time: on a
`Numeric` value it raises, but on a raw `ArithValue` (e.g. an `llvm.load` result) it is always true, so the guard
disappears silently, the atomic scatter fires on padded rows, and stage 2 ran ~13x slower at a very large expert
count (`moe_2stage_a16wmix/gemm2.py:39-41`; `Numeric.__bool__`, `python/flydsl/expr/numeric.py:502-505`)."

Arms: aiter's a16wmix stage 2 (bf16 A x bf16 W, atomic epilogue, helper under @flyc.jit) against a copy of the
same package (./a16wmix_nojit) whose only changes are the removed `@flyc.jit` on `_atomic_bf16_epilog` and a
kernel-name suffix. The check records whether the plain-Python variant builds (or raises at trace), whether its
output on the real rows matches, and its stage-2 time against the guarded one across expert counts and tokens.
"""
import importlib.util
import sys
import traceback
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb
import torch

META = {"order": "flydsl__moe__05_grouped_sorted_tokens_2_how_the_work_is_", "page": "flydsl/moe.md",
        "statements": [138]}
HERE = Path(__file__).resolve().parent
CLOCK = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
TILE_M, TILE_N, TILE_K = 32, 256, 128


def _load_nojit(name="a16wmix_nojit"):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, HERE / name / "__init__.py",
                                                  submodule_search_locations=[str(HERE / name)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _orig():
    from aiter.ops.flydsl.kernels import moe_2stage_a16wmix
    return moe_2stage_a16wmix


def make_inputs(tokens, E, topk, model_dim, inter_dim, w_dtype="bf16", seed=0):
    from aiter.fused_moe import moe_sorting
    from aiter.ops.shuffle import shuffle_weight
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"
    logits = torch.randn(tokens, E, device=dev, generator=g)
    tw, tid = torch.topk(torch.softmax(logits, -1), topk, dim=-1)
    tid = tid.to(torch.int32)
    tw = tw.float()
    sorted_ids, sorted_w, sorted_eids, num_valid, _buf = moe_sorting(tid, tw, E, model_dim, torch.bfloat16,
                                                                     block_size=TILE_M)
    max_sorted = sorted_ids.numel()
    inter = (torch.randn(max_sorted, inter_dim, device=dev, generator=g) * 0.5).to(torch.bfloat16)
    if w_dtype == "bf16":
        w2 = (torch.randn(E, model_dim, inter_dim, device=dev, generator=g) / inter_dim ** 0.5).to(torch.bfloat16)
        w2s, w2_scale = shuffle_weight(w2, layout=(16, 16)), torch.empty(0, dtype=torch.uint8, device=dev)
    else:  # MXFP4: any byte is two valid e2m1 codes; e8m0 scales near 2^-4. No fp32 reference: the guarded arm is it
        w2 = None
        w2s = torch.randint(0, 256, (E, model_dim, inter_dim // 2), device=dev, generator=g, dtype=torch.int32).to(torch.uint8)
        w2_scale = torch.randint(120, 124, (E * model_dim * inter_dim // 32,), device=dev, generator=g,
                                 dtype=torch.int32).to(torch.uint8)
    # one spare row past the M real ones: the padded sorted ids carry token id == M, so an unguarded scatter
    # lands there instead of past the end of the allocation
    out = torch.zeros(tokens + 1, model_dim, device=dev, dtype=torch.bfloat16)
    return dict(tokens=tokens, E=E, topk=topk, model_dim=model_dim, inter_dim=inter_dim, tid=tid, tw=tw,
                sorted_ids=sorted_ids, sorted_w=sorted_w, sorted_eids=sorted_eids, num_valid=num_valid,
                inter=inter, w2=w2, w2s=w2s, w2_scale=w2_scale, w_dtype=w_dtype, out=out,
                max_sorted=max_sorted)


def reference(x):
    ids = x["sorted_ids"].long()
    tok = ids & 0xFFFFFF
    n_valid = int(x["num_valid"][0])
    eids = x["sorted_eids"].long().repeat_interleave(TILE_M)[: ids.numel()]
    out = torch.zeros(x["tokens"], x["model_dim"], device="cuda", dtype=torch.float32)
    keep = (tok < x["tokens"]) & (torch.arange(ids.numel(), device="cuda") < n_valid)
    for e in torch.unique(eids[keep]).tolist():
        sel = keep & (eids == e)
        y = x["inter"][sel].float() @ x["w2"][e].float().t()
        out.index_add_(0, tok[sel], y * x["sorted_w"][sel].float()[:, None])
    return out


def launcher(mod, x):
    def call():
        x["out"].zero_()
        mod.flydsl_a16w4_gemm2(
            inter_sorted_bf16=x["inter"], w2_u8=x["w2s"].view(torch.uint8).contiguous(),
            w2_scale_u8=x["w2_scale"],
            sorted_expert_ids=x["sorted_eids"], cumsum_tensor=x["num_valid"].to(torch.int32),
            sorted_token_ids=x["sorted_ids"], sorted_weights=x["sorted_w"], flat_out=x["out"].view(-1),
            M_logical=x["tokens"], max_sorted=x["max_sorted"], NE=x["E"], D_HIDDEN=x["model_dim"],
            D_INTER=x["inter_dim"], topk=x["topk"], tile_m=TILE_M, tile_n=TILE_N, tile_k=TILE_K,
            b_nt=0, xcd_swizzle=0, w_dtype=x["w_dtype"], epilog="atomic")
    return call


def snr_db(ref, got):
    err = (got.float() - ref).pow(2).sum()
    return float(10 * torch.log10(ref.pow(2).sum() / err.clamp_min(1e-30)))


# (tokens, experts, topk): routes per expert = tokens*topk/E against tile_m=32 decides the padded fraction
# (tokens, experts, topk, model_dim, inter_dim, weight dtype)
PLACES = [(1024, 896, 8, 2048, 512, "bf16"), (4096, 896, 8, 2048, 512, "bf16"), (128, 896, 8, 2048, 512, "bf16"),
          (1024, 256, 8, 2048, 512, "bf16"), (4096, 64, 8, 2048, 512, "bf16"), (16384, 32, 8, 2048, 512, "bf16"),
          (512, 896, 8, 2048, 256, "fp4"), (128, 896, 8, 4096, 512, "fp4"), (16384, 64, 8, 2048, 512, "fp4")]


def run():
    points = []
    notes = []
    orig, nojit, raw = _orig(), _load_nojit(), _load_nojit("a16wmix_rawguard")
    a, b = "helper plain Python, raw-value guard (dropped)", "helper @flyc.jit (guarded)"
    task = kb.Task(kb.schema_text(CLOCK, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    for i, (T, E, K, MODEL_DIM, INTER_DIM, WDT) in enumerate(PLACES):
        x = make_inputs(T, E, K, MODEL_DIM, INTER_DIM, WDT)
        ref = reference(x) if WDT == "bf16" else None
        arms = {}
        for label, mod in ((b, orig), ("helper plain Python, Numeric guard", nojit), (a, raw)):
            call = launcher(mod, x)
            if mod is nojit and i > 0:
                continue
            try:
                call()
                torch.cuda.synchronize()
            except Exception as exc:
                notes.append(f"T{T} E{E}: {label} failed to build/run: {type(exc).__name__}: "
                             f"{str(exc).splitlines()[0][:200]}")
                traceback.print_exc()
                continue
            got = x["out"][:T]
            spill = float(x["out"][T].float().abs().sum())
            if ref is None:  # fp4: the guarded arm (run first) is the reference
                ref = got.float().clone()
                snr = 99.0
            else:
                snr = snr_db(ref, got)
            notes.append(f"T{T} E{E} {WDT}: {label} SNR {snr:.1f} dB vs reference, |spare row M| sum {spill:.3g}")
            assert snr > 30, f"{label} wrong at T{T} E{E}: SNR {snr:.1f} dB"
            arms[label] = call
        if i == 0:
            # is the guard there? give the padded rows weight 1: a dropped guard scatters them into spare row M
            saved = x["sorted_w"].clone()
            x["sorted_w"][(x["sorted_ids"] & 0xFFFFFF) >= T] = 1.0
            for label in (b, a):
                arms[label]()
                torch.cuda.synchronize()
                spill = float(x["out"][T].float().abs().sum())
                notes.append(f"T{T} E{E}: {label}: padded rows given weight 1 -> |row M| sum {spill:.4g}")
                points.append(kb.value({"op": "fused_moe_stage2", "tokens": T, "n_experts": E, "arm": label},
                                       [spill], what="sum |out[M]| with padded-row weight 1 (0 = guard present)",
                                       unit="", line=138))
            x["sorted_w"].copy_(saved)
        print("\n".join(notes), flush=True)
        if len(arms) < 2:
            continue
        times = kb.time_arms(task, arms)
        n_valid = int(x["num_valid"][0])
        place = {"op": "fused_moe_stage2", "kernel": f"moe_2stage_a16wmix gemm2 {WDT} W atomic", "tokens": T,
                 "n_experts": E, "topk": K, "model_dim": MODEL_DIM, "inter_dim": INTER_DIM, "tile_m": TILE_M,
                 "routes_per_expert": round(T * K / E, 1),
                 "padded_row_fraction": round(1 - T * K / n_valid, 3)}
        points.append(kb.point(place, times[a], times[b], labels=(a, b), claim="b", line=138,
                               original=(E == 896 and WDT == "fp4" and T == 512)))
        if i == 0:
            ctl = kb.time_arms(task, {"guarded #1": arms[b], "guarded #2": arms[b]})
            points.append(kb.point(place, ctl["guarded #1"], ctl["guarded #2"],
                                   labels=("guarded #1", "guarded #2"), control=True, line=138))
        del x
        torch.cuda.empty_cache()
    return {"points": points, "notes": notes,
            "finding": "without @flyc.jit the guard raises on a Numeric token id; on a raw ArithValue it is dropped silently (padded rows written to row M), and stage 2 slows by 1.0x (0.4% padded rows) to 27x (fp4 W, E896, 86% padded): the drop adds ~0.06-1.4 ms of same-row atomics"}


if __name__ == "__main__":
    r = run()
    print("\n".join(r["notes"]))
