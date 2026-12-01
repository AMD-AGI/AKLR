"""Compile kernels with FlyDSL's ISA dump on and print, as JSON, what each final ISA says: kernel name, VGPRs,
AGPRs, LDS bytes, scratch, atomic instructions. Run as its own process (the dump env must be set before the first
compile, and the runtime cache off so every kernel is really compiled):
    python3 isa_probe.py stage1 <tokens> <waves_per_eu|none>     # stage 1 of the delivered Kimi-K3 fused MoE
    python3 isa_probe.py a16w2 <w_dtype> <epilog> <waves_per_eu|none> [via_dispatch]
"""
import hashlib, json, os, re, sys, tempfile

DUMP = tempfile.mkdtemp(prefix="isa_probe_")
os.environ["FLYDSL_DEBUG_DUMP_ASM"] = "1"
os.environ["FLYDSL_DUMP_DIR"] = DUMP
os.environ["FLYDSL_RUNTIME_ENABLE_CACHE"] = "0"
sys.path.insert(0, "/exp")

IMPL = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
        "fused_moe_situv2_act_quant8_gate_up_interleaved_model_dim3584_n_experts896_topk16_inter_dim384/"
        "a4476f79f5fc47c8.json")


def isa_facts():
    out = {}
    for name in sorted(os.listdir(DUMP)):
        path = os.path.join(DUMP, name, "22_final_isa.s")
        if not os.path.exists(path):
            continue
        text = open(path).read()
        def num(key):
            m = re.search(r"^\s*\.%s:\s+(\d+)" % re.escape(key), text, re.M)
            return int(m.group(1)) if m else None
        out[name] = {"vgpr": num("vgpr_count"), "agpr": num("agpr_count"), "sgpr": num("sgpr_count"),
                     "lds": num("group_segment_fixed_size"), "scratch": num("private_segment_fixed_size"),
                     "atomics": len(re.findall(r"^\s*(?:buffer|global)_atomic", text, re.M)),
                     "isa_md5": hashlib.md5(text.replace(name, "K").encode()).hexdigest()[:12]}
    return out


def schema(tokens):
    import json as _j
    import kbcheck as kb
    raw = _j.loads(open(IMPL).read())
    raw["workloads"] = [{"axes": {"n_tokens": n}, "scalars": {"beta": 4.0, "linear_beta": 25.0}} for n in tokens]
    raw["kernel"] = {"language": "flydsl", "targets": raw["kernel"]["targets"], "entry_point": "kernel.py::run",
                     "sources": []}
    contract = kb.registry().for_schema_json(raw)
    point = contract.point_from_json(raw, raw["workloads"][0]["axes"])
    return contract.narrow(point, workloads=raw["workloads"], kernel=raw["kernel"]).schema_text()


def stage1(tokens, waves):
    import kbcheck as kb, torch
    task = kb.Task(schema((tokens,)))
    mod = kb.load_dir(kb.unpack_impl(IMPL, tempfile.mkdtemp()))
    plan = mod._plan

    def patched(t, i):
        bm, s1, s2 = plan(t, i)
        return bm, {**s1, "waves_per_eu": waves}, s2
    mod._plan = patched
    with kb.card():
        mod.run(**task.kernel_call(task.cases[0]))
        torch.cuda.synchronize()
    return {k: v for k, v in isa_facts().items() if "moe1" in k}


def a16w2(w_dtype, epilog, waves, via_dispatch=False):
    """The a16w4/a16wi4 stage 2 of aiter at model_dim 2048, inter 512, 16 experts, top-4, 64 tokens, on random
    bytes (only the compiled code is read). With via_dispatch, the epilog is not passed: aiter's
    compile_flydsl_moe_stage2 is called with mode=<epilog> and the epilog it hands the builder is recorded."""
    import torch
    from aiter.ops.flydsl.kernels import moe_2stage_a16wmix as pkg
    from aiter.ops.flydsl.kernels.moe_2stage_a16wmix import gemm2 as g2
    seen = {}
    if via_dispatch:
        from aiter.ops.flydsl import moe_kernels as mk
        real = g2.compile_gemm2_a16w4_port

        def spy(*a, **kw):
            seen.update({k: kw.get(k) for k in ("epilog", "waves_per_eu", "topk")})
            return real(*a, **kw)
        g2.compile_gemm2_a16w4_port = spy
        mk.compile_flydsl_moe_stage2(model_dim=2048, inter_dim=512, experts=16, topk=4, tile_m=32, tile_n=256,
                                     tile_k=256, doweight_stage2=True, a_dtype="bf16", b_dtype=w_dtype,
                                     out_dtype="bf16", waves_per_eu=waves, mode=epilog)
        g2.compile_gemm2_a16w4_port = real
        return {"dispatch_passed": seen}
    dev = "cuda"
    NE, H, I, topk, M, BM = 16, 2048, 512, 4, 64, 32
    routes = M * topk
    max_sorted = ((routes + NE * BM + BM - 1) // BM) * BM
    nblk = max_sorted // BM
    tok = torch.arange(routes, device=dev, dtype=torch.int32)
    ids = torch.full((max_sorted,), M, device=dev, dtype=torch.int32)
    ids[:routes] = ((tok % topk) << 24) | (tok // topk)
    eids = (torch.arange(nblk, device=dev, dtype=torch.int32) % NE)
    cumsum = torch.tensor([routes], device=dev, dtype=torch.int32)
    a = torch.randn(max_sorted, I, device=dev, dtype=torch.bfloat16) * 0.1
    w = torch.randint(0, 256, (NE * H * I // 2,), device=dev, dtype=torch.uint8)
    sc = torch.full((NE * H * (I // 16) * 2,), 0x3f, device=dev, dtype=torch.uint8)
    sw = torch.rand(max_sorted, device=dev, dtype=torch.float32)
    rows = M * topk if epilog == "reduce" else M
    out = torch.zeros(rows * H, device=dev, dtype=torch.bfloat16)
    pkg.flydsl_a16w4_gemm2(inter_sorted_bf16=a, w2_u8=w, w2_scale_u8=sc, sorted_expert_ids=eids,
                           cumsum_tensor=cumsum, sorted_token_ids=ids, sorted_weights=sw, flat_out=out,
                           M_logical=M, max_sorted=max_sorted, NE=NE, D_HIDDEN=H, D_INTER=I, topk=topk,
                           tile_m=BM, tile_n=256, tile_k=256, waves_per_eu=waves, w_dtype=w_dtype, epilog=epilog)
    torch.cuda.synchronize()
    return {k: v for k, v in isa_facts().items() if "gemm2" in k}


if __name__ == "__main__":
    kind, args = sys.argv[1], sys.argv[2:]
    wv = lambda s: None if s == "none" else int(s)
    if kind == "stage1":
        res = stage1(int(args[0]), wv(args[1]))
    else:
        res = a16w2(args[0], args[1], wv(args[2]), len(args) > 3)
    print("ISA_PROBE " + json.dumps(res))
