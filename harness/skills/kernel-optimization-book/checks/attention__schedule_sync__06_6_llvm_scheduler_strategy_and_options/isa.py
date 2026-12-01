"""Compile arms with FlyDSL's IR dump (one small launch each, in a child process) and report per arm: opcode md5,
VGPR / spill counts, packed f32 ops, instruction count. Usage: python3 isa.py <dumpdir> fa8_base dec_slp ..."""
import os, sys, re, json, hashlib, subprocess, glob
HERE = os.path.dirname(os.path.abspath(__file__))
DEC_T = ("/exp/aklr/aklr/plugins/aiter/provider/mla/impls/flydsl/flash_mla_with_kvcache_fp8_e4m3_lse_has_block_table_has_"
         "cache_seqlens_kv_cache_float8_e4m3fn_query_length1_n_heads96_page_size1/a41fafa05ca8a272.json")
SC = {"head_dim_v": 512, "sm_scale": 0.07216878235340118, "kv_scale": 1.0}

def read(path):
    s = open(path).read()
    ops = []
    for ln in s.split("\n"):
        t = ln.strip()
        if not t or t.startswith((".", ";", "//")) or t.endswith(":"):
            continue
        ops.append(t.split()[0])
    g = lambda k: (lambda m: int(m.group(1)) if m else None)(re.search(rf"\.{k}:\s*(\d+)", s))
    return {"opcode_md5": hashlib.md5(" ".join(ops).encode()).hexdigest()[:10], "n_ops": len(ops),
            "vgpr": g("vgpr_count"), "agpr": g("agpr_count"), "vgpr_spill": g("vgpr_spill_count"),
            "pk_fma": ops.count("v_pk_fma_f32"), "pk_mul": ops.count("v_pk_mul_f32"), "pk_add": ops.count("v_pk_add_f32"),
            "setprio": ops.count("s_setprio")}

if __name__ == "__main__" and sys.argv[1] == "--one":
    sys.path.insert(0, HERE); sys.path.insert(0, "/exp")
    import torch
    v = sys.argv[2]
    if v.startswith("fa8_"):
        import common as C
        x = C.inputs(1, 1024, 8, 1, 128)
        call, out = C.arm(v[4:], x, True); call()
    else:
        import kbcheck as kb
        import common as C
        task = C.dec_task([(8, 4096)])
        kb.accuracy(task, kb.load_dir(os.path.join(HERE, v)).run, task.cases[0])
    torch.cuda.synchronize(); sys.exit(0)

def isa(dumpdir, variants):
    res = {}
    for v in variants:
        d = os.path.join(dumpdir, v)
        env = dict(os.environ, FLYDSL_DUMP_IR="1", FLYDSL_DUMP_DIR=d, FLYDSL_RUNTIME_ENABLE_CACHE="0")
        subprocess.run([sys.executable, os.path.abspath(__file__), "--one", v], env=env, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=900)
        res[v] = {os.path.basename(os.path.dirname(p)): read(p) for p in sorted(glob.glob(os.path.join(d, "*", "*final_isa.s")))}
    return res

if __name__ == "__main__":
    for v, r in isa(sys.argv[1], sys.argv[2:]).items():
        for k, x in r.items():
            print(v, k, json.dumps(x))
