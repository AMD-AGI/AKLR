"""Compile recipe variants with FlyDSL's IR dump and print, per variant, the final-ISA opcode md5, the md5 of the
register-normalised instruction stream, VGPR count and the QK loop region's class string.
Usage: python3 isa_check.py <dumpdir> <variant>...   (one small causal launch per variant: B1 S1024 H8 HKV1 D128)"""
import os, sys, re, json, hashlib, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))

def read(path):
    s = open(path).read()
    ops, full = [], []
    for ln in s.split("\n"):
        t = ln.strip()
        if not t or t.startswith((".", ";", "//")) or t.endswith(":"):
            continue
        ops.append(t.split()[0]); full.append(re.sub(r"[vsa]\[?\d+(:\d+)?\]?", "R", t))
    m = re.search(r"\.vgpr_count:\s*(\d+)", s)
    segs, cur = [], {}
    for o in ops:  # per s_barrier-delimited segment: count of each class
        if o == "s_barrier":
            segs.append(cur); cur = {}; continue
        c = ("mfma" if "mfma" in o else "ds_read" if o.startswith("ds_read") else "ds_write" if o.startswith("ds_write")
             else "vmem" if o.startswith(("buffer_", "global_")) else "exp" if "exp" in o else "valu" if o.startswith("v_") else None)
        if c:
            cur[c] = cur.get(c, 0) + 1
    segs.append(cur)
    return {"opcode_md5": hashlib.md5(" ".join(ops).encode()).hexdigest(),
            "stream_md5": hashlib.md5("\n".join(full).encode()).hexdigest(),
            "vgpr": int(m.group(1)) if m else None, "n_ops": len(ops), "segments": segs}

if __name__ == "__main__" and sys.argv[1] == "--one":
    sys.path.insert(0, HERE)
    import common as C, torch
    x = C.inputs(1, 1024, 8, 1, 128)
    call, out = C.arm(sys.argv[2], x, True); call(); torch.cuda.synchronize()
    sys.exit(0)

def isa(dumpdir, variants):
    res = {}
    for v in variants:
        d = os.path.join(dumpdir, v)
        env = dict(os.environ, FLYDSL_DUMP_IR="1", FLYDSL_DUMP_DIR=d, FLYDSL_RUNTIME_ENABLE_CACHE="0")
        subprocess.run([sys.executable, os.path.abspath(__file__), "--one", v], env=env, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=600)
        res[v] = read(os.path.join(d, "flash_attn_dualwave_swp_fp8_bn128_kernel_0", "22_final_isa.s"))
    return res

if __name__ == "__main__":
    print(json.dumps(isa(sys.argv[1], sys.argv[2:]), indent=1))
