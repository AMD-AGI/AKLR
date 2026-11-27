"""The waits the compiler put around the LDS reads of one ring-builder variant, from its final ISA:

    python3 isa_waits.py <variant folder> <m> <n> <k>   -> one line "ISA {json}"

Compiles the variant for m in a fresh process (one call on zero tensors) with FlyDSL's ISA dump on and its cache off, then over the gemv kernel's ISA counts: ds_read_b128 instructions, the s_waitcnt lines that wait on vmcnt
and are not the inline-asm ring barrier wait (the line after it is not s_barrier), and how many of those are vmcnt(0).
"""
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def waits(folder, m, n, k):
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_IR="1", FLYDSL_DUMP_DIR=tmp, FLYDSL_RUNTIME_ENABLE_CACHE="0",
                   KBCHECK_NO_TRACER="1")
        proc = subprocess.run([sys.executable, __file__, "--compile", str(folder), str(m), str(n), str(k)], env=env,
                              capture_output=True, text=True, timeout=600)
        if proc.returncode:
            raise RuntimeError(proc.stderr[-2000:])
        isas = [p for p in Path(tmp).rglob("*.s") if "gemv" in p.read_text()]
        if not isas:
            raise RuntimeError(f"no ISA dumped for {folder} m={m}")
        lines = [l.split(";")[0].strip() for l in isas[0].read_text().splitlines()]
        lines = [l for l in lines if re.match(r"^[a-z_][a-z0-9_]*\b", l)]
        out = {"ds_read_b128": 0, "compiler_vmcnt_waits": 0, "compiler_vmcnt0": 0, "asm_barrier_waits": 0,
               "lds_dma": 0}
        for i, l in enumerate(lines):
            if l.startswith("ds_read_b128"):
                out["ds_read_b128"] += 1
            if l.startswith("buffer_load_dwordx4") and " lds" in l:
                out["lds_dma"] += 1
            if l.startswith("s_waitcnt") and "vmcnt" in l:
                nxt = lines[i + 1] if i + 1 < len(lines) else ""
                if nxt.startswith("s_barrier"):
                    out["asm_barrier_waits"] += 1
                else:
                    out["compiler_vmcnt_waits"] += 1
                    out["compiler_vmcnt0"] += "vmcnt(0)" in l
        return out


if __name__ == "__main__" and sys.argv[1] == "--compile":
    sys.path.insert(0, "/exp")
    import kbcheck as kb
    import torch
    mod = kb.load_dir(sys.argv[2])
    m, n, k = (int(x) for x in sys.argv[3:6])
    a = torch.zeros(m, k, dtype=torch.bfloat16, device="cuda")
    b = torch.zeros(n, k, dtype=torch.bfloat16, device="cuda")
    out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
    mod.run(a=a, b=b, trans_b=True, bias=None, out_dtype=torch.bfloat16, out=out)  # compiles on its first call
    torch.cuda.synchronize()
elif __name__ == "__main__":
    print("ISA " + json.dumps(waits(sys.argv[1], *(int(x) for x in sys.argv[2:5]))))
