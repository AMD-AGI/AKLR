"""Register facts of one variant's compiled kernel at one m, in a fresh process with FlyDSL's ISA dump on and its
cache off: python3 isa.py <variant folder> <m>  ->  one JSON line {vgpr, agpr, spill, sgpr_spill, scratch}.
Compiles only (the builder's launcher), runs no kernel; with n and k given (a launcher that compiles on its first
call) it makes one call on zero tensors."""
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path


def facts(folder, m, n=None, k=None):
    import subprocess
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=tmp, FLYDSL_RUNTIME_ENABLE_CACHE="0",
                   KBCHECK_NO_TRACER="1")
        proc = subprocess.run([sys.executable, __file__, "--compile", str(folder), str(m)] + ([str(n), str(k)] if n else []), env=env,
                              capture_output=True, text=True, timeout=600)
        if proc.returncode:
            raise RuntimeError(proc.stderr[-2000:])
        isas = [p for p in Path(tmp).rglob("*.s")]
        out = {}
        for p in isas:
            text = p.read_text()
            for key in ("vgpr_count", "agpr_count", "vgpr_spill_count", "sgpr_spill_count",
                        "private_segment_fixed_size"):
                found = re.findall(rf"\.{key}:\s+(\d+)", text)
                if found:
                    out[key] = max(out.get(key, 0), max(int(x) for x in found))
            out["s_nop"] = out.get("s_nop", 0) + len(re.findall(r"^\s+s_nop", text, re.M))
            body = "\n".join(l.split(";")[0].strip() for l in text.splitlines()
                             if re.match(r"^\s+[a-z_][a-z0-9_]*\b", l) and not l.strip().startswith("."))
            out["isa_md5"] = hashlib.md5(body.encode()).hexdigest()[:12]
        out["files"] = len(isas)
        return out


if __name__ == "__main__" and sys.argv[1] == "--compile":
    sys.path.insert(0, "/exp")
    import kbcheck as kb
    mod = kb.load_dir(sys.argv[2])
    if len(sys.argv) > 4:  # a launcher that compiles on its first call: one real call on zero tensors
        import torch
        m, n, k = (int(x) for x in sys.argv[3:6])
        a = torch.zeros(m, k, dtype=torch.bfloat16, device="cuda")
        b = torch.zeros(n, k, dtype=torch.bfloat16, device="cuda")
        out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
        mod.run(a=a, b=b, trans_b=True, bias=None, out_dtype=torch.bfloat16, out=out)
        torch.cuda.synchronize()
    else:
        mod._launcher(int(sys.argv[3]))
elif __name__ == "__main__":
    print(json.dumps(facts(sys.argv[1], int(sys.argv[2]))))
