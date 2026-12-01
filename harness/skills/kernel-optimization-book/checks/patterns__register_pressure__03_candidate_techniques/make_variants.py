"""Writes cap_<N>/kernel.py: the delivered n1024 k4096 bf16 GEMM with `amdgpu-num-vgpr`=N on its LDS-path kernel
(gemm_lds_kernel's launch, used at m in {512,1024,2048,4096}), set through value_attrs={"llvm.passthrough": ...}.
cap_none is the delivered source unchanged."""
import sys, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
SRC = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k4096/8558eb8e9b001462.json"
CALLS = ("        gemm_lds_kernel(A, B, C).launch(", "        gemm_kernel(A, B, C).launch(")

def source():
    d = json.load(open(SRC))
    sys.path.insert(0, "/exp"); import kbcheck as kb
    return kb.impl_sources(SRC)["kernel.py"]

def make(caps):
    s = source()
    assert all(s.count(c) == 1 for c in CALLS)
    out = {}
    for cap in caps:
        f = HERE / f"cap_{cap}"
        f.mkdir(exist_ok=True)
        if cap == "none":
            t = s
        else:
            t = s
            for c in CALLS:
                t = t.replace(c, c.replace("(A, B, C)", "(A, B, C, value_attrs={\"llvm.passthrough\": "
                                           f"[[\"amdgpu-num-vgpr\", \"{cap}\"]]}})"))
        (f / "kernel.py").write_text(t)
        out[cap] = f
    return out

if __name__ == "__main__":
    make(sys.argv[1:])
