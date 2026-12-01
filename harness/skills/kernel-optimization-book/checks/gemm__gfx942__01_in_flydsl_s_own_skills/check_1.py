"""gemm/gfx942.md, section "In FlyDSL's own skills", line 32 (unmarked, no evidence):
"| Tile sizes and the LDS budget (64 KB per CU) | gemm-optimization §1.4, §2.4, §14 step 3 |"

The row is a pointer plus one number, the LDS budget of gfx942. The number is a hardware limit, not a timing:
it is read here from the toolchain (hipcc compiles a kernel with N bytes of static LDS for gfx942 and gfx950 and
reports the limit it rejects at), from FlyDSL's own capacity table, and from this GPU's (gfx950) device properties.
No gfx942 card is in this container, so the limit is the compiler's model of gfx942, not a launch on one.
A timing control (one delivered FlyDSL GEMM under two labels) records the ruler's floor.
"""
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__gfx942__01_in_flydsl_s_own_skills", "page": "gemm/gfx942.md", "statements": [32]}

PROBE = r"""
#include <hip/hip_runtime.h>
__global__ void k(float* o) {
  __shared__ float s[NB / 4];
  s[threadIdx.x] = threadIdx.x;
  __syncthreads();
  o[threadIdx.x] = s[(threadIdx.x * 7) % (NB / 4)];
}
"""
SIZES = (65536, 65540, 163840, 163844)
CONTROL = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k4096/8558eb8e9b001462.json"


def compiles(arch: str, nbytes: int) -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "p.hip")
        with open(src, "w") as f:
            f.write(PROBE)
        r = subprocess.run(["hipcc", f"--offload-arch={arch}", "--cuda-device-only", "-c", f"-DNB={nbytes}", src,
                            "-o", os.path.join(tmp, "p.o")], capture_output=True, text=True)
        return r.returncode == 0


def run():
    import torch
    from flydsl.runtime.device import SMEM_CAPACITY_MAP

    points = []
    limits = {}
    for arch in ("gfx942", "gfx950"):
        ok = {n: compiles(arch, n) for n in SIZES}
        limit = max([n for n in SIZES if ok[n]], default=0)
        limits[arch] = (limit, ok)
        points.append(kb.value({"op": "gemm", "arch": arch, "source": "hipcc static LDS limit per workgroup"},
                               [float(limit)], what="largest static LDS (bytes) among "
                               f"{SIZES} that hipcc accepts; accepted={ok}", unit="bytes",
                               claimed=65536.0 if arch == "gfx942" else None, line=32, original=arch == "gfx942"))
        points.append(kb.value({"op": "gemm", "arch": arch, "source": "flydsl SMEM_CAPACITY_MAP"},
                               [float(SMEM_CAPACITY_MAP[arch])], what="FlyDSL's LDS bytes per CU", unit="bytes",
                               claimed=65536.0 if arch == "gfx942" else None, line=32))
    props = torch.cuda.get_device_properties(0)
    points.append(kb.value({"op": "gemm", "arch": props.gcnArchName.split(":")[0], "source": "device properties"},
                           [float(props.shared_memory_per_block)], what="shared_memory_per_block of this GPU",
                           unit="bytes", line=32))
    points.append(kb.value({"op": "gemm", "arch": props.gcnArchName.split(":")[0], "source": "device properties"},
                           [float(props.shared_memory_per_multiprocessor)],
                           what="shared_memory_per_multiprocessor of this GPU", unit="bytes", line=32))

    # the ruler's floor: one delivered FlyDSL GEMM under two labels
    task = kb.Task(kb.schema_text(CONTROL, workloads=[{"m": 64}]))
    kernel = kb.load_impl(CONTROL)
    case = task.cases[0]
    acc = kb.accuracy(task, kernel.run, case)
    times = kb.time_kernels(task, case, {"flydsl gemm A": kernel.run, "flydsl gemm B": kernel.run})
    points.append(kb.point({"op": "gemm", "n": 1024, "k": 4096, "m": 64}, times["flydsl gemm A"],
                           times["flydsl gemm B"], labels=("delivered flydsl gemm", "same kernel, second label"),
                           control=True, line=32, accuracy=str(acc)))
    g942, g950 = limits["gfx942"][0], limits["gfx950"][0]
    return {"points": points, "finding": f"hipcc rejects static LDS above {g942} B for gfx942 and above {g950} B for "
            f"gfx950; FlyDSL's table says {SMEM_CAPACITY_MAP['gfx942']} / {SMEM_CAPACITY_MAP['gfx950']} B; this "
            f"GPU reports {props.shared_memory_per_block} B per block, {props.shared_memory_per_multiprocessor} B "
            "per CU"}
