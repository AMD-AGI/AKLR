"""Helpers of this order's checks: build the microbenchmarks with hipcc, run them under rocprofv3 with the card held
(kb.take_gpu, one kb.quiet block per profiled command), read rocprofv3's CSVs. Nothing here times anything."""
import csv
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

HERE = Path(__file__).resolve().parent
WORK = Path(tempfile.mkdtemp(prefix="kbprof_"))

# kernels whose register use is set by an inline-asm clobber of the highest register: (arch VGPRs, AGPRs)
VGPR_KERNELS = [(24, 0), (32, 0), (64, 0), (100, 0), (128, 0), (129, 0), (160, 0), (200, 0), (256, 0),
                (64, 64), (128, 128), (256, 256)]


def _env() -> dict:
    env = dict(os.environ)
    for key in list(env):  # the check process's own tracer must not be inherited by the profiled program
        if key.startswith(("ROCP_", "ROCPROFILER_")) or key in ("HSA_TOOLS_LIB", "LD_PRELOAD"):
            env.pop(key)
    return env


def build_micro() -> Path:
    exe = WORK / "mfma"
    if not exe.exists():
        subprocess.run(["hipcc", "--offload-arch=gfx950", "-O3", "-w", str(HERE / "mb" / "mfma.hip"), "-o", str(exe)],
                       check=True, cwd=WORK, capture_output=True)
    return exe


def vgpr_source() -> str:
    lines = ["#include <hip/hip_runtime.h>", "#include <cstdio>", "#include <cstring>"]
    for v, a in VGPR_KERNELS:
        clob = [f'"v{v - 1}"'] + ([f'"a{a - 1}"'] if a else [])
        body = f'  asm volatile("v_mov_b32 v{v - 1}, 0" ::: {", ".join(clob)});\n'
        if a:
            body += f'  asm volatile("v_accvgpr_write_b32 a{a - 1}, 0" ::: "a{a - 1}");\n'
        lines.append(f"__global__ void __launch_bounds__(256) vg{v}_ag{a}(float* o) {{\n{body}"
                     f"  o[blockIdx.x * blockDim.x + threadIdx.x] = (float)threadIdx.x;\n}}")
    lines.append("int main() {\n  float* o; hipMalloc(&o, 1 << 20);")
    for v, a in VGPR_KERNELS:
        lines.append(f"  vg{v}_ag{a}<<<64, 256>>>(o);")
    lines.append('  hipDeviceSynchronize(); printf("OK %s\\n", hipGetErrorString(hipGetLastError())); return 0;\n}')
    return "\n".join(lines) + "\n"


def build_vgpr() -> tuple[Path, dict]:
    """The program and, per kernel, the register counts the assembler gives (.vgpr_count, .agpr_count)."""
    src = WORK / "vgpr.hip"
    src.write_text(vgpr_source())
    exe = WORK / "vgpr"
    subprocess.run(["hipcc", "--offload-arch=gfx950", "-O3", "-w", "-save-temps", str(src), "-o", str(exe)],
                   check=True, cwd=WORK, capture_output=True)
    asm = next(WORK.glob("vgpr-hip-amdgcn-amd-amdhsa-gfx950.s")).read_text()
    return exe, isa_counts(asm)


def isa_counts(asm: str) -> dict:
    counts = {}
    for block in asm.split("  - .agpr_count:")[1:]:
        name = re.search(r"\.name:\s+(\S+)", block).group(1)
        agpr = int(block.split("\n", 1)[0].strip())
        vgpr = int(re.search(r"\.vgpr_count:\s+(\d+)", block).group(1))
        counts[name] = {"agpr": agpr, "vgpr_count": vgpr}
    # the kernel descriptor: what the hardware allocates (.amdhsa_next_free_vgpr) and where AGPRs start
    for name, free, offset in re.findall(r"\.amdhsa_kernel (\S+)[\s\S]*?\.amdhsa_next_free_vgpr (\d+)"
                                         r"[\s\S]*?\.amdhsa_accum_offset (\d+)", asm):
        if name in counts:
            counts[name].update(next_free_vgpr=int(free), accum_offset=int(offset))
    for name, num_v, num_a in re.findall(r"^(\S+):\s*$[\s\S]*?; NumVgprs: (\d+)[\s\S]*?; NumAgprs: (\d+)", asm,
                                         re.M):
        if name in counts:
            counts[name].update(arch=int(num_v), agpr_asm=int(num_a))
    return counts


def profile(argv: list, *, pmc: list | None = None, att: bool = False, tag: str = "p", kernel: str | None = None,
            env: dict | None = None) -> Path:
    """Run ``argv`` under rocprofv3 (kernel trace, counters or ATT) with the card held; returns the output folder."""
    out = WORK / f"{tag}_{len(list(WORK.iterdir()))}"
    cmd = ["rocprofv3", "--kernel-trace", "--output-format", "csv", "-d", str(out), "-o", "run"]
    if pmc:
        cmd += ["--pmc", *pmc]
    if att:
        cmd += ["--att", "--att-target-cu", "1", "--att-simd-select", "0xF"]
    if kernel:
        cmd += ["--kernel-include-regex", kernel]
    kb.take_gpu()
    with kb.quiet():
        done = subprocess.run(cmd + ["--", *map(str, argv)], cwd=WORK, env={**_env(), **(env or {})}, capture_output=True, text=True,
                              timeout=600)
    if done.returncode != 0:
        raise RuntimeError(f"rocprofv3 failed: {done.stderr[-2000:]}")
    (out / "stdout.txt").write_text(done.stdout)
    return out


def rows(out: Path, kind: str) -> list[dict]:
    path = next(out.rglob(f"*{kind}.csv"))
    return list(csv.DictReader(path.open()))


def counters(out: Path, kernel: str | None = None) -> dict:
    """{dispatch id: {"kernel": name, counter: value}}, of the dispatches of ``kernel`` only when given (the
    runtime's own fill and copy kernels are dispatches too)"""
    found = {}
    for r in rows(out, "counter_collection"):
        if kernel and not r["Kernel_Name"].startswith(kernel + "("):
            continue
        d = found.setdefault(int(r["Dispatch_Id"]), {"kernel": r["Kernel_Name"]})
        d[r["Counter_Name"]] = d.get(r["Counter_Name"], 0.0) + float(r["Counter_Value"])
    return found


def att_stalls(out: Path) -> list[dict]:
    """ATT's per-instruction table (stats_ui_output_*.csv): instruction, hit count, stall cycles summed over the
    traced waves"""
    found = []
    for path in sorted(out.glob("stats_ui_output_*.csv")):
        for r in csv.DictReader(path.open()):
            found.append({"inst": r["Instruction"], "hits": int(r["Hitcount"]), "stall": float(r["Stall"]),
                          "latency": float(r["Latency"])})
    return found
