"""MFMA probe kernels: a loop of 16 MFMAs per iteration written as one inline-asm block, so the compiler inserts no
wait inside it. Built with hipcc to a code object and launched through hipModuleLaunchKernel on torch's stream."""
import ctypes, os, subprocess, tempfile, hashlib
from pathlib import Path

# name: (instruction, acc VGPRs, A/B VGPRs, passes per the book)
ATOMS = {
    "4x4x4_f16":    ("v_mfma_f32_4x4x4_16b_f16", 4, 2, 2),
    "16x16x32_bf16": ("v_mfma_f32_16x16x32_bf16", 4, 4, 4),
    "32x32x16_bf16": ("v_mfma_f32_32x32x16_bf16", 16, 4, 8),
    "32x32x4_2b_f16": ("v_mfma_f32_32x32x4_2b_f16", 32, 2, 16),
}
PER_BLOCK = 16


def _waits(w):
    """`s_nop` lines for w waits, at most 16 each (s_nop n waits n+1)."""
    if isinstance(w, str):  # "one:N": a single s_nop N-1, whatever N is
        return [f"s_nop {int(w.split(':')[1]) - 1}"]
    out = []
    while w > 0:
        out.append(f"s_nop {min(w, 16) - 1}")
        w -= min(w, 16)
    return out


def variant_source(atom, n_acc, nop, tail=24):
    """n_acc accumulators used round robin; `nop` = n of an `s_nop n` after every MFMA (-1: none); `tail` waits
    between the last MFMA and the VALU that reads the accumulators."""
    ins, nc, nab, _ = ATOMS[atom]
    name = f"k_{atom}_acc{n_acc}_nop{nop + 1}_tail{str(tail).replace(':', '_')}"
    lines = []
    for j in range(PER_BLOCK):
        a = j % n_acc
        lines.append(f"{ins} %{a}, %{n_acc + 1}, %{n_acc + 2}, %{a}")
        lines += _waits(nop + 1)
    asm = "\\n\\t".join(lines)
    tail_asm = "".join("\\n\\t" + x for x in _waits(tail))
    outs = ", ".join(f'"+v"(c{a})' for a in range(n_acc))
    decl = "\n".join(f"  accT c{a} = {{}};" for a in range(n_acc))
    tot = " + ".join(f"c{a}[e]" for a in range(n_acc))
    return name, f"""
extern "C" __global__ void __launch_bounds__(256) {name}(float* out, int iters) {{
  typedef float accT __attribute__((ext_vector_type({nc})));
  typedef int abT __attribute__((ext_vector_type({nab})));
{decl}
  abT a, b;
  unsigned t = threadIdx.x;
  for (int e = 0; e < {nab}; e++) {{ a[e] = (int)(SEED_A); b[e] = (int)(SEED_B); }}
  int n = iters;
  asm volatile("s_nop 7\\n\\tL%=:\\n\\t{asm}\\n\\ts_sub_u32 %{n_acc}, %{n_acc}, 1\\n\\ts_cmp_lg_u32 %{n_acc}, 0\\n\\ts_cbranch_scc1 L%={tail_asm}"
               : {outs}, "+s"(n) : "v"(a), "v"(b) : "scc");
  float s = 0.f;
  for (int e = 0; e < {nc}; e++) s += ({tot}) * (float)(e + 1);
  out[(size_t)blockIdx.x * 256 + t] = s;
}}
"""


SEEDS = {  # small exact values: f16 pairs of 0/1/2, bf16 pairs of 0/1, fp8 e4m3 bytes of 0/1(0x38)/0.5(0x30)
    "4x4x4_f16":    ("((t + e) % 3 == 0 ? 0x3c003c00u : 0x40000000u)", "((t * 7 + e) % 2 ? 0x3c000000u : 0x00003c00u)"),
    "16x16x32_bf16": ("((t + e) % 3 == 0 ? 0x3f803f80u : 0x3f800000u)", "((t * 5 + e) % 2 ? 0x00003f80u : 0x3f803f80u)"),
    "32x32x16_bf16": ("((t + e) % 3 == 0 ? 0x3f803f80u : 0x3f800000u)", "((t * 5 + e) % 2 ? 0x00003f80u : 0x3f803f80u)"),
    "32x32x4_2b_f16": ("((t + e) % 3 == 0 ? 0x3c003c00u : 0x40000000u)", "((t * 7 + e) % 2 ? 0x3c000000u : 0x00003c00u)"),
}

_lib = None


def _hip():
    global _lib
    if _lib is None:
        import torch
        torch.zeros(1, device="cuda")
        # the HIP runtime torch itself loaded: another copy of libamdhip64 is another runtime, whose launches
        # neither torch's synchronize nor a graph capture on torch's stream would see
        paths = [line.split()[-1] for line in open("/proc/self/maps") if "libamdhip64" in line]
        assert paths, "torch loaded no libamdhip64"
        _lib = ctypes.CDLL(paths[0])
    return _lib


class Probe:
    def __init__(self, variants):
        """variants: list of (atom, n_acc, nop)."""
        src = ['#include <hip/hip_runtime.h>']
        self.names = {}
        for v in variants:
            atom = v[0]
            name, body = variant_source(*v)
            sa, sb = SEEDS[atom]
            src.append(body.replace("SEED_A", sa).replace("SEED_B", sb))
            self.names[tuple(v)] = name
        text = "\n".join(src)
        key = hashlib.sha1(text.encode()).hexdigest()[:16]
        d = Path(tempfile.gettempdir()) / f"mfma_probe_{key}"
        d.mkdir(exist_ok=True)
        hsaco = d / "k.hsaco"
        if not hsaco.exists():
            (d / "k.hip").write_text(text)
            subprocess.run(["hipcc", "--genco", "--offload-arch=gfx950", "-O3", str(d / "k.hip"), "-o", str(hsaco)],
                           check=True)
        self.source = text
        self.hsaco = hsaco
        lib = _hip()
        self.module = ctypes.c_void_p()
        assert lib.hipModuleLoad(ctypes.byref(self.module), str(hsaco).encode()) == 0
        self.funcs = {}
        for k, name in self.names.items():
            f = ctypes.c_void_p()
            assert lib.hipModuleGetFunction(ctypes.byref(f), self.module, name.encode()) == 0, name
            self.funcs[k] = f

    def launcher(self, variant, out, blocks, iters):
        import torch
        lib = _hip()
        f = self.funcs[variant]
        p = ctypes.c_void_p(out.data_ptr())
        it = ctypes.c_int(iters)
        args = (ctypes.c_void_p * 2)(ctypes.cast(ctypes.byref(p), ctypes.c_void_p),
                                     ctypes.cast(ctypes.byref(it), ctypes.c_void_p))
        keep = (p, it, args)

        def go():
            _ = keep
            s = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
            r = lib.hipModuleLaunchKernel(f, blocks, 1, 1, 256, 1, 1, 0, s, args, None)
            assert r == 0, r
        return go
