"""MFMA / VALU-shadow microbenchmarks for gfx950, generated as HIP inline asm, compiled with hipcc at check time
and launched with hipModuleLaunchKernel on torch's current stream (so kbcheck's graph ruler can time them).

A variant is one kernel. The main waves of the workgroup (default: the first main_waves) run the main stream: per unit one MFMA of `atom`
(on accumulator chain u % chains, srcC = vdst) followed by k_exp `v_exp_f32` and k_mul `v_mul_f32` into distinct
temporaries (no VALU reads an MFMA result, so there is no data hazard; dep=1 chains the exps instead). Partner waves run the
stream ('idle', 'exp', 'mul' or 'mfma'). Every wave reads s_memtime before a phase of n iterations, between it and
a phase of 2n iterations, and after: (t2 - t1) - (t1 - t0) over n*unroll units is the slope in cycles per unit,
free of launch and drain. It also records HW_REG_HW_ID (SIMD id in bits 5:4, CU id in bits 11:8).
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import statistics
import subprocess
import tempfile
from pathlib import Path

UNROLL = 64
ATOMS = {
    # name: (mnemonic, acc floats, operand ints)
    "16x16x32": ("v_mfma_f32_16x16x32_bf16", 4, 4),
    "32x32x16": ("v_mfma_f32_32x32x16_bf16", 16, 4),
    "16x16x16": ("v_mfma_f32_16x16x16_bf16", 4, 2),
}


def name_of(v: dict) -> str:
    return ("k_{atom}_e{k_exp}_m{k_mul}_c{chains}_w{waves}_mm{main_mask}_pm{partner_mask}_p{partner}_b{builtin}_u{unroll}_d{dep}"
            .format(**v).replace("x", "X"))


def variant(atom="16x16x32", k_exp=0, k_mul=0, chains=1, waves=1, main_waves=1, partner="idle", builtin=0,
            unroll=64, main=None, partners=None, dep=0):
    """``main``/``partners``: the wave indices of each role (default: the first ``main_waves`` waves are main,
    the rest partners). Waves w and w + 4 of a workgroup share a SIMD (HW_ID shows it)."""
    main = list(range(main_waves)) if main is None else list(main)
    partners = [w for w in range(waves) if w not in main] if partners is None else list(partners)
    return dict(atom=atom, k_exp=k_exp, k_mul=k_mul, chains=chains, waves=waves, main_waves=len(main),
                main_mask=sum(1 << w for w in main), partner_mask=sum(1 << w for w in partners),
                partner=partner, builtin=builtin, unroll=unroll, dep=dep)


def _loop_asm(v: dict, count: str, k_exp=None, k_mul=None, partner=None) -> str:
    """A whole loop of ``count`` iterations of UNROLL units as ONE asm statement: the loop head aligned to 64 bytes
    (the padding runs once), the counter and branch after the units. Nothing of the compiler's sits inside it
    (between separate asm statements it inserts a conservative s_nop 0, and it does not align a loop whose body
    is asm)."""
    mnem, _, _ = ATOMS[v["atom"]]
    k_exp = v["k_exp"] if k_exp is None else k_exp
    k_mul = v["k_mul"] if k_mul is None else k_mul
    chains = v["chains"]
    lines = []
    if partner in ("exp", "mul"):
        temps, ops = 1, []
        op = {"exp": "v_exp_f32 %2, %3", "mul": "v_mul_f32 %2, %3, %3"}[partner]
        lines = [op] * v["unroll"]
        outs = [f'"+s"({count})', '"=&v"(t0)']
        ins = ['"v"(s)']
        # %1 is unused padding so that %2/%3 stay put: an extra copy of the counter
        outs.insert(1, f'"+s"(dummy)')
    else:
        temps = k_exp + k_mul
        base = 1
        ia, ib, is_ = base + chains + temps, base + chains + temps + 1, base + chains + temps + 2
        for u in range(v["unroll"]):
            c = base + u % chains
            lines.append(f"{mnem} %{c}, %{ia}, %{ib}, %{c}")
            for i in range(k_exp):
                if v.get("dep"):  # one chain: every exp reads the previous one's result (the hardware interlocks
                    # trans -> trans; the compiler puts no s_nop there either)
                    lines.append(f"v_exp_f32 %{base + chains}, %{base + chains}")
                else:
                    lines.append(f"v_exp_f32 %{base + chains + i}, %{is_}")
            for i in range(k_mul):
                lines.append(f"v_mul_f32 %{base + chains + k_exp + i}, %{is_}, %{is_}")
        outs = [f'"+s"({count})'] + [f'"+v"(acc{c})' for c in range(chains)] + [
            f'"+v"(t{i})' if v.get("dep") else f'"=&v"(t{i})' for i in range(temps)]
        ins = ['"v"(a)', '"v"(b)', '"v"(s)']
    text = [".p2align 6", "1:"] + lines + ["s_sub_u32 %0, %0, 1", "s_cmp_lg_u32 %0, 0", "s_cbranch_scc1 1b"]
    body = "\\n".join(text)
    return f'if ({count} > 0) asm volatile("{body}" : {", ".join(outs)} : {", ".join(ins)} : "scc");'


def _unit_builtin(v: dict, chain: int) -> str:
    """One MFMA with the compiler's code (the builtin): what l.53's 'the compiler inserts no s_nop' is about."""
    assert not (v["k_exp"] or v["k_mul"]), "builtin variants carry no VALU ops"
    fn = {"16x16x32": "__builtin_amdgcn_mfma_f32_16x16x32_bf16",
          "32x32x16": "__builtin_amdgcn_mfma_f32_32x32x16_bf16",
          "16x16x16": "__builtin_amdgcn_mfma_f32_16x16x16bf16_1k"}[v["atom"]]
    return f"acc{chain} = {fn}(ab, bb, acc{chain}, 0, 0, 0);"


def _kernel(v: dict) -> str:
    mnem, accn, opn = ATOMS[v["atom"]]
    temps = max(1, v["k_exp"] + v["k_mul"])
    decl_t = " ".join(f"float t{i} = 0.001f * {i};" for i in range(temps))
    decl_acc = " ".join(f"f{accn} acc{c} = {{}};" for c in range(v["chains"]))
    if v["builtin"]:
        units = "\n        ".join(_unit_builtin(v, u % v["chains"]) for u in range(v["unroll"]))
        main_loop = lambda cnt: f"#pragma unroll 1\n      for (int i = 0; i < {cnt}; ++i) {{\n        {units}\n      }}"
    else:
        main_loop = lambda cnt: _loop_asm(v, cnt)
    if v["partner"] in ("exp", "mul"):
        partner_loop = lambda cnt: _loop_asm(v, cnt, partner=v["partner"])
    elif v["partner"] == "mfma":
        partner_loop = lambda cnt: _loop_asm(v, cnt, 0, 0)
    else:
        partner_loop = lambda cnt: ""
    sink = " + ".join(f"acc{c}[0]" for c in range(v["chains"]))
    return f"""
extern "C" __global__ void __launch_bounds__(512) {name_of(v)}(unsigned long long* out, float* sink, int n, int np) {{
  int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
  int lane = threadIdx.x % 64;
  i{opn} a; i{opn} b;
  for (int j = 0; j < {opn}; ++j) {{ a[j] = 0x3f803f80 + lane + j; b[j] = 0x3f003f00 + lane * 3 + j; }}
  bf{opn * 2} ab = __builtin_bit_cast(bf{opn * 2}, a); bf{opn * 2} bb = __builtin_bit_cast(bf{opn * 2}, b);
  float s = 0.001f * lane;

  {decl_t}
  {decl_acc}
  unsigned long long T0, T1, T2;
  unsigned hwid;
  asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID)" : "=s"(hwid));
  bool main_role = ({v["main_mask"]}u >> wave) & 1u;
  bool partner_role = ({v["partner_mask"]}u >> wave) & 1u;
  int iters = main_role ? n : np;
  if (!main_role && (!partner_role || {1 if v["partner"] == "idle" else 0})) iters = 0;
  asm volatile("s_memtime %0\\n s_waitcnt lgkmcnt(0)" : "=s"(T0));
  {{ int c1 = iters; int dummy = 0;
    if (main_role) {{\n{main_loop("c1")}\n }} else {{ {partner_loop("c1")} }} }}
  asm volatile("s_memtime %0\\n s_waitcnt lgkmcnt(0)" : "=s"(T1));
  {{ int c2 = 2 * iters; int dummy = 0;
    if (main_role) {{\n{main_loop("c2")}\n }} else {{ {partner_loop("c2")} }} }}
  asm volatile("s_memtime %0\\n s_waitcnt lgkmcnt(0)" : "=s"(T2));
  asm volatile("s_nop 7\\n s_nop 7\\n s_nop 7\\n s_nop 7" ::: "memory");
  if (lane == 0) {{
    out[wave * 4 + 0] = T0; out[wave * 4 + 1] = T1; out[wave * 4 + 2] = T2; out[wave * 4 + 3] = hwid;
  }}
  float acc_sum = {sink};
  if (acc_sum == 12345.678f) sink[threadIdx.x] = acc_sum + t0;
}}
"""


HEADER = """#include <hip/hip_runtime.h>
typedef float f4 __attribute__((ext_vector_type(4)));
typedef float f16 __attribute__((ext_vector_type(16)));
typedef int i4 __attribute__((ext_vector_type(4)));
typedef int i2 __attribute__((ext_vector_type(2)));
typedef __bf16 bf8 __attribute__((ext_vector_type(8)));
typedef short bf4s __attribute__((ext_vector_type(4)));
typedef bf4s bf4;
"""


def source(variants: list[dict]) -> str:
    return HEADER + "".join(_kernel(v) for v in variants)


def build(variants: list[dict]) -> Path:
    """hipcc --genco for gfx950; the code object is cached in the temp dir by the source's hash."""
    text = source(variants)
    digest = hashlib.sha1(text.encode()).hexdigest()[:16]
    folder = Path(tempfile.gettempdir()) / f"mfma_bench_{digest}"
    hsaco = folder / "k.hsaco"
    if not hsaco.exists():
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "k.hip").write_text(text)
        hipcc = "/opt/rocm/bin/hipcc" if Path("/opt/rocm/bin/hipcc").exists() else "hipcc"
        subprocess.run([hipcc, "--genco", "--offload-arch=gfx950", "-O3", "-o", str(hsaco) + ".tmp",
                        str(folder / "k.hip")], check=True, capture_output=True, text=True)
        os.replace(str(hsaco) + ".tmp", hsaco)
    return hsaco


def assembly(variants: list[dict], kernel: str) -> str:
    """The compiler's gfx950 assembly of one kernel of the source (hipcc -S --offload-device-only)."""
    hsaco = build(variants)
    asm = hsaco.parent / "k.s"
    if not asm.exists():
        hipcc = "/opt/rocm/bin/hipcc" if Path("/opt/rocm/bin/hipcc").exists() else "hipcc"
        subprocess.run([hipcc, "-S", "--offload-device-only", "--offload-arch=gfx950", "-O3", "-o", str(asm) + ".tmp",
                        str(hsaco.parent / "k.hip")], check=True, capture_output=True, text=True)
        os.replace(str(asm) + ".tmp", asm)
    out = asm.read_text()
    start = out.find(f"\n{kernel}:")
    end = out.find(".Lfunc_end", start)
    return out[start:end]


def _hip():
    import torch  # noqa: F401  - the runtime torch uses, so the module lives in torch's context
    for line in open("/proc/self/maps"):
        if "libamdhip64.so" in line:
            return ctypes.CDLL(line.split()[-1])
    return ctypes.CDLL("libamdhip64.so")


class Bench:
    def __init__(self, variants: list[dict]):
        import torch

        self.torch = torch
        self.hsaco = build(variants)
        self.lib = _hip()
        self.module = ctypes.c_void_p()
        torch.cuda.init()
        torch.zeros(1, device="cuda")
        err = self.lib.hipModuleLoad(ctypes.byref(self.module), str(self.hsaco).encode())
        assert err == 0, f"hipModuleLoad {err}"
        self.funcs = {}
        for v in variants:
            f = ctypes.c_void_p()
            err = self.lib.hipModuleGetFunction(ctypes.byref(f), self.module, name_of(v).encode())
            assert err == 0, f"hipModuleGetFunction {name_of(v)} {err}"
            self.funcs[name_of(v)] = f
        self.out = torch.zeros(8 * 4, dtype=torch.int64, device="cuda")
        self.sink = torch.zeros(512, dtype=torch.float32, device="cuda")

    def launcher(self, v: dict, n: int, np_: int = 0):
        """A function of no arguments launching the variant once on torch's current stream."""
        f = self.funcs[name_of(v)]
        threads = 64 * v["waves"]
        out_p = ctypes.c_void_p(self.out.data_ptr())
        sink_p = ctypes.c_void_p(self.sink.data_ptr())
        n_c, np_c = ctypes.c_int(n), ctypes.c_int(np_)
        params = (ctypes.c_void_p * 4)(ctypes.addressof(out_p), ctypes.addressof(sink_p),
                                       ctypes.addressof(n_c), ctypes.addressof(np_c))
        keep = (out_p, sink_p, n_c, np_c, params)
        lib, torch = self.lib, self.torch

        def call():
            stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
            err = lib.hipModuleLaunchKernel(f, 1, 1, 1, threads, 1, 1, 0, stream, params, None)
            assert err == 0, f"hipModuleLaunchKernel {err}"
            return keep

        return call

    def cycles(self, v: dict, n: int, np_: int = 0, launches: int = 7) -> dict:
        """In-kernel s_memtime slopes, cycles per unit per wave: the median over ``launches`` launches. Call it
        inside kbcheck's card() and quiet()."""
        call = self.launcher(v, n, np_)
        per_wave = {w: [] for w in range(v["waves"])}
        totals = {w: [] for w in range(v["waves"])}
        windows = []
        hw = {}
        for _ in range(launches):
            call()
            self.torch.cuda.synchronize()
            rec = self.out.view(8, 4).cpu().tolist()
            for w in range(v["waves"]):
                t0, t1, t2, hwid = rec[w]
                is_main = (v["main_mask"] >> w) & 1
                is_partner = (v["partner_mask"] >> w) & 1 and v["partner"] != "idle"
                iters = n if is_main else np_ if is_partner else 0
                if iters:
                    totals[w].append((t2 - t0) / (3 * iters * v["unroll"]))
                    per_wave[w].append(((t2 - t1) - (t1 - t0)) / (iters * v["unroll"]))
                hw[w] = {"simd": (hwid >> 4) & 3, "cu": (hwid >> 8) & 15}
            # the main waves' window: first T0 to last T2, over the 3n units each main wave issued
            mains = [rec[w] for w in range(v["waves"]) if (v["main_mask"] >> w) & 1]
            if n:
                windows.append((max(r[2] for r in mains) - min(r[0] for r in mains)) / (3 * n * v["unroll"]))
        return {"per_wave": {w: statistics.median(x) for w, x in per_wave.items() if x},
                "readings": per_wave, "hw": hw,
                "total": {w: statistics.median(x) for w, x in totals.items() if x},
                "window": statistics.median(windows) if windows else None, "windows": windows}
