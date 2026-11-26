"""Device sources for the early-clobber test (rule 2): one wave runs a K loop of v_mfma_f32_16x16x32_bf16 in inline
asm with the accumulator in arch VGPRs, under several constraint strings."""

HEAD = r'''
#include <hip/hip_runtime.h>
typedef float f4 __attribute__((ext_vector_type(4)));
typedef int i4 __attribute__((ext_vector_type(4)));
'''

# A: [16][K] bf16 row-major, B: [16][K] bf16 (B^T, column n holds K values), C: [16][16] fp32, one wave
BODY = r'''
extern "C" __global__ void __launch_bounds__(64) k_NAME(const i4* __restrict__ A, const i4* __restrict__ B,
                                                         float* __restrict__ C, int K) {
  int l = threadIdx.x, row = l % 16, kg = l / 16;
  f4 c = {0.f, 0.f, 0.f, 0.f}, t;
  const i4* pa = A + (row * K + kg * 8) / 8;
  const i4* pb = B + (row * K + kg * 8) / 8;
  for (int k = 0; k < K; k += STEP) {
    i4 a0 = pa[k / 8], b0 = pb[k / 8];
    ASM
  }
  for (int j = 0; j < 4; ++j) C[(kg * 4 + j) * 16 + row] = c[j];
}
'''

ONE = 32
TWO = 64
SECOND = "i4 a1 = pa[k / 8 + 4], b1 = pb[k / 8 + 4];"

PAD = "\\n s_nop 7\\n s_nop 7\\n s_nop 7"   # the asm's own wait states before any VALU reads its output
M = "v_mfma_f32_16x16x32_bf16"


def _asm(text, out, ins, pad=True):
    return f'asm("{text}{PAD if pad else ""}" : "{out}"(OUT) : {ins});'


VARIANTS = {
    # two MFMAs in one asm, the first from a literal-zero accumulator, the result added to c by a VALU op:
    # every input dies at the asm, so the allocator is free to put the output on one of them
    "zero2_noamp": (TWO, SECOND + _asm(f"{M} %0, %1, %2, 0\\n {M} %0, %3, %4, %0", "=v", '"v"(a0), "v"(b0), "v"(a1), "v"(b1)').replace("OUT", "t") + " c += t;"),
    "zero2_amp": (TWO, SECOND + _asm(f"{M} %0, %1, %2, 0\\n {M} %0, %3, %4, %0", "=&v", '"v"(a0), "v"(b0), "v"(a1), "v"(b1)').replace("OUT", "t") + " c += t;"),
    # the same, the first MFMA reading the inputs listed last: an input under the output is then read after the write
    "zero2late_noamp": (TWO, SECOND + _asm(f"{M} %0, %3, %4, 0\\n s_nop 7\\n s_nop 7\\n s_nop 7\\n {M} %0, %1, %2, %0", "=v", '"v"(a0), "v"(b0), "v"(a1), "v"(b1)').replace("OUT", "t") + " c += t;"),
    "zero2late_amp": (TWO, SECOND + _asm(f"{M} %0, %3, %4, 0\\n s_nop 7\\n s_nop 7\\n s_nop 7\\n {M} %0, %1, %2, %0", "=&v", '"v"(a0), "v"(b0), "v"(a1), "v"(b1)').replace("OUT", "t") + " c += t;"),
    # one MFMA, accumulator on its own operand (untied)
    "one_untied_noamp": (ONE, _asm(f"{M} %0, %1, %2, %3", "=v", '"v"(a0), "v"(b0), "v"(c)').replace("OUT", "c")),
    "one_untied_amp": (ONE, _asm(f"{M} %0, %1, %2, %3", "=&v", '"v"(a0), "v"(b0), "v"(c)').replace("OUT", "c")),
    # one MFMA, accumulator tied ("0")
    "one_tied_noamp": (ONE, _asm(f"{M} %0, %1, %2, %0", "=v", '"v"(a0), "v"(b0), "0"(c)').replace("OUT", "c")),
    "one_tied_amp": (ONE, _asm(f"{M} %0, %1, %2, %0", "=&v", '"v"(a0), "v"(b0), "0"(c)').replace("OUT", "c")),
    # two MFMAs, the second reading inputs after the first wrote the output
    "two_untied_noamp": (TWO, SECOND + _asm(f"{M} %0, %1, %2, %5\\n {M} %0, %3, %4, %0", "=v", '"v"(a0), "v"(b0), "v"(a1), "v"(b1), "v"(c)').replace("OUT", "c")),
    "two_untied_amp": (TWO, SECOND + _asm(f"{M} %0, %1, %2, %5\\n {M} %0, %3, %4, %0", "=&v", '"v"(a0), "v"(b0), "v"(a1), "v"(b1), "v"(c)').replace("OUT", "c")),
    "two_tied_noamp": (TWO, SECOND + _asm(f"{M} %0, %1, %2, %0\\n {M} %0, %3, %4, %0", "=v", '"v"(a0), "v"(b0), "v"(a1), "v"(b1), "0"(c)').replace("OUT", "c")),
    "two_tied_amp": (TWO, SECOND + _asm(f"{M} %0, %1, %2, %0\\n {M} %0, %3, %4, %0", "=&v", '"v"(a0), "v"(b0), "v"(a1), "v"(b1), "0"(c)').replace("OUT", "c")),
    # the untied early-clobber arm without the asm's own wait states: the compiler cannot see the MFMA, so the copy
    # of the output back into c follows it with too few
    "one_untied_amp_nopad": (ONE, _asm(f"{M} %0, %1, %2, %3", "=&v", '"v"(a0), "v"(b0), "v"(c)', pad=False).replace("OUT", "c")),
}


def source(name):
    step, asm = VARIANTS[name]
    return HEAD + BODY.replace("NAME", name).replace("STEP", str(step)).replace("ASM", asm)


def edit(name):
    return None


def kernel_name(name):
    return "k_" + name


def execute(kern, name, reps):
    import torch
    K = 2048
    g = torch.Generator().manual_seed(0)
    A = torch.randint(-3, 4, (16, K), generator=g).to(torch.bfloat16).cuda()
    B = torch.randint(-3, 4, (16, K), generator=g).to(torch.bfloat16).cuda()
    ref = A.float() @ B.float().T   # small integers: exact in fp32 in any order
    wrong = []
    for _ in range(reps):
        C = torch.full((16, 16), float("nan"), device="cuda")
        kern(1, 64, A, B, C, ("i", K))
        wrong.append(int((C != ref).sum()))
    return wrong, 256


def facts(name, isa):
    """For every MFMA in the kernel: whether its dst overlaps srcA/srcB (illegal to rely on) or src2."""
    import re
    rng = lambda t: (lambda m: (int(m.group(1)), int(m.group(2))) if m else None)(re.match(r"v\[(\d+):(\d+)\]", t))
    over = lambda x, y: x and y and not (x[1] < y[0] or y[1] < x[0])
    lines = [l.split(";")[0].strip() for l in isa.splitlines() if "v_mfma" in l]
    on_ab = 0
    for line in lines:
        ops = [o.strip() for o in line.split(None, 1)[1].split(",")]
        d, a, b = rng(ops[0]), rng(ops[1]), rng(ops[2])
        on_ab += bool(over(d, a) or over(d, b))
    return {"mfmas": len(lines), "dst_on_srcAB": on_ab, "isa": lines}
