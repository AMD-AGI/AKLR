"""Device sources for the zero-accumulator test (rule 1): each K step computes t = A_k B_k from a zero accumulator in
one inline-asm v_mfma_f32_16x16x32_bf16, then c += t. Arms differ in how the zero reaches src2."""
from rule2_src import HEAD, execute, kernel_name, edit  # noqa: F401  (same layout, inputs and reference)

BODY = r'''
extern "C" __global__ void __launch_bounds__(64) k_NAME(const i4* __restrict__ A, const i4* __restrict__ B,
                                                         float* __restrict__ C, int K) {
  int l = threadIdx.x, row = l % 16, kg = l / 16;
  f4 c = {0.f, 0.f, 0.f, 0.f}, t;
  const i4* pa = A + (row * K + kg * 8) / 8;
  const i4* pb = B + (row * K + kg * 8) / 8;
  i4 an = pa[0], bn = pb[0];
  for (int k = 0; k < K; k += 32) {
    i4 a0 = an, b0 = bn;
    PREFETCH
    ZERO
    asm(ASM : OUT(t) : "v"(a0), "v"(b0) TIE);
    c += t;
  }
  for (int j = 0; j < 4; ++j) C[(kg * 4 + j) * 16 + row] = c[j];
}
'''
PAD = r"\n s_nop 7\n s_nop 7\n s_nop 7"
M = "v_mfma_f32_16x16x32_bf16"
# a zero the compiler cannot hoist out of the loop: a VALU op on this step's loaded data (x * 0.0f is not folded
# without fast-math), written right before the asm
VALU_ZERO = "float zz = __builtin_bit_cast(float, b0.y) * 0.0f; f4 z = {zz, zz, zz, zz};"

VARIANTS = {
    "literal0": ("", f'"{M} %0, %1, %2, 0{PAD}"', ""),
    "const_zero_tied": ("f4 z = {0.f, 0.f, 0.f, 0.f};", f'"{M} %0, %1, %2, %0{PAD}"', ', "0"(z)'),
    "valu_zero_tied": (VALU_ZERO, f'"{M} %0, %1, %2, %0{PAD}"', ', "0"(z)'),
    "valu_zero_tied_nop1": (VALU_ZERO, f'"s_nop 1\\n {M} %0, %1, %2, %0{PAD}"', ', "0"(z)'),
}


# the next step's operands are loaded one step ahead in the *_pf arms, so no s_waitcnt sits between the zeroing VALU
# op and the asm; without it the loads of this step are issued in the step itself
PREFETCH = "int kn = k + 32 < K ? k + 32 : k; an = pa[kn / 8]; bn = pb[kn / 8];"
VARIANTS["valu_zero_tied_pf"] = VARIANTS["valu_zero_tied"]
# the hardware side alone: the zeroing VALU writes are inside the asm, right before the MFMA, with 0, 1 or 2 wait
# states between the last of them and the MFMA (registers pinned so the asm can name them)
_ZERO_IN_ASM = "v_mov_b32 v40, 0\\n v_mov_b32 v41, 0\\n v_mov_b32 v42, 0\\n v_mov_b32 v43, 0\\n"
for _nops, _pad in ((0, ""), (1, "s_nop 0\\n "), (2, "s_nop 1\\n ")):
    VARIANTS[f"asm_valu_zero_{_nops}ws"] = ("", f'"{_ZERO_IN_ASM} {_pad}{M} v[40:43], %1, %2, v[40:43]{PAD}"', "")


def source(name):
    zero, asm, tie = VARIANTS[name]
    body = BODY.replace("PREFETCH", PREFETCH if name.endswith("_pf") else "a0 = pa[k / 8]; b0 = pb[k / 8];")
    out = '"={v[40:43]}"' if name.startswith("asm_valu") else '"=&v"'
    return HEAD + body.replace("OUT", out).replace("NAME", name).replace("ZERO", zero).replace("ASM", asm).replace("TIE", tie)


def facts(name, isa):
    """The instructions between the last VALU write before the asm MFMA and the MFMA (wait states the compiler gave)."""
    lines = [l.split(";")[0].strip() for l in isa.splitlines()]
    lines = [l for l in lines if l and not l.startswith(".")]
    i = next(i for i, l in enumerate(lines) if l.startswith("v_mfma"))
    if name.startswith("asm_valu"):
        i = next(j for j in range(i, len(lines)) if lines[j].startswith("v_mfma"))
    before = lines[max(0, i - 6):i + 1]
    return {"before_mfma": before, "isa": before}
