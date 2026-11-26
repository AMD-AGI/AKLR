"""Device sources for the undeclared-AGPR test (line 262, E46): an accumulator lives in a[0:3] that the asm strings
name directly, next to a second accumulator the compiler allocates ("=a" tied). Arms: a[0:3] undeclared, or
declared as clobbers of every asm that names them; "amdgpu-agpr-alloc" inferred or set to "8" by an IR edit."""
import re

from rule2_src import HEAD

BODY = r'''
extern "C" __global__ void __launch_bounds__(64) k_named(const i4* __restrict__ A, const i4* __restrict__ B,
                                                          float* __restrict__ C, int K) {
  int l = threadIdx.x, row = l % 16, kg = l / 16;
  f4 c2 = {0.f, 0.f, 0.f, 0.f}, c1;
  const i4* pa = A + (row * K + kg * 8) / 8;
  const i4* pa2 = A + ((16 + row) * K + kg * 8) / 8;
  const i4* pb = B + (row * K + kg * 8) / 8;
  asm volatile("v_accvgpr_write_b32 a0, 0\n v_accvgpr_write_b32 a1, 0\n v_accvgpr_write_b32 a2, 0\n"
               " v_accvgpr_write_b32 a3, 0\n s_nop 1" ::: CLOBBER);
  for (int k = 0; k < K; k += 32) {
    i4 a0 = pa[k / 8], a2 = pa2[k / 8], b0 = pb[k / 8];
    asm volatile("v_mfma_f32_16x16x32_bf16 a[0:3], %0, %1, a[0:3]\n s_nop 7\n s_nop 7\n s_nop 7"
                 :: "v"(a0), "v"(b0) : CLOBBER);
    asm("v_mfma_f32_16x16x32_bf16 %0, %1, %2, %0\n s_nop 7\n s_nop 7\n s_nop 7" : "=a"(c2) : "v"(a2), "v"(b0), "0"(c2));
  }
  asm volatile("v_accvgpr_read_b32 %0, a0\n v_accvgpr_read_b32 %1, a1\n v_accvgpr_read_b32 %2, a2\n"
               " v_accvgpr_read_b32 %3, a3\n s_nop 1" : "=v"(c1[0]), "=v"(c1[1]), "=v"(c1[2]), "=v"(c1[3]) :: CLOBBER);
  for (int j = 0; j < 4; ++j) {
    C[(kg * 4 + j) * 16 + row] = c1[j];
    C[(16 + kg * 4 + j) * 16 + row] = c2[j];
  }
}
'''
DECLARED = '"a0", "a1", "a2", "a3"'
UNDECLARED = '"memory"'
VARIANTS = {"undeclared_inferred": (UNDECLARED, None), "undeclared_attr8": (UNDECLARED, "8"),
            "declared_inferred": (DECLARED, None), "declared_attr8": (DECLARED, "8")}


def source(name):
    return HEAD + BODY.replace("CLOBBER", VARIANTS[name][0])


def kernel_name(name):
    return "k_named"


def edit(name):
    value = VARIANTS[name][1]

    def apply(ir):
        if value is None:
            return ir
        groups = re.findall(r'^attributes #\d+ = \{[^\n]*"amdgpu-flat-work-group-size"[^\n]*\}$', ir, re.M)
        assert len(groups) == 1, groups
        new = re.sub(r'"amdgpu-agpr-alloc"="[^"]*"', "", groups[0]).replace("{", '{ "amdgpu-agpr-alloc"="' + value + '"', 1)
        return ir.replace(groups[0], new)
    return apply


def execute(kern, name, reps):
    import torch
    K = 1024
    g = torch.Generator().manual_seed(0)
    A = torch.randint(-3, 4, (32, K), generator=g).to(torch.bfloat16).cuda()
    B = torch.randint(-3, 4, (16, K), generator=g).to(torch.bfloat16).cuda()
    ref = A.float() @ B.float().T
    wrong = []
    for _ in range(reps):
        C = torch.full((32, 16), float("nan"), device="cuda")
        kern(1, 64, A, B, C, ("i", K))
        wrong.append(int((C != ref).sum()))
    return wrong, 512


def facts(name, isa):
    mf = [l.split(";")[0].strip() for l in isa.splitlines() if "v_mfma" in l]
    return {"agpr_count_isa": int(re.search(r"\.agpr_count:\s+(\d+)", isa).group(1)), "isa": mf}
