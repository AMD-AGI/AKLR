"""Device sources for the amdgpu-agpr-alloc test (line 262, E43): one wave keeps NACC accumulators (vector<4xf32>
each) in AGPRs as inline-asm "=a" outputs tied in ("0"), one v_mfma_f32_16x16x32_bf16 per accumulator per K step,
rolled K loop of 1024. amdgpu_waves_per_eu and, by an IR edit, "amdgpu-agpr-alloc" vary."""
import re

from rule2_src import HEAD

BODY = r'''
extern "C" __global__ void __launch_bounds__(64) __attribute__((amdgpu_waves_per_eu(WPE, WPE)))
k_agpr(const i4* __restrict__ A, const i4* __restrict__ B, float* __restrict__ C, int K) {
  int l = threadIdx.x, row = l % 16, kg = l / 16;
  f4 acc[NACC];
#pragma unroll
  for (int i = 0; i < NACC; ++i) acc[i] = (f4){0.f, 0.f, 0.f, 0.f};
  const i4* pb = B + (row * K + kg * 8) / 8;
  for (int k = 0; k < K; k += 32) {
    i4 b0 = pb[k / 8];
#pragma unroll
    for (int i = 0; i < NACC; ++i) {
      i4 a0 = A[((i * 16 + row) * K + kg * 8 + k) / 8];
      asm("v_mfma_f32_16x16x32_bf16 %0, %1, %2, %0\n s_nop 7\n s_nop 7\n s_nop 7"
          : "=a"(acc[i]) : "v"(a0), "v"(b0), "0"(acc[i]));
    }
  }
#pragma unroll
  for (int i = 0; i < NACC; ++i)
    for (int j = 0; j < 4; ++j) C[(i * 16 + kg * 4 + j) * 16 + row] = acc[i][j];
}
'''
# variant: (waves_per_eu, accumulators, amdgpu-agpr-alloc set in the IR or None)
VARIANTS = {
    "wpe1_acc16_inferred": (1, 16, None),
    "wpe1_acc32_inferred": (1, 32, None),
    "wpe2_acc16_inferred": (2, 16, None),
    "wpe2_acc32_inferred": (2, 32, None),
    "wpe2_acc32_attr128": (2, 32, "128"),
    "wpe2_acc8_inferred": (2, 8, None),
}


def source(name):
    wpe, nacc, _ = VARIANTS[name]
    return HEAD + BODY.replace("WPE", str(wpe)).replace("NACC", str(nacc))


def kernel_name(name):
    return "k_agpr"


def edit(name):
    value = VARIANTS[name][2]

    def apply(ir):
        # the kernel's attribute group: the one carrying amdgpu-waves-per-eu
        groups = re.findall(r'^attributes #\d+ = \{[^\n]*"amdgpu-waves-per-eu"[^\n]*\}$', ir, re.M)
        assert len(groups) == 1, groups
        group = groups[0]
        new = re.sub(r'"amdgpu-agpr-alloc"="[^"]*"', "", group)
        if value is not None:
            new = new.replace("{", '{ "amdgpu-agpr-alloc"="' + value + '"', 1)
        return ir.replace(group, new)
    return apply


def execute(kern, name, reps):
    import torch
    nacc, K = VARIANTS[name][1], 1024
    g = torch.Generator().manual_seed(0)
    A = torch.randint(-3, 4, (nacc * 16, K), generator=g).to(torch.bfloat16).cuda()
    B = torch.randint(-3, 4, (16, K), generator=g).to(torch.bfloat16).cuda()
    ref = A.float() @ B.float().T
    wrong = []
    for _ in range(reps):
        C = torch.full((nacc * 16, 16), float("nan"), device="cuda")
        kern(1, 64, A, B, C, ("i", K))
        wrong.append(int((C != ref).sum()))
    return wrong, nacc * 256


def facts(name, isa):
    m = re.search(r"; AccumOffset: (\d+)", isa)
    return {"agprs_needed": 4 * VARIANTS[name][1], "attr": VARIANTS[name][2],
            "accvgpr_moves": len(re.findall(r"v_accvgpr_(read|write|mov)", isa)),
            "isa": [f"agpr_count {re.search(r'.agpr_count:\s+(\d+)', isa).group(1)}",
                    f"vgpr_count {re.search(r'.vgpr_count:\s+(\d+)', isa).group(1)}",
                    f"AccumOffset {m.group(1) if m else '?'}"]}
