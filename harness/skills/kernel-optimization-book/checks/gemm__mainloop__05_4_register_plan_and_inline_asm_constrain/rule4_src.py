"""Device sources for the SCC clobber test (rule 4): a rolled K loop whose body is one inline asm that itself loops
(3 trips of v_mfma_f32_16x16x32_bf16 on the same operands, counted down in an SGPR with s_cmp/s_cbranch_scc1).
The exact result is 3 * A B^T. Arms differ only in whether the asm lists ~{scc} among its clobbers."""
import re

from rule2_src import HEAD, kernel_name, edit  # noqa: F401

BODY = r'''
extern "C" __global__ void __launch_bounds__(64) k_NAME(const i4* __restrict__ A, const i4* __restrict__ B,
                                                         float* __restrict__ C, int K) {
  int l = threadIdx.x, row = l % 16, kg = l / 16;
  f4 c = {0.f, 0.f, 0.f, 0.f};
  int n;
  const i4* pa = A + (row * K + kg * 8) / 8;
  const i4* pb = B + (row * K + kg * 8) / 8;
  LOOP {
    i4 a0 = pa[k / 8], b0 = pb[k / 8];
    asm("s_mov_b32 %1, 3\n"
        "1:\n"
        " v_mfma_f32_16x16x32_bf16 %0, %2, %3, %0\n"
        " s_sub_u32 %1, %1, 1\n"
        " s_cmp_lg_u32 %1, 0\n"
        " s_cbranch_scc1 1b\n"
        " s_nop 7\n s_nop 7\n s_nop 7"
        : "=&v"(c), "=&s"(n) : "v"(a0), "v"(b0), "0"(c) CLOBBER);
  }
  for (int j = 0; j < 4; ++j) C[(kg * 4 + j) * 16 + row] = c[j];
}
'''
ROLLED = "for (int k = 0; k < K; k += 32)"
UNROLLED = "_Pragma(\"unroll\") for (int k = 0; k < 256; k += 32)"   # 8 steps, fully unrolled: no back edge
VARIANTS = {"no_scc_clobber": ("", ROLLED), "scc_clobber": (': "scc"', ROLLED),
            "no_scc_clobber_unrolled": ("", UNROLLED), "scc_clobber_unrolled": (': "scc"', UNROLLED)}


def source(name):
    clobber, loop = VARIANTS[name]
    return HEAD + BODY.replace("NAME", name).replace("CLOBBER", clobber).replace("LOOP", loop)


def execute(kern, name, reps):
    import torch
    K = 2048
    g = torch.Generator().manual_seed(0)
    A = torch.randint(-3, 4, (16, K), generator=g).to(torch.bfloat16).cuda()
    B = torch.randint(-3, 4, (16, K), generator=g).to(torch.bfloat16).cuda()
    steps = 256 if name.endswith("unrolled") else K
    ref = 3 * (A.float()[:, :steps] @ B.float()[:, :steps].T)
    wrong = []
    for _ in range(reps):
        C = torch.full((16, 16), float("nan"), device="cuda")
        kern(1, 64, A, B, C, ("i", K))
        wrong.append(int((C != ref).sum()))
    return wrong, 256


def facts(name, isa):
    """The outer loop's back edge: the instructions from the asm's end to the branch, and whether an s_cmp sits
    between them (else the branch reads the SCC the asm's own loop left)."""
    body = isa[isa.index("k_" + name + ":"):]
    lines = [l.split(";")[0].strip() for l in body.splitlines()]
    lines = [l for l in lines if l and not l.startswith(".")]
    end = max(i for i, l in enumerate(lines) if l.startswith("s_nop 7"))
    branch = next((i for i in range(end, len(lines)) if re.match(r"s_cbranch_scc", lines[i])), None)
    if branch is None:  # no back edge after the last asm: the loop is unrolled
        return {"after_asm_to_branch": [], "s_cmp_after_asm": None, "back_edge": False,
                "isa": lines[end + 1:end + 8]}
    tail = lines[end + 1:branch + 1]
    head = lines[max(0, end - 12):end + 1]
    return {"back_edge": True, "after_asm_to_branch": tail, "s_cmp_after_asm": any(l.startswith("s_cmp") for l in tail),
            "isa": head + ["..."] + tail}
