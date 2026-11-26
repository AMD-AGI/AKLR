"""Writes fma<N>/kernel.py (and free<N>/kernel.py, the same FMAs as plain llvm.fma ops that LLVM places freely, only the seed and the sink inline asm): p3A (/shared/ab_kernels/p3A, bf16 GEMM N 3072 K 1024) with N dependent v_fma_f32 per K
step spread over the MFMA slots of the step's two halves (N/2 each), a chain seeded per half and sunk by a
side-effect inline asm so nothing is removed or hoisted. N = 0 is p3A unchanged."""
import sys
from pathlib import Path

SRC = Path("/shared/ab_kernels/p3A/kernel.py").read_text()
OLD_HEAD = "        def mfma_half(acc, frags, reads, dmas, post=None, keep_rd=False):\n"
OLD_LOOP = """            for t in range_constexpr(total):
                i = t // NS
                j = t % NS
                out[i * NS + j] = mma(out[i * NS + j], i * NS + j, b_fr[j], a_fr[i])
"""
NEW_LOOP = """            fma_at = _fma_slots(_FMA_N // 2, total)
            fx_ = _fma_seed(_FMA_N // 2)
            for t in range_constexpr(total):
                i = t // NS
                j = t % NS
                out[i * NS + j] = mma(out[i * NS + j], i * NS + j, b_fr[j], a_fr[i])
                fx_ = _fma_chain(fx_, fma_at[t])
"""
HELPERS = """

# the check's VALU load, outside the traced function so FlyDSL's AST rewriter leaves its Python loops alone
def _fma_slots(count, total):
    at = [0] * total
    for q in range(count):
        at[q * total // count] += 1
    return at


def _fma_seed(count):
    if not count:
        return None
    if _FMA_FREE:  # a seed of its own per half: identical pure chains would be merged
        return llvm.InlineAsmOp(T.f32, [], "v_mov_b32 $0, 1.0", "=v", has_side_effects=True).result
    return arith.constant(1.0, type=T.f32)


def _fma_chain(x, count):
    for _ in range(count):
        if _FMA_FREE:
            x = llvm.FMAOp(fx.arith.unwrap(x), fx.arith.unwrap(x), fx.arith.unwrap(x)).result
        else:
            x = llvm.InlineAsmOp(T.f32, [fx.arith.unwrap(x)], "v_fma_f32 $0, $1, $1, $1", "=v,v", has_side_effects=True).result
    return x


def _fma_sink(x):
    if x is not None:
        llvm.InlineAsmOp(None, [fx.arith.unwrap(x)], "; fma sink $0", "v", has_side_effects=True)
"""
assert SRC.count(OLD_LOOP) == 2  # mfma_half first, then jit_half (JIT_A, used by no m)
for arg in sys.argv[1:]:
    free = arg.startswith("free")
    n = int(arg.removeprefix("free"))
    d = Path(__file__).parent / f"{'free' if free else 'fma'}{n}"
    d.mkdir(exist_ok=True)
    text = SRC if n == 0 else SRC.replace(OLD_LOOP, NEW_LOOP, 1).replace("            return out, res\n", "            _fma_sink(fx_)\n            return out, res\n", 1)
    text = text.replace("_NR_OFF = 8192  # byte offset in A stage 1 of the next-round probes' landing slots\n", "_NR_OFF = 8192  # byte offset in A stage 1 of the next-round probes' landing slots\n" + f"_FMA_N = {n}  # dependent v_fma_f32 per K step (check variant)\n" + f"_FMA_FREE = {free}\n" + (HELPERS if n else ""), 1)
    (d / "kernel.py").write_text(text)
