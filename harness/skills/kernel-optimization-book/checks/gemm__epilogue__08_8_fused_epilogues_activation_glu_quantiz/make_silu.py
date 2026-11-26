"""Writes silu/kernel.py: p3A (/shared/ab_kernels/p3A, bf16 GEMM N 3072 K 1024) with SiLU, x / (1 + exp(-x)), applied
to the fp32 accumulators in the epilogue before the round to bf16 (both store paths: staged passes and RDC)."""
from pathlib import Path

SRC = Path("/shared/ab_kernels/p3A/kernel.py").read_text()
HELPER = '''

def _act(v):
    """SiLU on a vector of fp32 accumulators (check variant: a fused activation epilogue)."""
    from flydsl._mlir.dialects import math as _math

    x = fx.arith.unwrap(v)
    one = arith.constant_vector(1.0, T.vec(4, T.f32))
    e = _math.ExpOp(std_arith.NegFOp(x).result).result
    return Vector(std_arith.DivFOp(x, std_arith.AddFOp(fx.arith.unwrap(one), e).result).result)
'''
ANCHOR = "_NR_OFF = 8192  # byte offset in A stage 1 of the next-round probes' landing slots\n"
sites = ["cast = Vector(frag(i * NS + j)).to(fx.BFloat16)", "c0 = Vector(frag(i * NS + 2 * p)).to(fx.BFloat16)",
         "c1 = Vector(frag(i * NS + 2 * p + 1)).to(fx.BFloat16)"]
text = SRC.replace(ANCHOR, ANCHOR + HELPER, 1)
for s in sites:
    assert text.count(s) == 1, s
    text = text.replace(s, s.replace("Vector(frag(", "_act(Vector(frag(").replace(")).to(", "))).to("))
out = Path(__file__).parent / "silu"
out.mkdir(exist_ok=True)
(out / "kernel.py").write_text(text)
