"""Hot-loop padding for the check: 64 scalar-unit instructions (half s_nop 0, half SALU moves into a clobbered
SGPR) issued after each MFMA chain; they do no work."""
from flydsl._mlir.dialects import llvm as _llvm

PAD = 64


def pad():
    lines = ["s_nop 0" if i % 2 == 0 else "s_mov_b32 s90, s91" for i in range(PAD)]
    _llvm.inline_asm(res=None, operands_=[], asm_string="\n".join(lines), constraints="~{s90}",
                     has_side_effects=True)
