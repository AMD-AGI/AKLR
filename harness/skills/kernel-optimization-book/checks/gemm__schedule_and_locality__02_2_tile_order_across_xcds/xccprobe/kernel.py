"""Each workgroup writes the XCC it runs on (HW_REG_XCC_ID, bits 3:0 of s_getreg) at its workgroup id."""
import torch
import triton
import triton.language as tl


@triton.jit
def _probe(Out):
    pid = tl.program_id(0)
    xcc = tl.inline_asm_elementwise("s_getreg_b32 $0, hwreg(HW_REG_XCC_ID)", "=s,s", [pid], dtype=tl.int32,
                                    is_pure=False, pack=1)
    tl.store(Out + pid, xcc & 15)


def run(out):
    _probe[(out.numel(),)](out, num_warps=1)
    return out
