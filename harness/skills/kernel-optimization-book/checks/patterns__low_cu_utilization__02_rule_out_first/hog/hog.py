"""A load for the CUs a split would borrow: `programs` workgroups that each spin for `ticks` of the 100 MHz
s_memrealtime counter (1 tick = 10 ns), issuing no memory traffic. Launched on a side stream beside the GEMM, it
holds about `programs` CUs busy (one 1024-thread workgroup per CU, as the dispatcher spreads them) for a fixed
wall time, so its own trace duration does not depend on what runs beside it."""
import torch
import triton
import triton.language as tl


@triton.jit
def _spin(out_ptr, ticks):
    start = tl.inline_asm_elementwise("s_memrealtime $0\ns_waitcnt lgkmcnt(0)", "=s", [], dtype=tl.int64,
                                      is_pure=False, pack=1)
    now = start
    while now - start < ticks:
        now = tl.inline_asm_elementwise("s_memrealtime $0\ns_waitcnt lgkmcnt(0)", "=s", [], dtype=tl.int64,
                                        is_pure=False, pack=1)
    pid = tl.program_id(0)
    tl.store(out_ptr + pid, (now - start).to(tl.int32))


_SINK = {}


def launch(programs, ticks, stream=None):
    sink = _SINK.get(programs)
    if sink is None:
        sink = _SINK[programs] = torch.empty(programs, dtype=torch.int32, device="cuda")
    with torch.cuda.stream(stream or torch.cuda.current_stream()):
        _spin[(programs,)](sink, ticks, num_warps=16)
    return sink
