"""Probe for attention/schedule_sync.md line 231 ("buffer_load ... lds hits the vL1D like a load to VGPRs: workgroups
of one CU re-reading a 4 or 16 KiB footprint sent the TCP_TCC_READ_REQ of only the first reader, on both paths").

2048 workgroups of one wave (8 per CU on 256 CUs, all resident at once), each reading F bytes once, 16 bytes a lane
per instruction, either by buffer_load_dwordx4 ... lds (into its own LDS) or by buffer_load_dwordx4 into VGPRs.
"shared": every workgroup reads the same F bytes; "own": each reads its own F bytes. Workgroup b first sleeps
(b // 256) x ~20 us (s_sleep), so the workgroups of a CU arrive one after another and a later reader finds the
lines the first one brought in (the dispatcher hands out the first 256 workgroups one per CU). Run as a script
under rocprofv3 --pmc TCP_TCC_READ_REQ_sum: python3 kernel.py <lds|vgpr> <shared|own> <F bytes>."""
import functools
import sys

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Int32, T
from flydsl.expr.typing import Vector as Vec

GRID = 2048
SLEEPS_PER_ROUND = 6  # s_sleep 127 is 127 x 64 clocks, about 3.4 us at 2.4 GHz: about 20 us a round


@functools.cache
def build(lds_path, shared, fbytes):
    nins = fbytes // 1024  # one instruction reads 64 lanes x 16 B

    @fx.struct
    class Shared:
        buf: fx.Array[Int32, 16384 // 4, 128]

    @flyc.kernel(known_block_size=[64, 1, 1])
    def vl1d_probe(x_t, out_t, nbytes: fx.Int32):
        lane = fx.thread_idx.x
        bid = fx.Int32(fx.block_idx.x)
        for _ in range(fx.Int32(0), (bid // 256) * SLEEPS_PER_ROUND, fx.Int32(1)):
            rocdl.s_sleep(127)
        rsrc = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(fx.get_iter(x_t), num_records_bytes=nbytes))
        base = fx.Int32(0) if shared else bid * fbytes
        sh = fx.SharedAllocator().allocate(Shared).peek()
        acc = fx.Int32(0)
        if const_expr(lds_path):
            lptr = fx.to_llvm_ptr(sh.buf.ptr)
            for i in range_constexpr(nins):
                from flydsl._mlir.dialects import llvm
                dst = llvm.GEPOp(lptr.type, lptr, [], [1024 * i], T.i8, None).result
                rocdl.raw_ptr_buffer_load_lds(rsrc, dst, fx.Int32(16), base + lane * 16 + 1024 * i, fx.Int32(0),
                                              fx.Int32(0), aux=0)
            rocdl.s_waitcnt(vmcnt=0)
            acc = fx.Int32(fx.ptr_load(fx.add_offset(sh.buf.ptr, lane * 4)))
        else:
            for i in range_constexpr(nins):
                v = Vec(rocdl.raw_ptr_buffer_load(T.i32x4, rsrc, (base + lane * 16 + 1024 * i).ir_value(),
                                                  fx.Int32(0).ir_value(), 0))
                acc = acc + fx.Int32(v[0])
        fx.ptr_store(Vec.from_elements([acc], Int32), fx.add_offset(fx.get_iter(out_t), bid * 64 + lane))

    @flyc.jit
    def launch(x_t, out_t, nbytes: fx.Int32, stream: fx.Stream):
        vl1d_probe(x_t, out_t, nbytes).launch(grid=(GRID, 1, 1), block=(64, 1, 1), stream=stream)

    def call(x, out):
        launch(x.view(-1), out.view(-1), x.numel() * 4, fx.Stream(torch.cuda.current_stream()))

    return call


if __name__ == "__main__":
    path, mode, fbytes = sys.argv[1], sys.argv[2], int(sys.argv[3])
    x = torch.randint(0, 1000, (GRID * fbytes // 4,), dtype=torch.int32, device="cuda")
    out = torch.empty(GRID * 64, dtype=torch.int32, device="cuda")
    fn = build(path == "lds", mode == "shared", fbytes)
    fn(x, out)  # compile and warm
    torch.cuda.synchronize()
    fn(x, out)
    torch.cuda.synchronize()
    print("done")
