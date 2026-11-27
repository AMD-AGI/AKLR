"""One arm per process: a probe kernel stores Y[tid] = 1 inside a conditional (Y starts at 0), 1 block x 256 threads.
Prints one JSON line: whether trace/compile raised (type, message), and how many lanes stored, which lanes."""
import json
import sys
import traceback

import torch
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import gpu, rocdl, const_expr
from flydsl._mlir import ir
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl.expr.typing import T

N = 256
TYPES = {}


def _rsrc(tensor):
    buf = rocdl.make_buffer_tensor(tensor, max_size=False, num_records_bytes=N * 4)
    return fx.arith.unwrap(rocdl.get_buffer_rsrc(fx.get_iter(buf)))


def _store(Y, tid, val):
    ry = _rsrc(Y)
    off = fx.arith.unwrap(tid * 4)
    zero = fx.arith.unwrap(fx.arith.constant(0))
    rocdl_d.RawPtrBufferStoreOp(fx.arith.unwrap(val), ry, off, zero, aux=ir.IntegerAttr.get(T.i32, 0))


# plain (undecorated) helpers, called from the kernel body
def helper_if(Y, tid, lane):
    if lane == fx.Int32(0):
        _store(Y, tid, fx.Int32(1))


def helper_if_raw(Y, tid):
    if gpu.thread_id("x") == 0:      # raw ArithValue comparison: an ir i1 value, truthy as a Python object
        _store(Y, tid, fx.Int32(1))


@flyc.jit
def helper_jit_if(Y, tid, lane):
    if lane == fx.Int32(0):
        _store(Y, tid, fx.Int32(1))


def helper_select(Y, tid, lane):
    _store(Y, tid, (lane == fx.Int32(0)).select(fx.Int32(1), fx.Int32(0)))


def make(arm):
    kbs = {} if arm.endswith("_nokbs") else {"known_block_size": [N, 1, 1]}
    arm = arm.removesuffix("_nokbs")

    @flyc.kernel(**kbs)
    def k(Y: fx.Tensor):
        tid = fx.thread_idx.x
        lane = tid % fx.Int32(64)
        warp_id = tid // fx.Int32(64)
        if const_expr(arm == "rt_if_lane"):              # runtime if in the decorated body (the page's form)
            if lane == fx.Int32(0):
                _store(Y, tid, fx.Int32(1))
        if const_expr(arm == "rt_if_warp"):
            if warp_id == fx.Int32(0):
                _store(Y, tid, fx.Int32(1))
        if const_expr(arm == "rt_if_tid_raw"):           # runtime if on raw gpu.thread_id("x"), no fx wrapper
            if gpu.thread_id("x") == 0:
                _store(Y, tid, fx.Int32(1))
        if const_expr(arm == "const_lane_dsl"):          # the form the page forbids
            if const_expr(lane == fx.Int32(0)):
                _store(Y, tid, fx.Int32(1))
        if const_expr(arm == "const_lane_int"):
            if const_expr(lane == 0):
                _store(Y, tid, fx.Int32(1))
        if const_expr(arm == "const_warp"):
            if const_expr(warp_id == 0):
                _store(Y, tid, fx.Int32(1))
        if const_expr(arm == "const_tid_raw"):           # gpu.thread_id("x") straight, as on the page
            if const_expr(gpu.thread_id("x") == 0):
                _store(Y, tid, fx.Int32(1))
        if const_expr(arm == "const_tid_raw_ne"):
            if const_expr(gpu.thread_id("x") != 0):
                _store(Y, tid, fx.Int32(1))
        if const_expr(arm == "const_tid_raw_eq5"):
            if const_expr(gpu.thread_id("x") == 5):
                _store(Y, tid, fx.Int32(1))
        if const_expr(arm.startswith("const_tid_raw")):
            TYPES["thread_id"] = type(gpu.thread_id("x")).__name__
            TYPES["thread_id == 0"] = repr(gpu.thread_id("x") == 0)[:80]
        if const_expr(arm == "const_lane_id"):           # fx lane_id() helper
            if const_expr(gpu.lane_id() == 0):
                _store(Y, tid, fx.Int32(1))
        if const_expr(arm == "helper_if"):               # runtime if inside a plain helper
            helper_if(Y, tid, lane)
        if const_expr(arm == "helper_if_raw"):
            helper_if_raw(Y, tid)
        if const_expr(arm == "helper_jit_if"):           # the helper decorated with @flyc.jit
            helper_jit_if(Y, tid, lane)
        if const_expr(arm == "helper_select"):           # branch-free helper
            helper_select(Y, tid, lane)

    @flyc.jit
    def launch(Y: fx.Tensor, stream: fx.Stream):
        k(Y).launch(grid=(1, 1, 1), block=(N, 1, 1), stream=stream)

    return launch


def main():
    arm = sys.argv[1]
    out = {"arm": arm, "raised": 0, "error_type": None, "error": None, "lanes_stored": None, "lanes": None}
    y = torch.zeros(N, dtype=torch.int32, device="cuda")
    try:
        make(arm)(y, torch.cuda.current_stream())
        torch.cuda.synchronize()
        lanes = torch.nonzero(y == 1).flatten().tolist()
        out["lanes_stored"] = len(lanes)
        out["lanes"] = lanes[:16]
    except Exception as e:  # noqa: BLE001 - the error is the reading
        out["raised"] = 1
        out["error_type"] = type(e).__name__
        out["error"] = str(e).splitlines()[0][:300] if str(e) else repr(e)
        out["tb_tail"] = traceback.format_exc().splitlines()[-6:]
    out["types"] = TYPES
    print(json.dumps(out))


if __name__ == "__main__":
    main()
