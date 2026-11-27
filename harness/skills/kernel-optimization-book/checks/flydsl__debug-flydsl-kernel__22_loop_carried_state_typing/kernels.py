"""Probe kernels of check_1.py (generated; one kernel per carried value and region form)."""
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr.typing import Int32
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as marith
from flydsl._mlir.extras import types as T
from flydsl.expr.utils.arith import ArithValue
from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.tensor_shim import ptr_buf_tensor
import types as pytypes
from flydsl.expr.typing import as_ir_value
from flydsl.expr.numeric import Numeric


def vadd(a, b):
    return marith.AddFOp(a, b).result          # a raw vector OpResult, not an fx Vector


def fadd(a, b):
    return marith.AddFOp(a, b).result


def iadd(a, b):
    return marith.AddIOp(a, b).result


def i2f(a):
    return marith.SIToFPOp(T.f32(), a).result


def idx2i(a):
    return marith.IndexCastOp(T.i32(), a).result


def prologue(x_ptr, o_ptr):
    rx = buffer_ops.create_buffer_resource(x_ptr)
    ro = buffer_ops.create_buffer_resource(o_ptr)
    vx = buffer_ops.buffer_load(rx, fx.Int32(0), vec_width=4, dtype=T.f32())      # x[0:4], an fx Vector
    x1 = fx.Float32(buffer_ops.buffer_load(rx, fx.Int32(1), vec_width=1, dtype=T.f32())).ir_value()   # x[1]
    c1 = marith.ConstantOp(T.i32(), 1).result
    ci1 = marith.ConstantOp(ir.IndexType.get(), 1).result
    return rx, ro, vx, x1, c1, ci1

@flyc.kernel
def k_rawvec_init(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    v = vadd(vx, vx)
    for i, st in range(0, n, 1, init=[v]):
        nv = vadd(st[0], vx)
        r = yield [nv]
    v = r
    buffer_ops.buffer_store(v, ro, fx.Int32(0))

@flyc.kernel
def k_rawvec_range(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    v = vadd(vx, vx)
    for i in range(fx.Int32(0), n, fx.Int32(1)):
        v = vadd(v, vx)
    buffer_ops.buffer_store(v, ro, fx.Int32(0))

@flyc.kernel
def k_rawvec_if(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    v = vadd(vx, vx)
    if n > fx.Int32(2):
        v = vadd(v, vx)
    buffer_ops.buffer_store(v, ro, fx.Int32(0))

@flyc.kernel
def k_rawvec_while(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    v = vadd(vx, vx)
    i = fx.Int32(0)
    while i < n:
        v = vadd(v, vx)
        i = i + fx.Int32(1)
    buffer_ops.buffer_store(v, ro, fx.Int32(0))

@flyc.kernel
def k_fxvec_init(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    v = vx + vx
    for i, st in range(0, n, 1, init=[v]):
        nv = st[0] + vx
        r = yield [nv]
    v = r
    buffer_ops.buffer_store(v, ro, fx.Int32(0))

@flyc.kernel
def k_fxvec_range(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    v = vx + vx
    for i in range(fx.Int32(0), n, fx.Int32(1)):
        v = v + vx
    buffer_ops.buffer_store(v, ro, fx.Int32(0))

@flyc.kernel
def k_fxvec_if(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    v = vx + vx
    if n > fx.Int32(2):
        v = v + vx
    buffer_ops.buffer_store(v, ro, fx.Int32(0))

@flyc.kernel
def k_fxvec_while(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    v = vx + vx
    i = fx.Int32(0)
    while i < n:
        v = v + vx
        i = i + fx.Int32(1)
    buffer_ops.buffer_store(v, ro, fx.Int32(0))

@flyc.kernel
def k_rsrc_init(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    v = rx
    for i, st in range(0, n, 1, init=[v]):
        nv = buffer_ops.create_buffer_resource(y_ptr)
        r = yield [nv]
    v = r
    o[0] = fx.Float32(buffer_ops.buffer_load(v, fx.Int32(1), vec_width=1, dtype=T.f32()))
    o[1] = fx.Float32(1.0) if isinstance(v, Numeric) else fx.Float32(0.0)

@flyc.kernel
def k_rsrc_range(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    v = rx
    for i in range(fx.Int32(0), n, fx.Int32(1)):
        v = buffer_ops.create_buffer_resource(y_ptr)
    o[0] = fx.Float32(buffer_ops.buffer_load(v, fx.Int32(1), vec_width=1, dtype=T.f32()))
    o[1] = fx.Float32(1.0) if isinstance(v, Numeric) else fx.Float32(0.0)

@flyc.kernel
def k_rsrc_if(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    v = rx
    if n > fx.Int32(2):
        v = buffer_ops.create_buffer_resource(y_ptr)
    o[0] = fx.Float32(buffer_ops.buffer_load(v, fx.Int32(1), vec_width=1, dtype=T.f32()))
    o[1] = fx.Float32(1.0) if isinstance(v, Numeric) else fx.Float32(0.0)

@flyc.kernel
def k_rsrc_while(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    v = rx
    i = fx.Int32(0)
    while i < n:
        v = buffer_ops.create_buffer_resource(y_ptr)
        i = i + fx.Int32(1)
    o[0] = fx.Float32(buffer_ops.buffer_load(v, fx.Int32(1), vec_width=1, dtype=T.f32()))
    o[1] = fx.Float32(1.0) if isinstance(v, Numeric) else fx.Float32(0.0)

@flyc.kernel
def k_arith_f32_init(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    v = ArithValue(fadd(x1, x1))
    for i, st in range(0, n, 1, init=[v]):
        nv = ArithValue(fadd(as_ir_value(st[0]), x1))
        r = yield [nv]
    v = r
    o[0] = fx.Float32(v)
    o[1] = fx.Float32(1.0) if isinstance(v, Numeric) else fx.Float32(0.0)

@flyc.kernel
def k_arith_f32_range(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    v = ArithValue(fadd(x1, x1))
    for i in range(fx.Int32(0), n, fx.Int32(1)):
        v = ArithValue(fadd(as_ir_value(v), x1))
    o[0] = fx.Float32(v)
    o[1] = fx.Float32(1.0) if isinstance(v, Numeric) else fx.Float32(0.0)

@flyc.kernel
def k_arith_f32_if(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    v = ArithValue(fadd(x1, x1))
    if n > fx.Int32(2):
        v = ArithValue(fadd(as_ir_value(v), x1))
    o[0] = fx.Float32(v)
    o[1] = fx.Float32(1.0) if isinstance(v, Numeric) else fx.Float32(0.0)

@flyc.kernel
def k_arith_f32_while(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    v = ArithValue(fadd(x1, x1))
    i = fx.Int32(0)
    while i < n:
        v = ArithValue(fadd(as_ir_value(v), x1))
        i = i + fx.Int32(1)
    o[0] = fx.Float32(v)
    o[1] = fx.Float32(1.0) if isinstance(v, Numeric) else fx.Float32(0.0)

@flyc.kernel
def k_arith_i32_init(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    v = ArithValue(iadd(c1, c1))
    for i, st in range(0, n, 1, init=[v]):
        nv = ArithValue(iadd(as_ir_value(st[0]), c1))
        r = yield [nv]
    v = r
    o[0] = fx.Float32(i2f(as_ir_value(v)))
    o[1] = fx.Float32(1.0) if isinstance(v, Numeric) else fx.Float32(0.0)

@flyc.kernel
def k_arith_i32_range(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    v = ArithValue(iadd(c1, c1))
    for i in range(fx.Int32(0), n, fx.Int32(1)):
        v = ArithValue(iadd(as_ir_value(v), c1))
    o[0] = fx.Float32(i2f(as_ir_value(v)))
    o[1] = fx.Float32(1.0) if isinstance(v, Numeric) else fx.Float32(0.0)

@flyc.kernel
def k_arith_i32_if(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    v = ArithValue(iadd(c1, c1))
    if n > fx.Int32(2):
        v = ArithValue(iadd(as_ir_value(v), c1))
    o[0] = fx.Float32(i2f(as_ir_value(v)))
    o[1] = fx.Float32(1.0) if isinstance(v, Numeric) else fx.Float32(0.0)

@flyc.kernel
def k_arith_i32_while(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    v = ArithValue(iadd(c1, c1))
    i = fx.Int32(0)
    while i < n:
        v = ArithValue(iadd(as_ir_value(v), c1))
        i = i + fx.Int32(1)
    o[0] = fx.Float32(i2f(as_ir_value(v)))
    o[1] = fx.Float32(1.0) if isinstance(v, Numeric) else fx.Float32(0.0)

@flyc.kernel
def k_opres_f32_init(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    v = fadd(x1, x1)
    for i, st in range(0, n, 1, init=[v]):
        nv = fadd(as_ir_value(st[0]), x1)
        r = yield [nv]
    v = r
    o[0] = fx.Float32(v)
    o[1] = fx.Float32(1.0) if isinstance(v, Numeric) else fx.Float32(0.0)

@flyc.kernel
def k_opres_f32_range(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    v = fadd(x1, x1)
    for i in range(fx.Int32(0), n, fx.Int32(1)):
        v = fadd(as_ir_value(v), x1)
    o[0] = fx.Float32(v)
    o[1] = fx.Float32(1.0) if isinstance(v, Numeric) else fx.Float32(0.0)

@flyc.kernel
def k_opres_f32_if(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    v = fadd(x1, x1)
    if n > fx.Int32(2):
        v = fadd(as_ir_value(v), x1)
    o[0] = fx.Float32(v)
    o[1] = fx.Float32(1.0) if isinstance(v, Numeric) else fx.Float32(0.0)

@flyc.kernel
def k_opres_f32_while(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    v = fadd(x1, x1)
    i = fx.Int32(0)
    while i < n:
        v = fadd(as_ir_value(v), x1)
        i = i + fx.Int32(1)
    o[0] = fx.Float32(v)
    o[1] = fx.Float32(1.0) if isinstance(v, Numeric) else fx.Float32(0.0)

@flyc.kernel
def k_index_init(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    v = iadd(ci1, ci1)
    for i, st in range(0, n, 1, init=[v]):
        nv = iadd(as_ir_value(st[0]), ci1)
        r = yield [nv]
    v = r
    o[0] = fx.Float32(i2f(idx2i(as_ir_value(v))))
    o[1] = fx.Float32(1.0) if isinstance(v, Numeric) else fx.Float32(0.0)

@flyc.kernel
def k_index_range(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    v = iadd(ci1, ci1)
    for i in range(fx.Int32(0), n, fx.Int32(1)):
        v = iadd(as_ir_value(v), ci1)
    o[0] = fx.Float32(i2f(idx2i(as_ir_value(v))))
    o[1] = fx.Float32(1.0) if isinstance(v, Numeric) else fx.Float32(0.0)

@flyc.kernel
def k_index_if(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    v = iadd(ci1, ci1)
    if n > fx.Int32(2):
        v = iadd(as_ir_value(v), ci1)
    o[0] = fx.Float32(i2f(idx2i(as_ir_value(v))))
    o[1] = fx.Float32(1.0) if isinstance(v, Numeric) else fx.Float32(0.0)

@flyc.kernel
def k_index_while(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    v = iadd(ci1, ci1)
    i = fx.Int32(0)
    while i < n:
        v = iadd(as_ir_value(v), ci1)
        i = i + fx.Int32(1)
    o[0] = fx.Float32(i2f(idx2i(as_ir_value(v))))
    o[1] = fx.Float32(1.0) if isinstance(v, Numeric) else fx.Float32(0.0)

# ---- containers, promotion and mismatches (x = arange(16): x[1] = 1, x[2] = 2) ----

def _store_cont(o, s):
    o[0] = fx.Float32(s["p"][0])
    o[1] = fx.Float32(s["p"][1].q)
    o[2] = fx.Float32(s["l"][0])


@flyc.kernel
def k_cont_range(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    a = fx.Float32(x1)
    s = {"p": (a, pytypes.SimpleNamespace(q=a + a)), "l": [a + a + a]}
    for i in range(fx.Int32(0), n, fx.Int32(1)):
        s = {"l": [s["l"][0] + a], "p": (s["p"][0] + a, pytypes.SimpleNamespace(q=s["p"][1].q + a))}
    _store_cont(o, s)


@flyc.kernel
def k_cont_if(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    a = fx.Float32(x1)
    s = {"p": (a, pytypes.SimpleNamespace(q=a + a)), "l": [a + a + a]}
    if n > fx.Int32(2):
        s = {"l": [s["l"][0] + a], "p": (s["p"][0] + a, pytypes.SimpleNamespace(q=s["p"][1].q + a))}
    _store_cont(o, s)


@flyc.kernel
def k_cont_while(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    a = fx.Float32(x1)
    s = {"p": (a, pytypes.SimpleNamespace(q=a + a)), "l": [a + a + a]}
    i = fx.Int32(0)
    while i < n:
        s = {"l": [s["l"][0] + a], "p": (s["p"][0] + a, pytypes.SimpleNamespace(q=s["p"][1].q + a))}
        i = i + fx.Int32(1)
    _store_cont(o, s)


@flyc.kernel
def k_promote_int(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    acc = 0
    for i in range(fx.Int32(0), n, fx.Int32(1)):
        acc = acc + fx.Int32(2)
    o[0] = fx.Float32(i2f(fx.Int32(acc).ir_value()))
    o[1] = fx.Float32(1.0) if isinstance(acc, fx.Int32) else fx.Float32(0.0)


@flyc.kernel
def k_promote_float(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    acc = 0.0
    for i in range(fx.Int32(0), n, fx.Int32(1)):
        acc = acc + fx.Float32(x1)
    o[0] = fx.Float32(acc)
    o[1] = fx.Float32(1.0) if isinstance(acc, fx.Float32) else fx.Float32(0.0)


@flyc.kernel
def k_bad_type(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    acc = 0
    for i in range(fx.Int32(0), n, fx.Int32(1)):
        acc = fx.Float32(x1)
    o[0] = fx.Float32(acc)


@flyc.kernel
def k_bad_len(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    a = fx.Float32(x1)
    lst = [a]
    for i in range(fx.Int32(0), n, fx.Int32(1)):
        lst = [lst[0] + a, a]
    o[0] = fx.Float32(lst[0])


@flyc.kernel
def k_bad_keys(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    a = fx.Float32(x1)
    d = {"a": a}
    for i in range(fx.Int32(0), n, fx.Int32(1)):
        d = {"b": a}
    o[0] = fx.Float32(a)


@flyc.kernel
def k_init_container(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    a = fx.Float32(x1)
    pair = [a, a + a]
    for i, st in range(0, n, 1, init=[pair]):
        r = yield [st[0]]
    o[0] = fx.Float32(a)


@flyc.kernel
def k_rawvec_in_list_range(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    lst = [vadd(vx, vx)]
    for i in range(fx.Int32(0), n, fx.Int32(1)):
        lst = [vadd(lst[0], vx)]
    buffer_ops.buffer_store(lst[0], ro, fx.Int32(0))


@flyc.kernel
def k_rawop_on_carried_range(x_ptr: fx.Tensor, y_ptr: fx.Tensor, o_ptr: fx.Tensor, n: Int32):
    # an ArithValue carried by a plain range, then given straight to a raw arith op inside the body
    o = ptr_buf_tensor(o_ptr, fx.Float32)
    rx, ro, vx, x1, c1, ci1 = prologue(x_ptr, o_ptr)
    v = ArithValue(fadd(x1, x1))
    for i in range(fx.Int32(0), n, fx.Int32(1)):
        v = ArithValue(fadd(v, x1))
    o[0] = fx.Float32(v)

KERNELS = [k_rawvec_init, k_rawvec_range, k_rawvec_if, k_rawvec_while, k_fxvec_init, k_fxvec_range, k_fxvec_if, k_fxvec_while, k_rsrc_init, k_rsrc_range, k_rsrc_if, k_rsrc_while, k_arith_f32_init, k_arith_f32_range, k_arith_f32_if, k_arith_f32_while, k_arith_i32_init, k_arith_i32_range, k_arith_i32_if, k_arith_i32_while, k_opres_f32_init, k_opres_f32_range, k_opres_f32_if, k_opres_f32_while, k_index_init, k_index_range, k_index_if, k_index_while, k_rawop_on_carried_range, k_cont_range, k_cont_if, k_cont_while, k_promote_int, k_promote_float, k_bad_type, k_bad_len, k_bad_keys, k_init_container, k_rawvec_in_list_range]
