"""FlyDSL spelling probe, one mode per fresh process (a failed instruction selection or an MLIR assertion aborts
the whole process, so the check runs every mode in its own). Prints one line `PROBE <json>`.

  imports            what the 0.2.4 spellings resolve to: `from flydsl.expr import buffer_ops`, flydsl.expr.vector,
                     fx.vector, fx.ArithValue, a top-level `kernels` package; and the 0.3.x spellings beside them.
  copy <bits>        global -> registers -> global through fx.rocdl.make_buffer_tensor and BufferCopy<bits>b (one
                     wave, 64 lanes, bits/32 f32 per lane); reports whether Out == Src.
  raw                the same round trip through raw fx.rocdl.raw_ptr_buffer_load / raw_ptr_buffer_store (dword).
  vector             a vector<4xf32> load wrapped in fx.Vector, Vector arithmetic (v + v, .maximumf), elementwise
                     store; reports whether Out == max(2*Src, 0).
  lds <bits> [api]   global -> LDS by the buffer_load ... lds DMA atom, barrier, LDS -> global by scalar loads;
                     api=named uses BufferCopyLDS<bits>b(), api=generic uses BufferCopyLDS(bits). Reports whether
                     the atom raised, whether Out == Src, and the buffer_load...lds lines of the dumped ISA.
"""
import json
import os
import re
import sys
import tempfile


def imports():
    import importlib
    import flydsl
    import flydsl.expr as fx
    out = {"version": flydsl.__version__}

    def try_import(stmt):
        try:
            exec(stmt, {})
            return "ok"
        except Exception as e:  # noqa: BLE001
            return type(e).__name__

    out["from flydsl.expr import buffer_ops"] = try_import("from flydsl.expr import buffer_ops")
    out["import flydsl.expr.buffer_ops"] = try_import("import flydsl.expr.buffer_ops")
    out["import kernels.common.buffer_ops"] = try_import("import kernels.common.buffer_ops")
    out["import flydsl.expr.vector"] = try_import("import flydsl.expr.vector")
    out["import flydsl._mlir.dialects.vector"] = try_import("import flydsl._mlir.dialects.vector")
    out["import aiter.ops.flydsl.kernels.buffer_ops"] = try_import("import aiter.ops.flydsl.kernels.buffer_ops")
    site = os.path.dirname(os.path.dirname(flydsl.__file__))
    out["wheel ships kernels/common/buffer_ops.py"] = os.path.exists(os.path.join(site, "kernels", "common",
                                                                                   "buffer_ops.py"))

    def try_attr(obj, name):
        try:
            getattr(obj, name)
            return "ok"
        except Exception as e:  # noqa: BLE001
            return type(e).__name__

    for name in ("vector", "Vector", "ArithValue", "Int32", "Float32"):
        out[f"fx.{name}"] = try_attr(fx, name)
    out["fx.arith.ArithValue"] = try_attr(fx.arith, "ArithValue")
    for name in ("make_buffer_tensor", "BufferCopy32b", "BufferCopy64b", "BufferCopy128b", "raw_ptr_buffer_load",
                 "raw_ptr_buffer_store", "BufferCopyLDS32b", "BufferCopyLDS64b", "BufferCopyLDS128b"):
        out[f"fx.rocdl.{name}"] = try_attr(fx.rocdl, name)
    try:
        fx.rocdl.BufferCopyLDS64b()
        out["BufferCopyLDS64b()"] = "returned"
    except Exception as e:  # noqa: BLE001
        out["BufferCopyLDS64b()"] = type(e).__name__
    return out


def _launch(kernel_fn, src, out):
    import torch
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    @flyc.jit
    def launch(Src: fx.Tensor, Out: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        kernel_fn(Src, Out).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    launch(src, out, torch.cuda.current_stream())
    torch.cuda.synchronize()


def copy(bits):
    import torch
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr.typing import T
    epl = bits // 32

    @flyc.kernel
    def buffer_roundtrip(Src: fx.Tensor, Out: fx.Tensor):
        tid = fx.thread_idx.x
        src = fx.logical_divide(fx.rocdl.make_buffer_tensor(Src), fx.make_layout(epl, 1))
        dst = fx.logical_divide(fx.rocdl.make_buffer_tensor(Out), fx.make_layout(epl, 1))
        atom = fx.make_copy_atom(getattr(fx.rocdl, f"BufferCopy{bits}b")(), bits)
        reg_ty = fx.MemRefType.get(T.f32, fx.LayoutType.get(epl, 1), fx.AddressSpace.Register)
        rr = fx.memref_alloca(reg_ty, fx.make_layout(epl, 1))
        fx.copy_atom_call(atom, fx.slice(src, (None, tid)), rr)
        fx.copy_atom_call(atom, rr, fx.slice(dst, (None, tid)))

    src = torch.arange(64 * epl, device="cuda", dtype=torch.float32) + 1
    out = torch.zeros_like(src)
    _launch(buffer_roundtrip, src, out)
    return {"match": bool(torch.equal(src, out))}


def _aux():
    # the aux operand is an i32 attribute or an i32 value depending on the generated op signature (as aiter's
    # buffer_ops decides it)
    import inspect
    import flydsl.expr as fx
    from flydsl._mlir import ir
    if inspect.signature(fx.rocdl.RawPtrBufferLoadOp).parameters["aux"].kind is inspect.Parameter.KEYWORD_ONLY:
        return ir.IntegerAttr.get(ir.IntegerType.get_signless(32), 0)
    return fx.Int32(0).ir_value()


def raw():
    import torch
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr.typing import T

    @flyc.kernel
    def raw_roundtrip(Src: fx.Tensor, Out: fx.Tensor):
        tid = fx.thread_idx.x
        rs = fx.rocdl.get_buffer_rsrc(fx.rocdl.make_buffer_ptr(fx.get_iter(Src)))
        ro = fx.rocdl.get_buffer_rsrc(fx.rocdl.make_buffer_ptr(fx.get_iter(Out)))
        off = (fx.Int32(tid) * fx.Int32(4)).ir_value()
        zero = fx.Int32(0).ir_value()
        v = fx.rocdl.raw_ptr_buffer_load(T.f32, rs, off, zero, aux=_aux())
        fx.rocdl.raw_ptr_buffer_store(v, ro, off, zero, aux=_aux())

    src = torch.arange(64, device="cuda", dtype=torch.float32) + 1
    out = torch.zeros_like(src)
    _launch(raw_roundtrip, src, out)
    return {"match": bool(torch.equal(src, out))}


def vector():
    import torch
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr.typing import T

    @flyc.kernel
    def vector_ops(Src: fx.Tensor, Out: fx.Tensor):
        tid = fx.thread_idx.x
        g4 = fx.PointerType.get(T.f32, fx.AddressSpace.Global, 16)
        g1 = fx.PointerType.get(T.f32, fx.AddressSpace.Global, 4)
        base = fx.Int64(fx.ptrtoint(fx.get_iter(Src))) + fx.Int64(tid) * fx.Int64(16)
        v = fx.Vector(fx.ptr_load(fx.inttoptr(g4, base), result_type=T.vec(4, T.f32)))
        w = (v + v).maximumf(fx.Vector.filled(4, 0.0, fx.Float32))
        obase = fx.Int64(fx.ptrtoint(fx.get_iter(Out))) + fx.Int64(tid) * fx.Int64(16)
        for i in fx.range_constexpr(4):
            fx.ptr_store(w[i], fx.inttoptr(g1, obase + fx.Int64(4 * i)))

    src = torch.randn(256, device="cuda", dtype=torch.float32)
    out = torch.zeros_like(src)
    _launch(vector_ops, src, out)
    return {"match": bool(torch.equal(torch.clamp(src * 2, min=0), out))}


def lds(bits, api):
    import torch
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr import gpu
    from flydsl.expr.typing import T
    width = bits // 8
    epl = max(1, width // 4)
    result = {"error": None, "match": None, "isa_lds_loads": None}
    make_atom = getattr(fx.rocdl, f"BufferCopyLDS{bits}b") if api == "named" else (
        lambda: fx.rocdl.BufferCopyLDS(bits))

    @fx.struct
    class SharedStorage:
        buf: fx.Array[fx.Float32, 64 * epl, 16]

    @flyc.kernel(known_block_size=[64, 1, 1])
    def lds_roundtrip(Src: fx.Tensor, Out: fx.Tensor):
        tid = fx.thread_idx.x
        store = fx.SharedAllocator().allocate(SharedStorage).peek()
        base = fx.ptrtoint(fx.get_iter(store.buf.view(fx.make_layout(64 * epl, 1))))
        atom = fx.make_copy_atom(make_atom(), bits)
        lds_ptr_ty = fx.PointerType.get(T.f32, fx.AddressSpace.Shared, width)
        buf_ptr = fx.rocdl.make_buffer_ptr(fx.get_iter(Src))
        src = fx.logical_divide(fx.make_view(buf_ptr, fx.make_layout(fx.Int32(64 * epl), fx.Int32(1))),
                                fx.make_layout(1, 1))
        # buffer_load ... lds takes one wave-uniform LDS base (lane 0's) and fans the lanes out from it
        lane0 = fx.rocdl.readfirstlane(fx.Int32.ir_type, fx.Int32(base))
        dst = fx.make_view(fx.inttoptr(lds_ptr_ty, lane0), fx.make_layout(1, 1))
        fx.copy(atom, fx.slice(src, (None, fx.Int32(tid) * fx.Int32(epl))), dst)
        gpu.barrier()
        s1 = fx.PointerType.get(T.f32, fx.AddressSpace.Shared, 4)
        g1 = fx.PointerType.get(T.f32, fx.AddressSpace.Global, 4)
        for j in fx.range_constexpr(epl):
            idx = fx.Int32(tid) * fx.Int32(epl) + fx.Int32(j)
            v = fx.ptr_load(fx.inttoptr(s1, fx.Int32(base) + idx * fx.Int32(4)), result_type=T.f32)
            fx.ptr_store(v, fx.inttoptr(g1, fx.Int64(fx.ptrtoint(fx.get_iter(Out))) + fx.Int64(idx) * fx.Int64(4)))

    src = torch.arange(64 * epl, device="cuda", dtype=torch.float32) + 1
    out = torch.zeros_like(src)
    try:
        _launch(lds_roundtrip, src, out)
    except Exception as e:  # noqa: BLE001 - the 0.3.2 BufferCopyLDS64b raises ValueError while tracing
        cause = e
        while cause.__cause__ is not None or cause.__context__ is not None:
            cause = cause.__cause__ or cause.__context__
        result["error"] = f"{type(cause).__name__}: {str(cause)[:160]}"
        return result
    result["match"] = bool(torch.equal(src, out))
    lines = []
    for root, _, names in os.walk(os.environ["FLYDSL_DUMP_DIR"]):
        for name in names:
            if name.endswith((".s", ".asm", ".isa")) or "isa" in name.lower() or "asm" in name.lower():
                text = open(os.path.join(root, name), errors="ignore").read()
                lines += [l.strip() for l in text.splitlines() if re.search(r"buffer_load\w*\s.*\blds\b", l)]
    result["isa_lds_loads"] = sorted(set(lines))
    return result


if __name__ == "__main__":
    mode, args = sys.argv[1], sys.argv[2:]
    if mode == "imports":
        res = imports()
    elif mode == "copy":
        res = copy(int(args[0]))
    elif mode == "raw":
        res = raw()
    elif mode == "vector":
        res = vector()
    elif mode == "lds":
        res = lds(int(args[0]), args[1] if len(args) > 1 else "named")
    import flydsl
    res["version"] = flydsl.__version__
    print("PROBE " + json.dumps(res))
