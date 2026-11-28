"""Probe kernels for flydsl/language/limits.md, section "Unclassified". build(variant) returns the jit launcher
and its example arguments. Variants (each names what it differs in):
  attr_bare / attr_llvm / attr_none      value_attrs {"passthrough"|"llvm.passthrough": [["kbcheck-probe","1"]]}
  wpe_walk_before / wpe_walk_after / wpe_value_attrs / wpe_hint   rocdl.waves_per_eu 3 four ways
  regs_none / regs_cap<N> / regs_wpe<W> / regs_maxnreg<N>          a VALU kernel with ~R live f32 (R=REGS env)
  lds_<form>_a<align>                    one 16-byte LDS load: form 'ptr' (fx.ptr_load through PointerType align),
                                         'llvm' (llvm.LoadOp alignment); offset 'c' tid*16 or 'r' + a runtime byte
                                         offset argument: e.g. lds_ptr_r_a4
  ldsbytes<N>                            a static SharedAllocator struct of N bytes, written and read back
  math_<fn>_<mode>                        fx.<fn>(4 f32 lanes, fastmath=mode)  mode: default | fast
  waitcnt                               fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0) after the load (arch-dispatched helper)
  denorm_none / denorm_pt                 "denormal-fp-math-f32"="preserve-sign,preserve-sign" through llvm.passthrough
  bar_merge / bar_asm / bar_uniform       wave 0: barrier;barrier  wave 1: barrier; ds_write; barrier; then all read
                                         wave 1's LDS word. bar_asm puts an empty side-effecting inline asm between
                                         wave 0's two barriers. bar_uniform: both waves barrier;ds_write;barrier.
"""
import os
import torch
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import gpu, const_expr, range_constexpr
from flydsl.expr.typing import T

F32 = fx.Float32


def _raw(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


def _io(n_in, n_out, dev):
    x = torch.randn(n_in, device=dev)
    y = torch.zeros(n_out, device=dev)
    return x, y


def _vec4_ld(X, i):
    a = fx.logical_divide(X, fx.make_layout(4, 1))
    r = fx.make_rmem_tensor(4, F32)
    fx.copy_atom_call(fx.make_copy_atom(fx.UniversalCopy128b(), F32), fx.slice(a, (None, i)), r)
    return r


def _vec4_st(Y, i, r):
    a = fx.logical_divide(Y, fx.make_layout(4, 1))
    fx.copy_atom_call(fx.make_copy_atom(fx.UniversalCopy128b(), F32), r, fx.slice(a, (None, i)))


def build(variant, dev="cpu"):
    regs = int(os.environ.get("REGS", "64"))
    kattrs, hints = None, {}
    if variant == "attr_bare":
        kattrs = {"passthrough": [["kbcheck-probe", "1"]]}
    elif variant == "attr_llvm":
        kattrs = {"llvm.passthrough": [["kbcheck-probe", "1"]]}
    elif variant == "wpe_value_attrs":
        kattrs = {"rocdl.waves_per_eu": 3}
    elif variant == "wpe_hint":
        hints = {"waves_per_eu": 3}
    elif variant.startswith("regs_cap"):
        kattrs = {"llvm.passthrough": [["amdgpu-num-vgpr", variant[8:]]]}
    elif variant.startswith("regs_wpe"):
        hints = {"waves_per_eu": int(variant[8:])}
    elif variant.startswith("regs_maxnreg"):
        hints = {"maxnreg": int(variant[12:])}
    elif variant == "denorm_pt":
        kattrs = {"llvm.passthrough": [["denormal-fp-math-f32", "preserve-sign,preserve-sign"]]}

    nbytes = int(variant[8:]) if variant.startswith("ldsbytes") else 4096

    @fx.struct
    class Big:
        buf: fx.Array[fx.Int32, nbytes // 4, 16]

    @fx.struct
    class Small:
        buf: fx.Array[fx.Int32, 64 * 8, 16]

    @flyc.kernel
    def k(X: fx.Tensor, Y: fx.Tensor, off: fx.Int32):
        tid = fx.thread_idx.x
        if const_expr(variant.startswith("regs_")):
            vs = [_vec4_ld(X, tid * (regs // 4) + j).load() for j in range_constexpr(regs // 4)]
            for o in range_constexpr(4):
                acc = vs[o] * vs[(o + 1) % len(vs)]
                for j in range_constexpr(len(vs)):
                    acc = acc + vs[j] * vs[(j + o + 3) % len(vs)]
                r = fx.make_rmem_tensor(4, F32)
                r.store(acc)
                _vec4_st(Y, tid * 4 + o, r)
        elif const_expr(variant.startswith("math_")):
            _, fn, mode = variant.split("_")
            v = _vec4_ld(X, tid).load()
            f = getattr(fx, fn)
            out = f(v) if mode == "default" else f(v, fastmath=mode)
            r = fx.make_rmem_tensor(4, F32)
            r.store(out)
            _vec4_st(Y, tid, r)
        elif const_expr(variant.startswith("lds_")):
            _, form, offk, al = variant.split("_")
            align = int(al[1:])
            sh = fx.SharedAllocator().allocate(Small).peek()
            base_i32 = fx.recast_iter(fx.Int32, sh.buf.ptr)
            # every thread writes its 4 words (scalar stores), then reads 4 words of the next thread
            for j in range_constexpr(4):
                fx.ptr_store(fx.Int32(tid * 4 + j), fx.add_offset(base_i32, tid * 4 + j))
            gpu.barrier()
            nxt = (tid + 1) % 64
            byte = nxt * 16 if offk == "c" else nxt * 16 + off
            if const_expr(form == "ptr"):
                addr = fx.Int64(fx.ptrtoint(sh.buf.ptr)) + fx.Int64(byte)
                p = fx.inttoptr(fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Shared, align), addr)
                v = fx.ptr_load(p, fx.Vector.make_type(4, fx.Int32) if hasattr(fx.Vector, "make_type") else None)
            else:
                addr = fx.Int32(fx.ptrtoint(sh.buf.ptr)) + byte
                p3 = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), _raw(addr)).result
                v = llvm.LoadOp(ir.VectorType.get([4], T.i32), p3, alignment=align).result
                v = fx.Vector(v, dtype=fx.Int32) if not hasattr(v, "bitcast") else v
            r = fx.make_rmem_tensor(4, F32)
            r.store(fx.Vector(_raw(v), dtype=fx.Int32).bitcast(F32) if not hasattr(v, "bitcast") else v.bitcast(F32))
            _vec4_st(Y, tid, r)
        elif const_expr(variant.startswith("ldsbytes")):
            sh = fx.SharedAllocator().allocate(Big).peek()
            b = fx.recast_iter(fx.Int32, sh.buf.ptr)
            last = nbytes // 4 - 64
            fx.ptr_store(fx.Int32(tid) + 7, fx.add_offset(b, last + tid))
            gpu.barrier()
            w = fx.ptr_load(fx.add_offset(b, last + (tid + 1) % 64))
            r = fx.make_rmem_tensor(4, F32)
            r.store(fx.Vector.filled(4, F32(fx.Int32(w)), F32))
            _vec4_st(Y, tid, r)
        elif const_expr(variant.startswith("bar_")):
            sh = fx.SharedAllocator().allocate(Small).peek()
            b = fx.recast_iter(fx.Int32, sh.buf.ptr)
            wave = tid // 64
            lane = tid % 64
            fx.ptr_store(fx.Int32(0), fx.add_offset(b, 64 + lane)) if False else None
            if wave == 0:
                gpu.barrier()
                if const_expr(variant == "bar_asm"):
                    llvm.InlineAsmOp(None, [], "", "", has_side_effects=True)
                if const_expr(variant == "bar_uniform"):
                    fx.ptr_store(fx.Int32(lane) + off, fx.add_offset(b, 128 + lane))
                gpu.barrier()
            else:
                gpu.barrier()
                fx.ptr_store(fx.Int32(lane) + off, fx.add_offset(b, 64 + lane))
                gpu.barrier()
            w = fx.ptr_load(fx.add_offset(b, 64 + lane))
            r = fx.make_rmem_tensor(4, F32)
            r.store(fx.Vector.filled(4, F32(fx.Int32(w)), F32))
            _vec4_st(Y, tid, r)
            # wave 1's word is lane + off; LDS holds a different word from the previous launch (see probe.py)
        else:
            v = _vec4_ld(X, tid).load()
            if const_expr(variant == "waitcnt"):
                fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
            r = fx.make_rmem_tensor(4, F32)
            r.store(v * 2.0)
            _vec4_st(Y, tid, r)

    threads = 128 if variant.startswith("bar_") else 64

    @flyc.jit
    def launch(X: fx.Tensor, Y: fx.Tensor, off: fx.Int32, stream: fx.Stream = fx.Stream(None)):
        if const_expr(variant.startswith("wpe_walk")):
            ctx = flyc.kernel_function.CompilationContext.get_current() if hasattr(flyc, "kernel_function") else None
            from flydsl.compiler.kernel_function import CompilationContext
            ctx = CompilationContext.get_current()
            kl = k(X, Y, off)

            def walk():
                n = 0
                for op in ctx.gpu_module_body.operations:
                    if op.operation.name == "gpu.func":
                        op.attributes["rocdl.waves_per_eu"] = ir.IntegerAttr.get(T.i32, 3)
                        n += 1
                print("WALK_FOUND", n)

            if const_expr(variant == "wpe_walk_before"):
                walk()
            kl.launch(grid=(1, 1, 1), block=(threads, 1, 1), stream=stream)
            if const_expr(variant == "wpe_walk_after"):
                walk()
        else:
            k(X, Y, off, value_attrs=kattrs).launch(grid=(1, 1, 1), block=(threads, 1, 1), stream=stream)

    if hints:
        launch = flyc.compile[hints](launch) if False else launch
        launch.compile_hints.update(hints)
    if variant.startswith("regs_"):
        x, y = _io(64 * regs, 64 * 16, dev)
    else:
        x, y = _io(512, 512, dev)
    return launch, (x, y, 0)
