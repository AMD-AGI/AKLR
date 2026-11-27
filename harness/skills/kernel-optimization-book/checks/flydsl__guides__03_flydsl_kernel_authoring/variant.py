"""One FlyDSL variant of check_1, run in its own process: python3 variant.py <kind> <dump_dir>.
Prints one JSON line: the kernel's output, the exception if any, and the count of scf.for in the first IR dump."""
import glob, importlib.util, json, os, sys, tempfile

LOOPS = {
 "init_pyint": """
        for i, st in range(0, 8, 1, init=[acc0]):
            nv = arith.addi(as_ir_value(st[0]), arith.index_cast(T.i32, as_ir_value(i)))
            results = yield [nv]
        res = results""",
 "init_i32": """
        for i, st in range(fx.Int32(0), n, fx.Int32(1), init=[acc0]):
            nv = arith.addi(as_ir_value(st[0]), arith.index_cast(T.i32, as_ir_value(i)))
            results = yield [nv]
        res = results""",
 "plain_pyint": """
        acc = fx.Int32(0)
        for i in range(8):
            acc = acc + fx.Int32(i)
        res = acc""",
 "plain_i32": """
        acc = fx.Int32(0)
        for i in range(fx.Int32(8)):
            acc = acc + fx.Int32(i)
        res = acc""",
 "plain_i64": """
        acc = fx.Int32(0)
        for i in range(fx.Int64(8)):
            acc = acc + fx.Int32(i)
        res = acc""",
 "constexpr": """
        acc = fx.Int32(0)
        for i in range_constexpr(8):
            acc = acc + fx.Int32(i)
        res = acc""",
}
LOOP_SRC = '''
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import arith, range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

@flyc.kernel(known_block_size=[64, 1, 1])
def k(C: fx.Tensor, A: fx.Tensor, n: fx.Int32):
        Cb = fx.rocdl.make_buffer_tensor(C)
        cr = fx.rocdl.get_buffer_rsrc(fx.get_iter(Cb))
        zero = arith.constant(0, type=T.i32)
        acc0 = arith.constant(0, type=T.i32)
%s
        rocdl.raw_ptr_buffer_store(as_ir_value(res), as_ir_value(cr), zero, zero)

@flyc.jit
def launch(C: fx.Tensor, A: fx.Tensor, n: fx.Int32, stream: fx.Stream):
    k(C, A, n).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)
'''
# Buffer bound: A holds 64 int32 = 0..63; the kernel views its first 16 elements as the tensor, loads element 32
# (past the view) into C[0], loads element 8 (inside) into C[1], and stores 777 to element 40 of A (past the view).
BUFS = {
 "buf_default": "fx.rocdl.make_buffer_tensor(V)",
 "buf_max_size_false": "fx.rocdl.make_buffer_tensor(V, max_size=False)",
 "buf_num_records": "fx.rocdl.make_buffer_tensor(V, num_records_bytes=16 * 4)",
}
BUF_SRC = '''
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import arith, rocdl
from flydsl.expr.typing import T, as_ir_value

@flyc.kernel(known_block_size=[1, 1, 1])
def k(C: fx.Tensor, A: fx.Tensor, n: fx.Int32):
        Cb = fx.rocdl.make_buffer_tensor(C)
        cr = fx.rocdl.get_buffer_rsrc(fx.get_iter(Cb))
        V = fx.Tensor(fx.make_view(fx.get_iter(A), fx.make_layout((16,), (1,))))
        Ab = %s
        ar = fx.rocdl.get_buffer_rsrc(fx.get_iter(Ab))
        zero = arith.constant(0, type=T.i32)
        past = rocdl.raw_ptr_buffer_load(T.i32, as_ir_value(ar), as_ir_value(fx.Int32(32 * 4)), zero)
        inside = rocdl.raw_ptr_buffer_load(T.i32, as_ir_value(ar), as_ir_value(fx.Int32(8 * 4)), zero)
        rocdl.raw_ptr_buffer_store(past, as_ir_value(cr), zero, zero)
        rocdl.raw_ptr_buffer_store(inside, as_ir_value(cr), as_ir_value(fx.Int32(4)), zero)
        rocdl.raw_ptr_buffer_store(as_ir_value(fx.Int32(777)), as_ir_value(ar), as_ir_value(fx.Int32(40 * 4)), zero)

@flyc.jit
def launch(C: fx.Tensor, A: fx.Tensor, n: fx.Int32, stream: fx.Stream):
    k(C, A, n).launch(grid=(1, 1, 1), block=(1, 1, 1), stream=stream)
'''


def main():
    kind, dump = sys.argv[1], sys.argv[2]
    import torch
    src = LOOP_SRC % LOOPS[kind] if kind in LOOPS else BUF_SRC % BUFS[kind]
    path = os.path.join(tempfile.mkdtemp(), f"k_{kind}.py")
    with open(path, "w") as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location(f"k_{kind}", path)
    module = importlib.util.module_from_spec(spec)
    C = torch.full((4,), -1, dtype=torch.int32, device="cuda")
    A = torch.arange(64, dtype=torch.int32, device="cuda")
    out = {"kind": kind}
    try:
        spec.loader.exec_module(module)
        module.launch(C, A, 8, torch.cuda.current_stream())
        torch.cuda.synchronize()
        out.update(c=C.tolist(), a40=A[40].item())
    except Exception as e:  # noqa: BLE001 - the error is the reading
        out.update(error=type(e).__name__, message=str(e)[:300])
    first = sorted(glob.glob(os.path.join(dump, "*", "00_origin.mlir")))
    if first:
        text = open(first[0]).read()
        out["scf_for"] = text.count("scf.for")
        out["iter_args"] = text.count("iter_args")
        llvm = sorted(glob.glob(os.path.join(dump, "*", "21_llvm_ir.ll")))
        if llvm:
            out["num_records_in_ir"] = [w for w in ("4294967295", "-1", " 64,") if w in open(llvm[0]).read()]
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
