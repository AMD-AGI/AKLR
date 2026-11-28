"""Vector-add FlyDSL launchers with 5, 8 and 16 arguments (the kernel is the same; extra arguments are ignored)."""
import flydsl.compiler as flyc
import flydsl.expr as fx


@flyc.kernel
def vadd_kernel(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, N: fx.Constexpr):
    index = fx.block_idx.x * 256 + fx.thread_idx.x
    if index < N:
        a = fx.logical_divide(A, fx.make_layout(1, 1))
        b = fx.logical_divide(B, fx.make_layout(1, 1))
        c = fx.logical_divide(C, fx.make_layout(1, 1))
        copy = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
        ra = fx.make_rmem_tensor(1, fx.Float32)
        rb = fx.make_rmem_tensor(1, fx.Float32)
        rc = fx.make_rmem_tensor(1, fx.Float32)
        fx.copy_atom_call(copy, fx.slice(a, (None, index)), ra)
        fx.copy_atom_call(copy, fx.slice(b, (None, index)), rb)
        rc.store(ra.load() + rb.load())
        fx.copy_atom_call(copy, rc, fx.slice(c, (None, index)))


@flyc.jit
def launch5(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, N: fx.Constexpr, stream: fx.Stream):
    vadd_kernel(A, B, C, N).launch(grid=((N + 255) // 256, 1, 1), block=(256, 1, 1), stream=stream)


@flyc.jit
def launch8(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, N: fx.Constexpr, X: fx.Constexpr, Y: fx.Constexpr,
            Z: fx.Int32, stream: fx.Stream):
    vadd_kernel(A, B, C, N).launch(grid=((N + 255) // 256, 1, 1), block=(256, 1, 1), stream=stream)


@flyc.jit
def launch16(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, N: fx.Constexpr, X: fx.Constexpr, Y: fx.Constexpr,
             s0: fx.Int32, s1: fx.Int32, s2: fx.Int32, s3: fx.Int32, s4: fx.Int32, s5: fx.Int32, s6: fx.Int32,
             s7: fx.Int32, stream: fx.Stream):
    vadd_kernel(A, B, C, N).launch(grid=((N + 255) // 256, 1, 1), block=(256, 1, 1), stream=stream)
