"""FlyDSL environment probe. `env_probe.py read`: prints JSON of what FlyDSL reads from the environment it was
started in (env.compile.compile_only / arch, env.debug.dump_ir / dump_dir, get_rocm_arch(), the backend's
detect_target().arch). `env_probe.py compile <dump_dir>`: also builds a one-store kernel (Out[tid] = 1.0, 64
threads), calls it once on a zeroed CUDA tensor, and reports whether the kernel ran (the tensor changed), which
files appeared under <dump_dir> and which gfx targets those files name."""
import json
import os
import re
import sys


def read():
    from flydsl.utils import env
    from flydsl.runtime.device import get_rocm_arch
    from flydsl.compiler.backends.rocm import RocmBackend
    try:
        target = RocmBackend.detect_target().arch
    except Exception as error:  # noqa: BLE001
        target = f"error: {error}"
    import flydsl
    return {"version": flydsl.__version__, "compile_only": env.compile.compile_only, "arch": env.compile.arch,
            "dump_ir": env.debug.dump_ir, "dump_dir": env.debug.dump_dir, "get_rocm_arch": get_rocm_arch(),
            "target": target, "compile_env_vars": {k: o.env_var for k, o in env.compile.options.items()},
            "debug_env_vars": {k: o.env_var for k, o in env.debug.options.items()}}


def compile_and_call(dump_dir):
    import torch
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr.typing import T, full
    from flydsl.expr.numeric import Float32

    @flyc.kernel
    def store_one(Out: fx.Tensor):
        tid = fx.thread_idx.x
        out = fx.rocdl.make_buffer_tensor(Out)
        div = fx.logical_divide(out, fx.make_layout(1, 1))
        atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), 32)
        reg_ty = fx.MemRefType.get(T.f32, fx.LayoutType.get(1, 1), fx.AddressSpace.Register)
        rr = fx.memref_alloca(reg_ty, fx.make_layout(1, 1))
        fx.memref_store_vec(full(1, Float32(1.0), Float32), rr)
        fx.copy_atom_call(atom, rr, fx.slice(div, (None, tid)))

    @flyc.jit
    def launch(Out: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        store_one(Out).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    out = torch.zeros(64, device="cuda")
    error = None
    try:
        launch(out, torch.cuda.current_stream())
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001
        error = f"{type(e).__name__}: {str(e)[:300]}"
    files = []
    targets = set()
    for root, _, names in os.walk(dump_dir):
        for name in names:
            path = os.path.join(root, name)
            files.append(os.path.relpath(path, dump_dir))
            try:
                text = open(path, errors="ignore").read()
            except OSError:
                continue
            targets.update(re.findall(r"gfx9\d\d", text))
    try:
        total = float(out.sum().item())
    except Exception as e:  # noqa: BLE001 - a failed launch poisons the context
        total = None
        error = error or f"{type(e).__name__}: {str(e)[:300]}"
    return {"ran": total == 64.0, "out_sum": total, "error": error,
            "dump_files": len(files), "dump_names": sorted(files)[:12], "dump_targets": sorted(targets)}


if __name__ == "__main__":
    result = read()
    if sys.argv[1] == "compile":
        result.update(compile_and_call(sys.argv[2]))
    print("PROBE " + json.dumps(result))
