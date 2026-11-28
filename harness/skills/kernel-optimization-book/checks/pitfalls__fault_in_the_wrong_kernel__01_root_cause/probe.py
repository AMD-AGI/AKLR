"""Out-of-bounds int32 stores through buffer descriptors built three ways, on static and dynamic, 1-D and 2-D
fx.Tensor arguments. The kernel argument is a view of the first `n` elements of a larger int32 allocation; every
lane of one wave stores its lane id + 1000 at element n + lane (past the view's end, inside the allocation), for
lanes < OOB. After the call the tail of the allocation is read back: a store that landed shows up there.

Arms:
  aiter_maxsize_false : aiter's vendored buffer_ops.create_buffer_resource(t, max_size=False)   (S3)
  aiter_nrb           : the same helper with num_records_bytes = n * 4 (the documented fix)
  wheel_mbt_false     : the wheel's fx.rocdl.make_buffer_tensor(t, max_size=False) + ptr_store  (S2)
  wheel_mbt_true      : the wheel's make_buffer_tensor(t) default (max_size=True)
At trace time the probe records the num_records operand given to make_buffer_rsrc and what ir.MemRefType says of
the argument's type."""
import warnings

import torch
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels import buffer_ops

OOB = 6          # out-of-bounds stores per call (lanes 0..5)
TRACE = {}       # arm -> {"num_records": str, "memref_cast": str}


def _num_records_spy(arm):
    real = fx.rocdl.make_buffer_rsrc

    def spy(rsrc_type, base, stride, num_records, flags, *a, **k):
        TRACE.setdefault(arm, {})["num_records"] = str(getattr(num_records, "owner", num_records))[:200]
        return real(rsrc_type, base, stride, num_records, flags, *a, **k)
    return real, spy


def build(arm, n, tag=""):
    @flyc.kernel(name=f"oob_probe_{arm}_{n}_{tag}")
    def probe_kernel(out: fx.Tensor):
        tid = fx.thread_idx.x
        lane = fx.Int32(tid)
        raw = buffer_ops._unwrap_value(out) if hasattr(buffer_ops, "_unwrap_value") else out
        try:
            ir.MemRefType(raw.type)
            TRACE.setdefault(arm, {})["memref_cast"] = "ok"
        except Exception as e:  # noqa: BLE001
            TRACE.setdefault(arm, {})["memref_cast"] = f"{type(e).__name__}: {e}"[:160]
        TRACE.setdefault(arm, {})["type"] = str(raw.type)[:200]
        if lane < fx.Int32(OOB):
            # the control arm stores into the last OOB elements of the view instead: in bounds, must land
            idx = lane + fx.Int32(n - OOB if arm == "aiter_nrb_inbounds" else n)
            val = lane + fx.Int32(1000)
            if arm.startswith("aiter"):
                nrb = n * 4 if arm.startswith("aiter_nrb") else None
                rsrc = buffer_ops.create_buffer_resource(out, max_size=False, num_records_bytes=nrb)
                buffer_ops.buffer_store(val, rsrc, idx)
            else:
                bt = fx.rocdl.make_buffer_tensor(out, max_size=(arm == "wheel_mbt_true"))
                it = fx.get_iter(bt)
                fx.ptr_store(val, it + fx.Int64(idx))

    @flyc.jit
    def launch(out: fx.Tensor, stream: fx.Stream = fx.Stream(None)):  # noqa: B008
        probe_kernel(out).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    return launch


def probe(arm, n, rows=1, mode="torch"):
    """Returns (landed stores, warnings raised, trace) for one call."""
    total = n + 4096
    base = torch.zeros(total, dtype=torch.int32, device="cuda")
    view = base[:n] if rows == 1 else base[:n].view(rows, n // rows)
    arg = view
    if mode == "static":       # flyc.from_dlpack: shape and strides baked into the type
        arg = flyc.from_dlpack(view.detach())
    elif mode == "dynamic":    # layout-dynamic, as aiter's GEMMs pass their operands
        arg = flyc.from_dlpack(view.detach()).mark_layout_dynamic(leading_dim=view.dim() - 1)
    launch = build(arm, n, f"{rows}_{mode}")
    TRACE.pop(arm, None)
    real, spy = _num_records_spy(arm)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fx.rocdl.make_buffer_rsrc = spy
        try:
            launch(arg)
        finally:
            fx.rocdl.make_buffer_rsrc = real
        torch.cuda.synchronize()
    start = n - OOB if arm == "aiter_nrb_inbounds" else n
    tail = base[start:start + OOB].cpu().tolist()
    landed = sum(1 for i, v in enumerate(tail) if v == 1000 + i)
    inside = int((base[:start] != 0).sum().item()) + int((base[start + OOB:] != 0).sum().item())
    return landed, inside, [str(w.message)[:120] for w in caught], dict(TRACE.get(arm, {}))


if __name__ == "__main__":
    for arm in ("aiter_maxsize_false", "aiter_nrb", "wheel_mbt_false", "wheel_mbt_true"):
        for rows in (1, 2):
            for mode in ("torch", "static", "dynamic"):
                print(arm, rows, mode, probe(arm, 1024, rows, mode))
