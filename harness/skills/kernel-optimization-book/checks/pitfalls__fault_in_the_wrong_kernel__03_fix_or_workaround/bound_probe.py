"""Before/after probe of a buffer-descriptor bound, as line 69 of pitfalls/fault_in_the_wrong_kernel.md asks for.

One wave stores through aiter's vendored buffer_ops descriptor into the first `n` int32 of a larger allocation of
zeros. Descriptor arms:
  unbounded     : create_buffer_resource(t, max_size=False)              (falls back to 0xFFFFFFFF, S3)
  bounded_const : create_buffer_resource(t, num_records_bytes=n*4)       (the fix, a trace-time constant)
  bounded_rt    : create_buffer_resource(t, num_records_bytes=nbytes)    (the fix, a runtime kernel argument)
Store patterns:
  past_end   : lanes 0..5 store scalar lane+1000 at element n+lane                 (6 OOB words)
  straddle   : lane 0 stores a 4 x i32 vector (1000..1003) at element n-2         (2 words in, 2 out)
  far        : lanes 0..5 store at element n + FAR + lane                         (6 OOB words, far)
  inbounds   : lanes 0..5 store at element n-6+lane                               (6 words in, the lookalike)
  sentinel   : (arms wheel_max = fx.rocdl.make_buffer_tensor(t) default max_size=True, wheel_bounded = the same with
               max_size=False) lanes 0..5 ptr_store at element 0x7FFFFFFF, the sorter's drop-this-store idiom;
               the allocation reaches past 8 GiB so a store landing at that element is visible.
  masked     : lanes 0..5 call buffer_store(..., mask=False) at element lane: aiter puts the offset at
               0x7FFFFFFF bytes; the allocation reaches past 2 GiB so a landed store is visible there."""
import torch
import flydsl.compiler as flyc
import flydsl.expr as fx

from aiter.ops.flydsl.kernels import buffer_ops

FAR = 1 << 20
_CACHE = {}


def _descriptor(arm, out, n, nbytes):
    if arm.startswith("wheel"):
        return None
    if arm == "unbounded":
        return buffer_ops.create_buffer_resource(out, max_size=False)
    if arm == "bounded_const":
        return buffer_ops.create_buffer_resource(out, max_size=False, num_records_bytes=n * 4)
    return buffer_ops.create_buffer_resource(out, max_size=False, num_records_bytes=nbytes)


def build(arm, pattern, n):
    key = (arm, pattern, n)
    if key in _CACHE:
        return _CACHE[key]

    @flyc.kernel(name=f"bound_probe_{arm}_{pattern}_{n}")
    def probe_kernel(out: fx.Tensor, nbytes: fx.Int32):
        lane = fx.Int32(fx.thread_idx.x)
        rsrc = _descriptor(arm, out, n, nbytes)
        if pattern == "sentinel":
            # the baseline sorter's idiom (moe_sorting_kernel.py _buf_iter/_gst): element index 0x7FFFFFFF
            if lane < fx.Int32(6):
                it = fx.get_iter(fx.rocdl.make_buffer_tensor(out, max_size=(arm == "wheel_max")))
                fx.ptr_store(lane + fx.Int32(1000), it + fx.Int64(fx.Int32(0x7FFFFFFF)))
        elif pattern == "straddle":
            if lane == fx.Int32(0):
                vec = fx.Vector.from_elements([fx.Int32(1000 + i) for i in range(4)])
                buffer_ops.buffer_store(vec, rsrc, fx.Int32(n - 2))
        elif lane < fx.Int32(6):
            val = lane + fx.Int32(1000)
            if pattern == "masked":
                buffer_ops.buffer_store(val, rsrc, lane, mask=(lane < fx.Int32(0)))
            else:
                start = {"past_end": n, "far": n + FAR, "inbounds": n - 6}[pattern]
                buffer_ops.buffer_store(val, rsrc, lane + fx.Int32(start))

    @flyc.jit
    def launch(out: fx.Tensor, nbytes: fx.Int32, stream: fx.Stream = fx.Stream(None)):  # noqa: B008
        probe_kernel(out, nbytes).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    _CACHE[key] = launch
    return launch


def probe(arm, pattern, n=1024):
    """Returns {'in': words of the view written, 'out': words past the view written, 'elsewhere': other nonzeros}."""
    total = n + FAR + 4096
    if pattern == "masked":
        total = (1 << 29) + 4096          # 2 GiB + 16 KiB of int32
    if pattern == "sentinel":
        total = (1 << 31) + 4096          # 8 GiB + 16 KiB: element 0x7FFFFFFF is inside
    base = torch.zeros(total, dtype=torch.int32, device="cuda")
    build(arm, pattern, n)(base[:n], n * 4)
    torch.cuda.synchronize()
    nz = torch.nonzero(base).flatten().cpu().tolist()
    vals = base[nz].cpu().tolist() if nz else []
    inside = sum(1 for i in nz if i < n)
    outside = len(nz) - inside
    where = sorted(set(nz))[:8]
    del base
    return {"in": inside, "out": outside, "where": where, "vals": vals[:8]}


if __name__ == "__main__":
    for arm in ("unbounded", "bounded_const", "bounded_rt"):
        for pattern in ("past_end", "straddle", "far", "inbounds", "masked"):
            print(arm, pattern, probe(arm, pattern))
    for arm in ("wheel_max", "wheel_bounded"):
        print(arm, "sentinel", probe(arm, "sentinel"))
