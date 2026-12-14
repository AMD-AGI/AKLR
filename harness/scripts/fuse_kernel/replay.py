"""Replay a framework function's captured calls (capture/fk_calls.py, `serve_trace.sh --calls`) on one GPU and time
them: what a library kernel the framework calls takes on serving's own inputs, and, for a kernel that gathers
rows of a pool by an index stream (a sparse attention's top-k tokens, a paged cache), how many bytes it reads and
at what rate.

A tensor the capture kept is put back as it was; one it described (a KV pool, a weight: too large to keep) is drawn
at its shape, dtype and strides (random bytes: a pool's values do not change which rows a gather reads). Each call
is timed after the L2 and the MALL are flushed (a 1 GiB write), as serving reads a layer's pool once a step, cold;
--warm skips the flush. `--gather INDEX:POOL` pairs an index argument with the pool it indexes: a pool's slots are
all its dims but the last (a [blocks, block, bytes] cache: blocks x block slots of `bytes`), its negative indices
are padding; the report gives the slots read (all, and distinct: rows of one request read the same tokens again)
and the rates over the time, against the card's ceiling (gaps.HBM_READ). `--same-rows INDEX:L` times each call again
with each request's L rows reading its first row's entries of INDEX ([..., rows, k]): a request's rows then share
the most pages, a row's work as served. A kernel no faster so does not wait on its rows' re-reads, and a
skeleton reading each page once for them cannot gain (MiniMax-M3.1's sparse decode, 24.6 distinct blocks a request
cut to 16: 1.00-1.03x at 8 to 384 rows; its shared-read skeleton lost at every level).
"""

from __future__ import annotations

import importlib
import statistics
from pathlib import Path

from . import gaps

FLUSH_BYTES = 1 << 30


def resolve(dotted: str):
    """`module:qualified.name` to the callable, a static or class method as the class gives it."""
    module, _, qualified = dotted.partition(":")
    target = importlib.import_module(module)
    for part in qualified.split("."):
        target = getattr(target, part)
    return target


def _drawn(spec: dict, device: str):
    """A tensor like the one described: its shape and strides over storage of its own, random bytes in it (normal
    values for a wide float, which random bytes would make NaN). A view of a larger allocation (a layer's KV pool in a
    cache of every layer: strides that span 10x its own bytes) is drawn contiguous: a gather reads the same rows."""
    import torch

    dtype = getattr(torch, spec["dtype"])
    shape, stride = tuple(spec["shape"]), tuple(spec.get("stride") or ())
    numel = 1
    for d in shape:
        numel *= d
    extent = 1 + sum((d - 1) * s for d, s in zip(shape, stride)) if stride and all(shape) else numel
    if stride and extent <= 2 * numel:
        base = torch.empty(extent, dtype=dtype, device=device)
        tensor = base.as_strided(shape, stride)
    else:
        base = tensor = torch.empty(shape, dtype=dtype, device=device)
    if dtype.is_floating_point and base.element_size() >= 2:
        base.normal_()
    else:
        base.view(torch.uint8).random_(0, 256)
    return tensor


def rebuild(value, device: str, drawn: dict | None = None):
    """A captured argument on `device`: a kept tensor as it was, a described one drawn (once a shape, with `drawn`:
    every call of a layer reads the same pool, and drawing a 10 GB pool a call outlasted the run)."""
    import torch

    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict) and "shape" in value and "dtype" in value:
        if drawn is None:
            return _drawn(value, device)
        key = (tuple(value["shape"]), value["dtype"], tuple(value.get("stride") or ()))
        if key not in drawn:
            drawn[key] = _drawn(value, device)
        return drawn[key]
    if isinstance(value, (tuple, list)):
        return type(value)(rebuild(v, device, drawn) for v in value)
    return value


def gathered(args: dict, pairs: list[tuple[str, str]]) -> tuple[float, float]:
    """(all, distinct) bytes the index arguments read of their pools."""
    total = distinct = 0.0
    for index, pool in pairs:
        ids, buf = args.get(index), args.get(pool)
        if ids is None or buf is None:
            continue
        slots = 1
        for d in buf.shape[:-1]:
            slots *= int(d)
        slot_bytes = buf.numel() * buf.element_size() / max(slots, 1)
        valid = ids[ids >= 0]
        total += valid.numel() * slot_bytes
        distinct += valid.unique().numel() * slot_bytes
    return total, distinct


def same_rows(args: dict, index: str, rows: int, per: int) -> dict:
    """`args` with each request's `per` rows reading its first row's entries of `index` ([..., rows, k], a row's
    entries the last dim), the others as served."""
    ids = args[index].clone()
    view = ids[..., :rows, :].unflatten(-2, (rows // per, per))
    view.copy_(view[..., :1, :].expand_as(view).clone())
    return {**args, index: ids}


def time_call(function, args: dict, iters: int, warm: bool) -> float:
    """Median microseconds of `iters` calls, each after the caches are flushed unless `warm`."""
    import torch

    flush = None if warm else torch.empty(FLUSH_BYTES, dtype=torch.uint8, device="cuda")
    function(**args)  # a first call builds and caches what it compiles
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        if flush is not None:
            flush.fill_(1)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        function(**args)
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1e3)
    return statistics.median(times)


def run(
    directory: Path, dotted: str | None, rows: set[int] | None, pairs, iters: int, warm: bool, same=None
) -> list[dict]:
    import torch

    out, drawn = [], {}
    for path in sorted(Path(directory).glob("*.pt")):
        record = torch.load(path, weights_only=False)
        if rows and record.get("rows") not in rows:
            continue
        function = resolve(dotted or record["function"])
        args = {k: rebuild(v, "cuda", drawn) for k, v in record["args"].items()}
        us = time_call(function, args, iters, warm)
        total, distinct = gathered(args, pairs)
        out.append(
            {"file": path.name, "rows": record.get("rows"), "us": us, "bytes": total, "distinct": distinct}
        )
        if same and record.get("rows") and record["rows"] % same[1] == 0:
            out[-1]["same_us"] = time_call(
                function, same_rows(args, same[0], record["rows"], same[1]), iters, warm
            )
        print(f"{path.name}: {record.get('rows')} rows, {us:.1f} us", flush=True)
        del args
    return out


def render(results: list[dict], warm: bool) -> str:
    lines = [
        f"captured calls replayed {'warm' if warm else 'cold (L2 and MALL flushed before each)'}: median us, the bytes the "
        f"gathers read (all; distinct) and their rates against the ceiling ({gaps.HBM_READ / 1e12:.1f} TB/s)",
        "  rows      us   all MB  distinct MB   all TB/s  distinct TB/s  distinct floor us",
    ]
    by_rows: dict = {}
    for r in results:
        by_rows.setdefault(r["rows"], []).append(r)
    for rows in sorted(by_rows, key=lambda r: (r is None, r)):
        for r in by_rows[rows]:
            seconds = r["us"] * 1e-6 or float("inf")
            lines.append(
                f"  {rows!s:>5s} {r['us']:7.1f} {r['bytes'] / 1e6:8.1f} {r['distinct'] / 1e6:12.1f} "
                f"{r['bytes'] / seconds / 1e12:10.2f} {r['distinct'] / seconds / 1e12:14.2f} "
                f"{r['distinct'] / gaps.HBM_READ * 1e6:18.1f}"
            )
        mid = statistics.median(r["us"] for r in by_rows[rows])
        lines.append(f"  {rows!s:>5s} median {mid:.1f} us over {len(by_rows[rows])} calls")
        same = [r["same_us"] for r in by_rows[rows] if "same_us" in r]
        if same:
            lines.append(
                f"  {rows!s:>5s} a request's rows on its first row's entries: median {statistics.median(same):.1f} us, "
                f"served {mid / statistics.median(same):.2f}x it"
            )
    return "\n".join(lines)
