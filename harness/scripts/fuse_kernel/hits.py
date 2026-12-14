"""`fuse_kernel hits`: the experts a MoE call reads in serving (with --lengths: the keys an attention call reads a
row), from captured calls (`serve_trace.sh --capture`), for a
catalogue floor's `experts_hit` ({rows: experts}): a request's verify tokens share most experts, so uniform routing
reads far more than serving does (Qwen3.8-Flash-Next's MoE at 32 rows: 144.5 us on the contract's inputs, 89.5 on
serving's).

A call that carries its routing (`topk_ids`) is counted from it; one that routes inside the op (a router weight and
the hidden states) by the plain top-k of its router logits, which leaves out a model's bias or group limits (say so
where the model has them). Runs on the CPU.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from . import records

_IDS = ("topk_ids", "topk_idx", "expert_ids", "ids")
_ROUTER = ("router_weight", "gate_weight", "router")
_HIDDEN = ("hidden_states", "hidden", "x", "a", "input")
_TOP_K = ("topk", "top_k", "n_topk")


def distinct_experts(call: dict, top_k: int | None = None) -> tuple[int | None, str]:
    """The experts one call reads, and how it was told."""
    import torch

    for name in _IDS:
        ids = call.get(name)
        if torch.is_tensor(ids) and not ids.is_floating_point():
            return int(torch.unique(ids[ids >= 0]).numel()), name
    router = next((call[n] for n in _ROUTER if torch.is_tensor(call.get(n))), None)
    hidden = next((call[n] for n in _HIDDEN if torch.is_tensor(call.get(n)) and call[n].dim() == 2), None)
    k = top_k or next((int(call[n]) for n in _TOP_K if isinstance(call.get(n), (int, float))), None)
    if router is None or hidden is None or not k:
        return None, "no routing in the call (no ids, or no router weight, hidden states and top-k)"
    if router.shape[-1] != hidden.shape[-1]:
        router = router.transpose(0, 1)
    logits = hidden.float() @ router.float().transpose(0, 1)
    return int(torch.unique(logits.topk(k, dim=-1).indices).numel()), f"top-{k} of the router logits"


_LENGTHS = ("cache_seqlens", "seq_lens", "seqlens", "kv_lens", "context_lens")
_INDPTR = ("kv_indptr", "cu_seqlens_k", "kv_indptr_buf")
_INDICES = ("indices", "topk_indices", "kv_indices_sparse")


def read_lengths(call: dict) -> tuple[float | None, str]:
    """The keys an attention call reads a row, on average, and how it was told: its lengths, its offsets, or the
    valid entries of its sparse indices (a -1 is padding)."""
    import torch

    for name in _INDICES:
        ids = call.get(name)
        if torch.is_tensor(ids) and not ids.is_floating_point() and ids.dim() >= 2:
            valid = (ids >= 0).reshape(ids.shape[0], -1).sum(dim=1).float()
            return float(valid.mean()), f"valid {name}"
    for name in _LENGTHS:
        lens = call.get(name)
        if torch.is_tensor(lens) and lens.dim() == 1 and lens.numel():
            return float(lens.float().mean()), name
    for name in _INDPTR:
        ptr = call.get(name)
        if torch.is_tensor(ptr) and ptr.dim() == 1 and ptr.numel() > 1:
            return float((ptr[1:] - ptr[:-1]).float().mean()), f"{name} offsets"
    return None, "no lengths in the call"


def shared_pages(call: dict, rows: int, index: str, table: str = "") -> tuple[int, int] | None:
    """The pages a framework function's call reads (all, distinct) where a request's rows share them: `index`'s
    ids ([..., rows, k], -1 none) a request's rows at a time (the table's rows are the requests), through `table`
    to its pages where it has one. None where the call lacks them."""
    import torch

    ids, pages = call.get(index), call.get(table) if table else None
    if not torch.is_tensor(ids) or ids.is_floating_point() or ids.dim() < 2 or ids.shape[-2] != rows:
        return None
    requests = pages.shape[0] if torch.is_tensor(pages) and pages.dim() == 2 else rows
    if not requests or rows % requests:
        return None
    per = rows // requests
    every = distinct = 0
    for head in ids.reshape(-1, rows, ids.shape[-1]):
        for r in range(requests):
            mine = head[r * per : (r + 1) * per].reshape(-1)
            mine = mine[mine >= 0]
            every += mine.numel()
            if torch.is_tensor(pages) and pages.dim() == 2:
                mine = pages[r, mine.clamp(max=pages.shape[1] - 1).long()]
            distinct += int(torch.unique(mine).numel())
    return every, distinct


def run_shared(args) -> int:
    """--calls DIR --shared INDEX[,TABLE]: a framework function's captured calls (serve_trace --calls), the pages
    each reads all and distinct, by rows: a kernel a row (or a head) at a time reads all of them, one a request
    the distinct ones (MiniMax-M3.1's sparse decode: a request's 8 verify rows, 16 top-k blocks each, 23-30
    distinct)."""
    import torch

    index, _, table = args.shared.partition(",")
    per_rows: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for path in sorted(Path(args.calls).glob("*.pt")):
        record = torch.load(path, weights_only=False, map_location="cpu")
        rows = record.get("rows")
        found = shared_pages(record.get("args") or {}, int(rows or 0), index, table) if rows else None
        if found and found[1]:
            per_rows[int(rows)].append(found)
    if not per_rows:
        print(f"no captured call has {index}" + (f" and {table}" if table else "") + " at its rows")
        return 1
    ratio = {}
    for rows in sorted(per_rows):
        every = sum(a for a, _ in per_rows[rows])
        distinct = sum(d for _, d in per_rows[rows])
        ratio[str(rows)] = round(every / distinct, 2)
        print(
            f"  {rows:6d} rows: {every / len(per_rows[rows]):8.1f} pages read, {distinct / len(per_rows[rows]):8.1f} "
            f"distinct, {every / distinct:.2f}x ({len(per_rows[rows])} calls)"
        )
    print('  "shared_reads": ' + json.dumps(ratio))
    return 0


def run(args) -> int:
    if getattr(args, "shared", ""):
        if not args.calls:
            print("--shared reads --calls (serve_trace.sh --calls' directory)", file=sys.stderr)
            return 2
        return run_shared(args)
    if not args.inputs:
        print("give --inputs (a capture), or --calls with --shared", file=sys.stderr)
        return 2

    wanted = re.compile(args.contract) if args.contract else None
    per_row: dict[tuple[str, int], list[float]] = defaultdict(list)
    how = set()
    held: dict = {}  # records a later call's shared tensors are in
    for path in sorted(Path(args.inputs).glob("*.pt")):
        record = records.load(path, cache=held)
        if wanted and not wanted.search(record.get("contract", "")):
            continue
        axes = record["axes"]
        row_axis = args.axis or next(iter(axes))
        row = axes.get(row_axis)
        # one contract serves several scenarios (a target's MoE and its draft's): count each apart
        scenario = ", ".join(f"{a}={v}" for a, v in sorted(axes.items()) if a != row_axis)
        count, told = (
            read_lengths(record["call"]) if args.lengths else distinct_experts(record["call"], args.top_k)
        )
        how.add(told)
        if count is not None and isinstance(row, int):
            per_row[(scenario, row)].append(count)
    if not per_row:
        print("no captured call gave its experts: " + "; ".join(sorted(how)))
        return 1
    for scenario in sorted({sc for sc, _ in per_row}):
        rows = {row: c for (sc, row), c in per_row.items() if sc == scenario}
        print(f"{scenario}:")
        for row in sorted(rows):
            counts = rows[row]
            print(
                f"  {row:6d} rows: {sum(counts) / len(counts):8.1f} {'keys a row' if args.lengths else 'experts a call'} "
                f"({len(counts)} calls, {min(counts):.0f}-{max(counts):.0f})"
            )
        hit = {str(row): round(sum(c) / len(c), 1) for row, c in sorted(rows.items())}
        print(('  "keys_read": ' if args.lengths else '  "experts_hit": ') + json.dumps(hit))
    print(
        f"by {', '.join(sorted(how))}; a server's start-up runs dummy batches (its largest row count, odd ones):"
        " take the rows serving runs"
    )
    return 0
