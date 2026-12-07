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
from collections import defaultdict
from pathlib import Path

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


def run(args) -> int:
    import torch

    wanted = re.compile(args.contract) if args.contract else None
    per_row: dict[tuple[str, int], list[float]] = defaultdict(list)
    how = set()
    for path in sorted(Path(args.inputs).glob("*.pt")):
        _import_for_records()
        record = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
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


def _import_for_records() -> None:
    """A captured record pickles the framework's enums (aiter's ActivationType, QuantType): import aiter before
    loading one. In opcheck it comes after AKLR's kernel tracer, which has to load first."""
    try:
        import aiter  # noqa: F401
    except ImportError:
        pass
