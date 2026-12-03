"""FlyDSL MLA verify on a round-robin DCP shard (mla_decode_fwd_cprr): each query reads its local rows at or before its
global position. Up to DIRECT_BATCH requests, decode_small.py plans every query's rows on the device; larger batches
build a table of them by tensor ops and run decode_large.py over each query's heads as two rows of NHEAD."""

import torch

from .decode_small import run as _decode_small

DIRECT_BATCH = 3  # most requests the small-batch decode takes, planning every query's rows on the device
# most rows one large-batch call takes: its kernel serves 24-64 (past that its combine faults), so more rows run as
# even launches of at most this many
LARGE_ROWS = 64


def run(*, q, kv_buffer, kv_indptr, kv_indices, g_kv_indptr, q_scale, kv_scale, cp_world_size, sm_scale, cp_rank, o,
        lse):  # fmt: skip
    """Write the round-robin MLA verify of this request batch into o and lse."""
    batch, qlen, heads, dqk = q.shape
    if batch <= DIRECT_BATCH:
        _decode_small(q=q, kv_buffer=kv_buffer, kv_indptr=kv_indptr, kv_indices=kv_indices, g_kv_indptr=g_kv_indptr,
                      q_scale=q_scale, kv_scale=kv_scale, sm_scale=sm_scale, cp_rank=cp_rank,
                      cp_world_size=cp_world_size, o=o, lse=lse)  # fmt: skip
        return
    # decode_large.py here is the 96-head kernel of the one-query op, which is not in this folder: imported in this
    # branch, not at the top of the file as delivered, so that the small-batch path loads without it
    from .decode_large import NHEAD
    from .decode_large import run as _decode_large

    dev = q.device
    rows = batch * qlen
    local = (kv_indptr[1:] - kv_indptr[:-1]).to(torch.int64)
    glob = (g_kv_indptr[1:] - g_kv_indptr[:-1]).to(torch.int64)
    pos = glob[:, None] - qlen + torch.arange(qlen, device=dev)[None, :] - int(cp_rank)
    seen = torch.div(pos, int(cp_world_size), rounding_mode="floor") + 1
    seen = torch.minimum(seen.clamp_min(0), local[:, None]).reshape(-1)
    # two rows of 96 heads a query: its heads 0-95, then its heads 96-127
    halves = torch.cat([seen, seen])
    indptr = torch.zeros(2 * rows + 1, dtype=torch.int64, device=dev)
    indptr[1:] = halves.cumsum(0)
    # the table's entries are bounded by every query reading all its request's rows, twice
    cap = 2 * qlen * kv_indices.numel()
    p = torch.arange(cap, device=dev)
    row = torch.searchsorted(indptr[1:], p, right=True).clamp_max(2 * rows - 1)
    src = kv_indptr[(row % rows) // qlen].to(torch.int64) + p - indptr[row]
    table = torch.where(p < indptr[-1], kv_indices[src.clamp(0, kv_indices.numel() - 1)], 0).to(torch.int32)
    qf = q.reshape(rows, heads, dqk)
    q2 = torch.zeros(2 * rows, NHEAD, dqk, dtype=q.dtype, device=dev)
    q2[:rows] = qf[:, :NHEAD]
    q2[rows:, : heads - NHEAD] = qf[:, NHEAD:]
    o2 = torch.empty(2 * rows, NHEAD, o.shape[-1], dtype=o.dtype, device=dev)
    lse2 = torch.empty(2 * rows, NHEAD, dtype=torch.float32, device=dev)
    indptr32 = indptr.to(torch.int32)
    total = 2 * rows
    launches = -(-total // LARGE_ROWS)
    bounds = [total * i // launches for i in range(launches + 1)]
    for a, b in zip(bounds, bounds[1:]):
        _decode_large(q=q2[a:b], kv_buffer=kv_buffer, kv_indptr=indptr32[a : b + 1], kv_indices=table,
                      q_scale=q_scale, kv_scale=kv_scale, sm_scale=sm_scale, o=o2[a:b], lse=lse2[a:b])  # fmt: skip
    of, lf = o.view(rows, heads, -1), lse.view(rows, heads)
    of[:, :NHEAD] = o2[:rows]
    of[:, NHEAD:] = o2[rows:, : heads - NHEAD]
    lf[:, :NHEAD] = lse2[:rows]
    lf[:, NHEAD:] = lse2[rows:, : heads - NHEAD]
