"""FlyDSL MLA verify on a round-robin DCP shard (mla_decode_fwd_cprr) by decode_large.py: SPLIT gives a batch's even
chunks a row (1: one CTA a whole row), merged inside the launch up to decode_large's MERGEKS chunks a row; a batch it
does not name runs decode_large's planned split."""

from .decode_large import run as _decode_large

SPLIT = {2: 24, 6: 8, 8: 6, 10: 5, 12: 4, 16: 3, 24: 2, 48: 1, 96: 1}


def run(*, q, kv_buffer, kv_indptr, kv_indices, g_kv_indptr, q_scale, kv_scale, cp_world_size, sm_scale, cp_rank, o,
        lse):  # fmt: skip
    """Write the round-robin MLA verify of this request batch into o and lse."""
    _decode_large(q=q, kv_buffer=kv_buffer, kv_indptr=kv_indptr, kv_indices=kv_indices, g_kv_indptr=g_kv_indptr,
                  q_scale=q_scale, kv_scale=kv_scale, sm_scale=sm_scale, cp_rank=cp_rank, cp_world_size=cp_world_size,
                  o=o, lse=lse, split=SPLIT.get(q.shape[0], 0))  # fmt: skip
