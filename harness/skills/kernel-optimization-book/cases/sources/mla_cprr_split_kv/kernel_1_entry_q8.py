"""FlyDSL MLA verify on a round-robin DCP shard (mla_decode_fwd_cprr), eight queries a request, by decode_large.py:
every batch runs its planned split (chunks merged inside the launch up to decode_large's MERGEKS a row)."""

from .decode_large import run as _decode_large


def run(*, q, kv_buffer, kv_indptr, kv_indices, g_kv_indptr, q_scale, kv_scale, cp_world_size, sm_scale, cp_rank, o,
        lse):  # fmt: skip
    """Write the round-robin MLA verify of this request batch into o and lse."""
    _decode_large(q=q, kv_buffer=kv_buffer, kv_indptr=kv_indptr, kv_indices=kv_indices, g_kv_indptr=g_kv_indptr,
                  q_scale=q_scale, kv_scale=kv_scale, sm_scale=sm_scale, cp_rank=cp_rank, cp_world_size=cp_world_size,
                  o=o, lse=lse, split=0)  # fmt: skip
