"""FlyDSL MLA verify on a round-robin DCP shard (mla_decode_fwd_cprr): one launch of decode_small.py, each 16-head
tile masked to its own query's causal prefix. The table, lengths and outputs are read and written in place: no
tensor op runs around the kernel."""

from .decode_small import CPW, HQ, QL
from .decode_small import run as _decode


def run(*, q, kv_buffer, kv_indptr, kv_indices, g_kv_indptr, q_scale, kv_scale, cp_world_size, sm_scale, cp_rank, o,
        lse):  # fmt: skip
    """Write the round-robin MLA verify of this request batch into o and lse."""
    assert int(cp_world_size) == CPW and q.shape[1] == QL and q.shape[2] == HQ
    _decode(q=q, kv_buffer=kv_buffer, kv_indptr=kv_indptr, kv_indices=kv_indices, g_kv_indptr=g_kv_indptr,
            q_scale=q_scale, kv_scale=kv_scale, sm_scale=sm_scale, cp_rank=cp_rank, o=o, lse=lse)  # fmt: skip
