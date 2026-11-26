"""DeepSeek-V4 sparse MLA decode (flash_mla_with_kvcache, dsv4 fp8, padded pages, a window pool and an extra pool,
sinks, LSE) for MI355X in FlyDSL, C4 layers: two kernels by the number of (request, 64-head) groups - few.py up
to 8 groups (latency: every CU on a few requests), many.py above 8 (throughput). Each is correct at any batch; the
split is by speed."""
from . import few, many

FEW_GROUPS = 8


def run(*, q, kv_cache, sparse_indices, sparse_lens, extra_kv_cache, extra_sparse_indices, extra_sparse_lens,
        block_table, cache_seqlens, cu_seqlens_k, causal, head_dim_v, sm_scale, sinks, kv_cache_format, kv_scale,
        return_lse, kv_cache_layout, output, lse):
    """The AKLR entry: see few.run / many.run."""
    impl = few if q.shape[0] * q.shape[2] // 64 <= FEW_GROUPS else many
    return impl.run(q=q, kv_cache=kv_cache, sparse_indices=sparse_indices, sparse_lens=sparse_lens,
                    extra_kv_cache=extra_kv_cache, extra_sparse_indices=extra_sparse_indices,
                    extra_sparse_lens=extra_sparse_lens, block_table=block_table, cache_seqlens=cache_seqlens,
                    cu_seqlens_k=cu_seqlens_k, causal=causal, head_dim_v=512 if head_dim_v is None else head_dim_v,
                    sm_scale=sm_scale, sinks=sinks, kv_cache_format=kv_cache_format, kv_scale=kv_scale,
                    return_lse=return_lse, kv_cache_layout=kv_cache_layout, output=output, lse=lse)
