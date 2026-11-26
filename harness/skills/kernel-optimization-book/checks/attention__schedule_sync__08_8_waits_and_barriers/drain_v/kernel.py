"""One sequence of at most 1024 rows on the delivered FlyDSL short-sequence kernel (``short_attn``), its step
barrier as built in this folder: a test arm of the kernel optimization book's schedule_sync §8."""

from .short_attn import launcher as short_attn


def run(*, q, k, v, cu_seqlens_q, qkv_fp8, cu_seqlens_k, sm_scale, output):
    n_q, n_heads = q.shape[0], q.shape[1]
    assert cu_seqlens_k is None and cu_seqlens_q.shape[0] == 2 and n_q <= 1024
    short_attn(n_q, n_heads, q.shape[2], v.shape[2], float(sm_scale))(q, k, v, output)
