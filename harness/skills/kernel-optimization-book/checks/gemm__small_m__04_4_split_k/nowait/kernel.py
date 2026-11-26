"""aiter's FlyDSL A16W16 'ft' kernel with its split-K protocol removed (timing only at split_k > 1)."""
from .gemm_a16w16_nowait import gemm_a16w16


def hgemm_nowait(block_m, block_n, block_k, split_k, m_waves, n_waves, k_waves=1, stages=2):
    kwargs = {"block_m": block_m, "block_n": block_n, "block_k": block_k, "stages": stages, "split_k": split_k,
              "m_waves": m_waves, "n_waves": n_waves, "k_waves": k_waves, "group_m": 0, "k_stagger": 0,
              "b_non_temporal": False, "bpreshuffle": False, "use_half_tile_interleaved": False}

    def run(*, a, b, trans_b=True, bias=None, out_dtype=None, out=None):
        import torch
        return gemm_a16w16(a, b.t(), out=out, bias=None, user_kwargs=kwargs,
                           stream=torch.cuda.current_stream(a.device), layout="nt", out_dtype=None)
    return run


def run(*, a, b, trans_b, bias, out_dtype, out):
    return hgemm_nowait(16, 32, 64, 1, 1, 2)(a=a, b=b, out=out)
