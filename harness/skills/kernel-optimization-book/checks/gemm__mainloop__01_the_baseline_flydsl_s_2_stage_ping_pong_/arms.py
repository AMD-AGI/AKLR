"""Two arms of aiter's FlyDSL preshuffle GEMM (fp8, per-row x per-column scales, preshuffled B, bf16 out),
identical but for how A reaches LDS: use_async_copy=1 (global->LDS DMA) or 0 (global->VGPR, then ds_write)."""
import functools
import torch
from aiter.ops.flydsl.gemm_kernels import flydsl_preshuffle_gemm_a8


def make(tile_m, tile_n, tile_k, use_async_copy, lds_stage=2):
    def run(*, a, b, a_scale, b_scale, trans_b, bias, out_dtype, out):
        flydsl_preshuffle_gemm_a8(a, b, a_scale, b_scale, out, tile_m, tile_n, tile_k,
                                  use_async_copy=use_async_copy, lds_stage=lds_stage)
        return out
    return run
