"""aiter's 8-wave fp8 GEMM (per-row x per-column scales, B in shuffle_weight (16, 16) layout) behind AKLR's
gemm_a8w8 call, with the main-loop knobs of ``gemm8w_knobs`` (``make_run``). ``run`` is aiter's kernel as shipped at
a 256x256 tile."""

import functools

import torch

import flydsl.expr as fx

from .aiter_flydsl import run_compiled
from .gemm8w_knobs import compile_fp8_gemm_8w


@functools.cache
def _exe(K, block_m, block_n, waves_per_eu, xcd_swizzle, set_prio, drain, cut):
    return compile_fp8_gemm_8w(K=K, BLOCK_M=block_m, BLOCK_N=block_n, b_preshuffled=True, waves_per_eu=waves_per_eu,
                               xcd_swizzle=xcd_swizzle, set_prio=set_prio, drain=drain, cut=cut)


def make_run(block_m=256, block_n=256, waves_per_eu=2, xcd_swizzle=0, set_prio=True, drain=None, cut=None):
    def run(*, a, b, a_scale, b_scale, trans_b, bias, out_dtype, out):
        assert trans_b and bias is None
        exe = _exe(a.shape[1], block_m, block_n, waves_per_eu, xcd_swizzle, set_prio, drain, cut)
        run_compiled(exe, a.view(torch.int8).view(-1), b.view(torch.int8).view(-1), out.view(-1),
                     a_scale.reshape(-1), b_scale.reshape(-1), a.shape[0], b.shape[0],
                     fx.Stream(torch.cuda.current_stream()))
        return out

    return run


run = make_run()
