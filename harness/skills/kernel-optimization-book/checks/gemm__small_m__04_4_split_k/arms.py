"""Arms for the split-K checks: aiter's FlyDSL A16W16 kernel (aiter/ops/flydsl/kernels/gemm_a16w16_gfx950.py,
the 'ft' policy) at a fixed tile, with split_k as the only knob. split_k > 1 is that kernel's own protocol: a
ticket, the first split zeroes C, the others wait for its signal, every split adds its partial with bf16 atomics."""
from aiter.ops.flydsl.gemm_kernels import flydsl_hgemm


def hgemm(block_m, block_n, block_k, split_k, m_waves, n_waves, k_waves=1, stages=2):
    def run(*, a, b, trans_b=True, bias=None, out_dtype=None, out=None):
        return flydsl_hgemm(a, b, out=out, block_m=block_m, block_n=block_n, block_k=block_k, stages=stages,
                            split_k=split_k, m_waves=m_waves, n_waves=n_waves, k_waves=k_waves, policy="ft")
    return run


# The delivered small-M BF16 GEMM at N 2048, K 7168 (the kernel of the page's E114): two builders, used here at
# any N and K. '_compile_skw_av': whole K in one workgroup per TM x 8 tile, W waves split K inside it, partials
# summed in wave order. '_compile_skw_sk': K split S ways across workgroups, each writes a plane and tags its slot
# with the launch; the wave that sees all S tags folds the planes in split order (no wait, no zeroing launch).
SKW_IMPL = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n2048_k7168/2a721151661b6ac1.json"
_SKW = None


def _skw():
    global _SKW
    if _SKW is None:
        import sys
        sys.path.insert(0, "/exp")
        import kbcheck as kb
        _SKW = kb.load_dir(kb.unpack_impl(SKW_IMPL))
    return _SKW


def skw_wholek(n, k, m, W, TM, R):
    import torch
    mod = _skw()
    gemm = mod._compile_skw_av(n, k, W, TM, R)

    def run(*, a, b, trans_b=True, bias=None, out_dtype=None, out=None):
        stream = mod.fx.Stream(torch._C._cuda_getCurrentRawStream(a.device.index))
        mod._run_compiled(gemm, mod.ptr_arg(out), mod.ptr_arg(a), mod.ptr_arg(b), m, stream)
    return run


def skw_split(n, k, m, W, TM, TN, S, R):
    import torch
    mod = _skw()
    gemm = mod._compile_skw_sk(n, k, W, TM, TN, (m + TM - 1) // TM, S, R)
    nbytes = gemm.ws_bytes

    def run(*, a, b, trans_b=True, bias=None, out_dtype=None, out=None):
        ws = torch.empty(nbytes, dtype=torch.uint8, device=a.device)
        stream = mod.fx.Stream(torch._C._cuda_getCurrentRawStream(a.device.index))
        mod._run_compiled(gemm, mod.ptr_arg(out), mod.ptr_arg(a), mod.ptr_arg(b), mod.ptr_arg(ws), m, stream)
    return run
