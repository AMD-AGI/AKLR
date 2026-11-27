import importlib.util, os, sys
import torch
_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gemm_desc.py")
_spec = importlib.util.spec_from_file_location("gemm_desc_vgpr_rfl", _p)
_m = importlib.util.module_from_spec(_spec); sys.modules[_spec.name] = _m; _spec.loader.exec_module(_m)
CFG = dict(block_m=256, block_n=256, block_k=64, stages=2, split_k=1, m_waves=2, n_waves=4, k_waves=1, group_m=0,
           k_stagger=0, b_non_temporal=False, bpreshuffle=False, use_half_tile_interleaved=False)


def run(a, b, trans_b=True, bias=None, out_dtype=torch.bfloat16, out=None, **kw):
    cfg = dict(CFG)
    cfg.update(kw.pop("cfg", {}))
    return _m.gemm_a16w16(a.contiguous(), b.contiguous().t(), out=out, user_kwargs=cfg, layout="nt")
