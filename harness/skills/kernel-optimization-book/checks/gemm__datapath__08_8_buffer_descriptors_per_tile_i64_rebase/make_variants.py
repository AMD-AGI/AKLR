"""Writes variants/<mode>/ : a copy of aiter's gfx950 FlyDSL bf16 GEMM (gemm_a16w16_gfx950.py) whose A and B
buffer descriptors get an explicit num_records (0xFFFFFFFF bytes, the value max_size=True sets) built three ways:
  sgpr     : a compile-time constant (uniform, lands in SGPRs; same as the delivered kernel)
  vgpr     : constant + a zero from `v_mov_b32 $0, 0` (inline asm result: divergent to the analysis -> VGPR descriptor)
  vgpr_rfl : the same divergent value pinned with readfirstlane (the book's fix)
Only the descriptor construction differs. Run once; the folders are kept beside the check."""
from pathlib import Path
import aiter.ops.flydsl.kernels.gemm_a16w16_gfx950 as m

HERE = Path(__file__).parent
src = Path(m.__file__).read_text()
src = src.replace("from .", "from aiter.ops.flydsl.kernels.")
OLD_A = "    a_buf = fx.rocdl.make_buffer_tensor(a, max_size=True)\n    b_buf = fx.rocdl.make_buffer_tensor(b, max_size=True)\n"
assert src.count(OLD_A) == 2
NEW_A = "    a_buf = _desc(a)\n    b_buf = _desc(b)\n"
src = src.replace(OLD_A, NEW_A)
HELPER = '''
from flydsl._mlir.dialects import llvm as _llvm
DESC_MODE = "{mode}"


def _desc(t):
    nrec = fx.Int64(0xFFFFFFFF)
    if const_expr(DESC_MODE != "sgpr"):
        zero = fx.Int32(_llvm.InlineAsmOp(ir.IntegerType.get_signless(32), [], "v_mov_b32 $0, 0", "=v",
                                          has_side_effects=True).result)
        nrec = nrec + fx.Int64(zero)
    if const_expr(DESC_MODE == "vgpr_rfl"):
        nrec = fx.Int64(rocdl.readfirstlane(fx.Int64.ir_type, nrec))
    return fx.rocdl.make_buffer_tensor(t, max_size=False, num_records_bytes=nrec)

'''
anchor = "GEMM_A16W16_DTYPE_FP32 = 1\n"
KERNEL = '''import importlib.util, os, sys
import torch
_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gemm_desc.py")
_spec = importlib.util.spec_from_file_location("gemm_desc_{mode}", _p)
_m = importlib.util.module_from_spec(_spec); sys.modules[_spec.name] = _m; _spec.loader.exec_module(_m)
CFG = dict(block_m=256, block_n=256, block_k=64, stages=2, split_k=1, m_waves=2, n_waves=4, k_waves=1, group_m=0,
           k_stagger=0, b_non_temporal=False, bpreshuffle=False, use_half_tile_interleaved=False)


def run(a, b, trans_b=True, bias=None, out_dtype=torch.bfloat16, out=None, **kw):
    cfg = dict(CFG)
    cfg.update(kw.pop("cfg", {{}}))
    return _m.gemm_a16w16(a.contiguous(), b.contiguous().t(), out=out, user_kwargs=cfg, layout="nt")
'''
for mode in ("sgpr", "vgpr", "vgpr_rfl"):
    d = HERE / "variants" / mode
    d.mkdir(parents=True, exist_ok=True)
    (d / "gemm_desc.py").write_text(src.replace(anchor, anchor + HELPER.format(mode=mode), 1))
    (d / "kernel.py").write_text(KERNEL.format(mode=mode))
