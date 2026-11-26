"""aiter's FlyDSL gfx950 fp8 causal flash-attention forward (aiter/ops/flydsl/kernels/flash_attn_func_fp8_gfx950.py
and fmha_gfx950/, copied with relative imports) on the mla_prefill_varlen contract: one sequence, q/k/v rounded
to float8_e4m3fn with unit descales (the contract allows fp8), dense batch 1, no KV split. The grid is
(heads, q-blocks, batch); the variant of this folder is stated in fmha_gfx950/pipeline.py ("check variant") or
is aiter's as shipped (q-block index reversed under causal: longest first).
"""

import torch

from .flash_attn_func_fp8_gfx950 import flydsl_flash_attn_fp8_func

_ONE = {}


def run(*, q, k, v, cu_seqlens_q, qkv_fp8, cu_seqlens_k, sm_scale, output):
    f8 = torch.float8_e4m3fn
    one = _ONE.get(q.device)
    if one is None:
        one = _ONE[q.device] = torch.ones(1, dtype=torch.float32, device=q.device)
    qf, kf, vf = (x.to(f8).unsqueeze(0) for x in (q, k, v))
    flydsl_flash_attn_fp8_func(
        qf, kf, vf, softmax_scale=float(sm_scale), causal=True, num_kv_splits=1,
        q_descale=one, k_descale=one, v_descale=one, out=output.unsqueeze(0),
    )  # fmt: skip
