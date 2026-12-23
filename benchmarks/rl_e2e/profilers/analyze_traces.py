# SPDX-License-Identifier: MIT
"""The GPU kernels of a Kineto trace (.json / .json.gz), by symbol and category; runners/kineto_window.py's reader."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

GPU_EVENTS = ("kernel", "gpu_memcpy", "gpu_memset", "conc_kernel")

# The first category one of whose words is in the kernel's name. GEMM stands before Logprob: hipBLASLt's `Cijk_` names
# hold words of the later ones.
CATEGORIES = (
    ("Comm (RCCL/A2A/AR)", "rccl nccl allreduce allgather reducescatter alltoall broadcast p2p custom_ar cross_device"),
    ("MoE (GroupedGEMM/Route/Permute)", "moe grouped topk routing permute unpermute sort_chunk expert"),
    ("GDN / LinearAttn (FLA/Conv1d)", "gdn delta causal_conv conv1d fla chunk_bwd chunk_fwd fused_recurrent l2norm "
                                      "solve_tril wy_repr recompute_w_u fused_qkv_split fused_qkvzba"),
    ("Full Attention (FA/Paged/CK)", "flash fmha paged_attn decode_attn extend_attn attention mha aiter_pa"),
    ("Norm / RoPE / Activation", "rmsnorm rms_norm layernorm layer_norm rotary rope silu swiglu act_and_mul fused_add "
                                 "fused_gate_sigmoid mul_sigmoid"),
    ("Optimizer / GradClip", "adam multi_tensor clip_grad"),
    ("Dense GEMM (hipBLASLt/CK)", "cijk_ gemm hipblas rocblas skinny matmul bmm splitk wgrad dgrad"),
    ("Logprob / Softmax / Loss", "softmax cross_entropy nll_loss logprob vocab_parallel lm_head"),
    ("Memory / Copy / Layout", "memcpy memset copy cat slice index gather scatter transpose"),
)  # fmt: skip


def classify_kernel(name: str) -> str:
    lower = name.lower()
    return next(
        (category for category, words in CATEGORIES if any(word in lower for word in words.split())),
        "Elementwise / Other",
    )


def gpu_kernels(path: Path) -> tuple[dict[str, tuple[int, float]], float]:
    """({symbol: (calls, microseconds)}, the microseconds from the first kernel's start to the last one's end)."""
    with gzip.open(path, "rt") if path.suffix == ".gz" else open(path) as trace:
        data = json.load(trace)
    kernels: dict[str, tuple[int, float]] = {}
    first, last = float("inf"), 0.0
    for event in data["traceEvents"]:
        duration = float(event.get("dur", 0.0))
        if event.get("ph") != "X" or str(event.get("cat", "")).lower() not in GPU_EVENTS or duration <= 0:
            continue
        start = float(event["ts"])
        first, last = min(first, start), max(last, start + duration)
        calls, spent = kernels.get(event["name"], (0, 0.0))
        kernels[event["name"]] = (calls + 1, spent + duration)
    return kernels, max(last - first, 0.0)
