# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1-Flash's DSpark step glue on SGLang's own forward too.

The DeepSeek-V4.1 monokernel's glue (this package: the steps' attention metadata in one launch, the committed KV
into the draft stages, the fused greedy accept tail, the prefill indexer kernels compiled once) wraps functions
SGLang's own forward calls just the same: each piece keeps SGLang's code where its first eager call disagrees, but
``inject``, which routes SGLang's store to the monokernel's ``deepseek_v41_draft_inject`` where AKLR serves the call.
The spec installs it under ``--enable-amd-monokernel``; this step installs it, once a process, when SGLang builds
DeepSeek-V4.1-Flash, so the verify logits step (``dspark_verify_logits``) also takes the server's verify graphs.
``SGLANG_AMD_MONO_DSV41_GLUE=0`` keeps all of SGLang's code, and each piece has a switch of its own (its ``ENV``).

The sampled draft's Markov block (``draft_sampler``: its kernels ``markov``, their peer memory ``peer`` and the
extension build ``hip_ext``) is here too; only the monokernel draft's spec installs it.

It also turns on SGLang's own DSpark host-path folds for DeepSeek-V4.1 (``SGLANG_KNOBS``), which SGLang keeps off
by default; a value the server sets stays. The same way it keeps the dense layers' fp8 weights in aiter's (16, 16)
shuffle for aiter's preshuffled MXFP8 GEMM (``SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE``).
"""

from __future__ import annotations

import functools
import logging
import os

from aklr.plugins.sglang.hook import sglang_route

_LOGGER = logging.getLogger(__name__)

ENV = "SGLANG_AMD_MONO_DSV41_GLUE"
_INSTALLED = []
# piece -> whether it agreed with SGLang at its first eager call, on every rank
_AGREED: dict[str, bool] = {}
# by file under sglang/
SGLANG_READS = {
    "srt/layers/dp_attention.py": ("get_dp_tp_group",),
    "srt/distributed/parallel_state.py": ("world_size", "cpu_group"),
}

# SGLang reads them at every call (``envs.X.get()``), first in the DSpark worker it builds after the target model
SGLANG_KNOBS = (
    "SGLANG_OPT_DSV41_DSPARK_POST_FOLD",
    "SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE",
    "SGLANG_OPT_DSV41_DSPARK_MID_FOLD",
    "SGLANG_OPT_DSV41_DSPARK_ONE_LAUNCH_COMMIT_STAGE",
    "SGLANG_OPT_DSV41_POST_FORWARD_CUDA_GRAPH",
    "SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS",
)
# read when the dense layers' weights are processed after loading, so after the model is built
SGLANG_PRESHUFFLE_KNOB = "SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE"
_VERSIONS = ("0.5.23", "1.0.0")
# the keys that tell DeepSeek-V4.1-Flash from DeepSeek-V4's other configs, as its monokernel spec builds them
_NAMES = ("hidden_size", "n_routed_experts", "num_experts_per_tok", "hc_mult", "q_lora_rank", "index_topk")


def is_dsv41_flash(config) -> bool:
    """Whether a DeepSeek-V4 config is DeepSeek-V4.1-Flash's, the model the glue was written and checked on."""
    from aklr.plugins.sglang.monokernels.deepseek_v41 import HF_CONFIG

    return all(getattr(config, key, None) == HF_CONFIG[key] for key in _NAMES)


@functools.cache
def install_glue() -> None:
    """Install the DeepSeek-V4.1 monokernel's glue on SGLang's forward, and prewarm it on the current device: once a
    process."""
    import torch

    install()
    if torch.cuda.is_available():
        prewarm(torch.device("cuda", torch.cuda.current_device()))
    _LOGGER.warning("aklr installs DeepSeek-V4.1's DSpark step glue on SGLang's forward")


@sglang_route("sglang.srt.models.deepseek_v4.DeepseekV4ForCausalLM.__init__", versions=_VERSIONS, around=True)
def _model_init(orig, self, config, quant_config=None, prefix=""):
    orig(self, config, quant_config=quant_config, prefix=prefix)
    if not is_dsv41_flash(config):
        return
    for knob in SGLANG_KNOBS:
        os.environ.setdefault(knob, "1")
    os.environ.setdefault(SGLANG_PRESHUFFLE_KNOB, "1")
    install_glue()


def flag(name: str, default: str = "1") -> bool:
    """Whether the glue and its piece's switch ``name`` are on."""
    return os.environ.get(ENV, "1") != "0" and os.environ.get(name, default) != "0"


def _on_every_rank(ok: bool) -> bool:
    import torch
    import torch.distributed as dist
    from sglang.srt.layers.dp_attention import get_dp_tp_group

    group = get_dp_tp_group()
    if group.world_size == 1:
        return ok
    t = torch.tensor([int(ok)], dtype=torch.int32)
    dist.all_reduce(t, op=dist.ReduceOp.MIN, group=group.cpu_group)
    return bool(t.item())


def route(owner, name: str, wrapper) -> None:
    """``owner.name`` becomes ``wrapper(orig, *args, **kwargs)``."""
    orig = getattr(owner, name)

    @functools.wraps(orig)
    def routed(*args, **kwargs):
        return wrapper(orig, *args, **kwargs)

    setattr(owner, name, routed)


def agreed(piece: str, why) -> bool | None:
    """The piece's verdict, made at its first eager call (``why()`` None: it agrees); None under a capture before
    any verdict."""
    import torch

    if piece not in _AGREED:
        if torch.cuda.is_current_stream_capturing():
            return None
        try:
            reason = why()
        except Exception as e:  # noqa: BLE001 (a kernel that does not build)
            reason = f"{type(e).__name__}: {e}"
        _AGREED[piece] = _on_every_rank(reason is None)
        if reason is None and not _AGREED[piece]:
            reason = "another rank disagrees"
        _LOGGER.info("DSV4.1 glue %s: %s", piece, reason or "one launch")
    return _AGREED[piece]


def install() -> None:
    """Every piece's routes, once a process, before the DSpark worker and the graphs are built."""
    if _INSTALLED or os.environ.get(ENV, "1") == "0":
        return
    _INSTALLED.append(True)
    from aklr.plugins.sglang.speculative.dsv41_glue import accept, draft_head, inject, metadata, prefill

    for piece in (metadata, accept, inject, draft_head, prefill):
        piece.install()


def prewarm(device) -> None:
    """The prefill indexer's kernels compiled on ``device``."""
    from aklr.plugins.sglang.speculative.dsv41_glue import prefill

    prefill.prewarm(device)
