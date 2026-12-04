# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1-Flash's DSpark step glue on SGLang's own forward too.

The DeepSeek-V4.1 monokernel's glue (``monokernels/deepseek_v41/glue``: the steps' attention metadata in one launch,
the committed KV into the draft stages, the fused greedy accept tail, the prefill indexer kernels compiled once)
wraps functions SGLang's own forward calls just the same, and each piece keeps SGLang's code where its first eager
call disagrees. The spec installs it only under ``--enable-amd-monokernel``; this step installs it, once a process,
when SGLang builds DeepSeek-V4.1-Flash, so the verify logits step (``dspark_verify_logits``) also takes the server's
verify graphs. ``AKLR_SGLANG_DSV41_GLUE=0`` turns it off.

It also turns on SGLang's own DSpark host-path folds for DeepSeek-V4.1 (``SGLANG_KNOBS``), which SGLang keeps off
by default; a value the server sets stays, and ``AKLR_SGLANG_DSV41_DSPARK_FOLDS=0`` leaves them to the server. The
same way it keeps the dense layers' fp8 weights in aiter's (16, 16) shuffle for aiter's preshuffled MXFP8 GEMM
(``SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE``), which ``AKLR_SGLANG_DSV41_MXFP8_PRESHUFFLE=0`` leaves to the server.
"""

from __future__ import annotations

import logging
import os

from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.speculative import switched_on

_LOGGER = logging.getLogger(__name__)

ENV = "AKLR_SGLANG_DSV41_GLUE"
# read at every call (``envs.X.get()``), first by the DSpark worker SGLang builds after the target model
KNOBS_ENV = "AKLR_SGLANG_DSV41_DSPARK_FOLDS"
SGLANG_KNOBS = (
    "SGLANG_OPT_DSV41_DSPARK_POST_FOLD",
    "SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE",
    "SGLANG_OPT_DSV41_DSPARK_MID_FOLD",
    "SGLANG_OPT_DSV41_DSPARK_ONE_LAUNCH_COMMIT_STAGE",
    "SGLANG_OPT_DSV41_POST_FORWARD_CUDA_GRAPH",
    "SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS",
)
# read when the dense layers' weights are processed after loading, so after the model is built
PRESHUFFLE_ENV = "AKLR_SGLANG_DSV41_MXFP8_PRESHUFFLE"
SGLANG_PRESHUFFLE_KNOB = "SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE"
_VERSIONS = ("0.5.23",)
_DONE: list = []
# the keys that tell DeepSeek-V4.1-Flash from DeepSeek-V4's other configs, as its monokernel spec builds them
_NAMES = ("hidden_size", "n_routed_experts", "num_experts_per_tok", "hc_mult", "q_lora_rank", "index_topk")


def is_dsv41_flash(config) -> bool:
    """Whether a DeepSeek-V4 config is DeepSeek-V4.1-Flash's, the model the glue was written and checked on."""
    from aklr.plugins.sglang.monokernels.deepseek_v41 import HF_CONFIG

    return all(getattr(config, key, None) == HF_CONFIG[key] for key in _NAMES)


@sglang_route("sglang.srt.models.deepseek_v4.DeepseekV4ForCausalLM.__init__", versions=_VERSIONS, around=True)
def _model_init(orig, self, config, quant_config=None, prefix=""):
    orig(self, config, quant_config=quant_config, prefix=prefix)
    if _DONE or not is_dsv41_flash(config):
        return
    _DONE.append(True)
    if switched_on(KNOBS_ENV):
        for knob in SGLANG_KNOBS:
            os.environ.setdefault(knob, "1")
    if switched_on(PRESHUFFLE_ENV):
        os.environ.setdefault(SGLANG_PRESHUFFLE_KNOB, "1")
    if not switched_on(ENV):
        return
    import torch

    from aklr.plugins.sglang.monokernels.deepseek_v41 import glue

    glue.install()
    if torch.cuda.is_available():
        glue.prewarm(torch.device("cuda", torch.cuda.current_device()))
    _LOGGER.warning("aklr installs DeepSeek-V4.1's DSpark step glue on SGLang's forward")
