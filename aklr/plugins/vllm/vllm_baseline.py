# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, ClassVar

from aklr.core.operator import Baseline

# Of one function in a process, for each dtype, constant and layout it is called with. Past torch's own limit
# of 8 it runs op by op without a word.
_RECOMPILE_LIMIT = 64


class VllmBaseline(Baseline):
    """The baseline of an operator that takes over a CustomOp of vLLM's.

    compiled says how a server runs the class. True: a language model that uses it is compiled by
    torch.compile, which fuses the torch ops of its forward_native. False: they run one by one, or vLLM
    compiles the class itself, or it calls a kernel torch.compile does not look into. Each baseline writes it
    out, and beside it the model or the reason: lint checks that it is there, the reviewer that it is right.
    """

    compiled: ClassVar[bool]

    @classmethod
    def as_served(cls, function: Callable[..., Any]) -> Callable[..., Any]:
        """function, vLLM's own method of the class, as a server runs it: compiled where the baseline is
        marked so. Not CustomOp.forward, which every class shares and so would share the recompile limit.
        """
        return _compile(function) if cls.compiled else function


@functools.cache
def _compile(function: Callable[..., Any]) -> Callable[..., Any]:
    """function compiled by vLLM's own maybe_compile under a default config, once a process. vLLM's IR ops
    are traced through, as its model-level compilation lowers them: left wrapped, each would run eagerly.
    Raises where vLLM compiles nothing, and at the recompile limit: timed op by op, the baseline would be
    slower than a server.
    """
    # on use: AKLR also loads without vLLM
    from torch._dynamo import config as dynamo_config
    from vllm import ir
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.custom_op import CustomOp

    with set_current_vllm_config(VllmConfig()):
        compiled = CustomOp.maybe_compile(SimpleNamespace(), function)
    if compiled is function:
        raise RuntimeError(f"{function.__qualname__} is marked compiled, and vLLM's config compiles nothing")

    @functools.wraps(function)
    def run(*args: Any, **kwargs: Any) -> Any:
        limit = dynamo_config.patch(recompile_limit=_RECOMPILE_LIMIT, fail_on_recompile_limit_hit=True)
        with limit, ir.enable_torch_wrap(False):
            return compiled(*args, **kwargs)

    return run
