# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The pieces fusing a DeepSeek-V4-Pro verify step's small kernels. Each wraps SGLang functions (``route``),
acts only on a step the monokernel serves (``routed``, ``served``), and keeps SGLang's code where its kernel
does not build or its first eager call disagrees with SGLang's on any rank (``agreed``)."""

from __future__ import annotations

import contextlib
import contextvars
import functools
import importlib
import logging
from pathlib import Path

import torch

_LOGGER = logging.getLogger(__name__)

# the pieces, in the order they install (compress before post_gemm, which hooks it)
PIECES = (
    "moe_rows",
    "compress",
    "c4_gemm_cat",
    "post_gemm",
    "mhc",
    "wo_b",
    "hc_head",
    "metadata",
    "indexer_schedule",
    "gate",
    "draft",
)
GFX950 = Path(__file__).parent.parent / "gfx950"

_INSTALLED: list[str] = []
_MODEL: list = []
# verdict name -> whether it agreed with SGLang at its first eager call, on every rank
_AGREED: dict[str, bool] = {}
_DECIDING: set[str] = set()
# the routed step's ForwardBatch, None outside one
_ROUTED: contextvars.ContextVar = contextvars.ContextVar("aklr_v4pro_routed", default=None)

# by file under sglang/: what the glue assumes of SGLang beyond the names it routes (a missing name fails
# at install already); tests/.../test_sglang_reads.py checks them on the installed SGLang
SGLANG_READS = {
    # served(): the keys SGLang routes to the spec
    "srt/kernel_plugins/amd/binding.py": ("model._monokernel_unread_metadata = ",),
    # load(): a source outside SGLang's tree
    "kernels/jit/utils/compile/loader.py": ("pass an absolute path",),
}


def route(owner, name: str, wrapper) -> None:
    """``owner.name`` becomes ``wrapper(orig, *args, **kwargs)``."""
    orig = getattr(owner, name)

    @functools.wraps(orig)
    def routed_call(*args, **kwargs):
        return wrapper(orig, *args, **kwargs)

    setattr(owner, name, routed_call)


@functools.cache
def load(source: str, entry: str, *args):
    """The JIT module of ``gfx950/<source>`` exporting ``run`` = ``entry``, built by SGLang's ``load_jit`` with
    template arguments ``args``."""
    from sglang.kernels.jit.utils import load_jit

    name = f"aklr_v4pro_{Path(source).stem}"
    return load_jit(
        name,
        *args,
        cuda_files=[str(GFX950 / source)],
        cuda_wrappers=[("run", entry)],
        extra_include_paths=[str(GFX950)],
    )


@contextlib.contextmanager
def routed_step(forward_batch):
    """The monokernel's forward runs SGLang's under this: the model-side pieces act only inside it."""
    token = _ROUTED.set(forward_batch)
    try:
        yield
    finally:
        _ROUTED.reset(token)


def routed() -> bool:
    return _ROUTED.get() is not None


def step_batch():
    """The routed step's ForwardBatch (None outside one)."""
    return _ROUTED.get()


def served(forward_batch) -> bool:
    """Whether the monokernel serves this step: for the pieces that run outside the forward (the metadata)."""
    from sglang.srt.kernel_plugins.amd.binding import shape_key

    keys, _ = _MODEL[-1].__dict__.get("_monokernel_unread_metadata", ((), ())) if _MODEL else ((), ())
    return shape_key(forward_batch) in keys


def _on_every_rank(ok: bool) -> bool:
    import torch.distributed as dist

    if not dist.is_initialized():
        return ok
    from sglang.srt.layers.dp_attention import get_dp_tp_group

    group = get_dp_tp_group()
    if group.world_size == 1:
        return ok
    t = torch.tensor([int(ok)], dtype=torch.int32)
    dist.all_reduce(t, op=dist.ReduceOp.MIN, group=group.cpu_group)
    return bool(t.item())


def agreed(name: str, why) -> bool | None:
    """The verdict ``name``, made at its first eager call (``why()`` returns None when ours agrees with SGLang's,
    else the reason); None under a capture before any verdict, and inside ``why`` (the SGLang code it runs for
    reference may reach the piece again), where the caller keeps SGLang's."""
    if name not in _AGREED:
        if name in _DECIDING or (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()):
            return None
        _DECIDING.add(name)
        try:
            reason = why()
        except Exception as e:  # noqa: BLE001 (a kernel that does not build or refuses its operands is a reason)
            reason = f"{type(e).__name__}: {e}"
        finally:
            _DECIDING.discard(name)
        _AGREED[name] = _on_every_rank(reason is None)
        if reason is None and not _AGREED[name]:
            reason = "another rank disagrees"
        _LOGGER.info("V4-Pro glue %s: %s", name, reason or "on")
    return _AGREED[name]


def refused(name: str) -> bool:
    """Whether the verdict is made and against it (none yet is not a refusal)."""
    return _AGREED.get(name) is False


def bf16_ulps(got: torch.Tensor, want: torch.Tensor) -> float:
    """The largest |got - want| in bf16 ulps of ``want``."""
    want = want.float()
    ulp = torch.ldexp(torch.ones_like(want), torch.frexp(want).exponent - 8)
    return ((got.float() - want).abs() / ulp).amax().item()


def differs(want, got, what: str) -> str | None:
    """None when ``want`` and ``got`` (tensors, None, or nested tuples of them) are bitwise equal, else which
    part differs."""
    if isinstance(want, (tuple, list)):
        return next(
            (r for i, (w, g) in enumerate(zip(want, got)) if (r := differs(w, g, f"{what}[{i}]"))), None
        )
    if want is None or got is None:
        return None if want is None and got is None else f"{what}: one is None"
    same = want.shape == got.shape and want.dtype == got.dtype and torch.equal(want, got)
    return None if same else f"{what} differs from SGLang's"


def install(model) -> None:
    """From the spec's build (after the weights load, before any graph is captured): routes each piece, once a
    process, and lets it prepare the model (``prepare(model)``, where a piece has one)."""
    _MODEL.append(model)
    for name in PIECES:
        module = importlib.import_module(f"{__name__}.{name}")
        if name not in _INSTALLED:
            module.install()
            _INSTALLED.append(name)
        if hasattr(module, "prepare"):
            module.prepare(model)
    _LOGGER.info("V4-Pro glue: %s", ", ".join(_INSTALLED) or "no piece on")
