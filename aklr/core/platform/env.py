# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The ``AKLR_*`` environment variables AKLR reads, declared in one place.

Read a value through the module attribute of the same name::

    from aklr.core.platform import env

    if env.AKLR_EXPORT:
        ...

Each variable is parsed by its getter in ``environment_variables`` the first time it is read, and
that value is returned for the rest of the process: setting the variable afterwards has no effect.
Code that changes one of these variables at run time writes it with ``set_env()``, which also
drops the cached value. Tests that set variables call ``reset_cache()`` (``tests/conftest.py``
does so around every test), or ``disable_envs_cache()`` to read on every access.

Unset and empty read as the default; a value the getter refuses raises ``ValueError`` naming the
variable, at its first read. Variables owned by other projects (``HOME``, ``XDG_CACHE_HOME``, the
launcher's ``RANK`` / ``WORLD_SIZE``, SGLang's, vLLM's and aiter's switches, the vendored
monokernels' ``SGLANG_AMD_MONO_*``) are not declared here: code reads those through ``os.environ``
directly, as do ``benchmarks/`` and ``harness/`` for their own.

``docs/env.md`` is generated from the declarations and the comments above each entry below: after
changing either, run ``python scripts/lint/gen_env_docs.py`` (the ``env-docs`` pre-commit hook fails
until the two agree).
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

# the least published speedup over the baseline that validation admits a kernel at and
# dispatch serves a workload at
DEFAULT_MIN_SPEEDUP = 1.05
# the least speedup over the baseline that validation keeps admitting a kernel at once the
# base holds it; dispatch does not read it
DEFAULT_SOFT_MIN_SPEEDUP = 1.03

if TYPE_CHECKING:
    AKLR_DISABLE: str = "0"
    AKLR_MIN_SPEEDUP: float = DEFAULT_MIN_SPEEDUP
    AKLR_SOFT_MIN_SPEEDUP: float = DEFAULT_SOFT_MIN_SPEEDUP
    AKLR_MEASURED_DIR: Path | None = None
    AKLR_KERNEL_CACHE_DIR: Path | None = Path("${XDG_CACHE_HOME:-$HOME/.cache}/aklr/kernels")
    AKLR_EXPORT: bool = False
    AKLR_EXPORT_DIR: Path = Path("aklr_export")
    AKLR_SGLANG_PLUGIN: bool = False
    AKLR_VLLM_PLUGIN: bool = False
    AKLR_AITER_PLUGIN: str = "0"
    AKLR_DSV4_SPARSE_DECODE: str = "1"
    AKLR_DSV4_SORT_QUANT: bool = True
    AKLR_DSV4_MOE_EXPERTS: bool = True
    AKLR_SGLANG_DSV41_GLUE: bool = True
    AKLR_SGLANG_DSV41_DSPARK_FOLDS: bool = True
    AKLR_SGLANG_DSV41_MXFP8_PRESHUFFLE: bool = True
    AKLR_SGLANG_DSPARK_VERIFY_LOGITS: bool = True
    AKLR_SGLANG_DSPARK_STEP_LOGITS: bool = True
    AKLR_KIMI_K3_LAYER_POST_MAX_ROWS: str = ""
    AKLR_KIMI_K3_KDA_PRE_MAX_ROWS: str = ""
    AKLR_TRACE: str = ""


def _quoted(choices: tuple[str, ...]) -> str:
    """``'a', 'b' or 'c'``."""
    quoted = [repr(choice) for choice in choices]
    return quoted[0] if len(quoted) == 1 else f"{', '.join(quoted[:-1])} or {quoted[-1]}"


def env_choice(name: str, default: str, choices: tuple[str, ...]) -> Callable[[], str]:
    """A getter for one of ``choices``, as written; unset or empty reads as ``default``."""

    def _get() -> str:
        value = os.environ.get(name) or default
        if value not in choices:
            raise ValueError(f"{name}={value!r}: expected {_quoted(choices)}")
        return value

    return _get


def env_flag(name: str, default: bool = False) -> Callable[[], bool]:
    """A getter for a ``"1"`` / ``"0"`` switch; unset or empty reads as ``default``, any other value
    raises: a typo would otherwise run a path nobody asked for."""
    choice = env_choice(name, "1" if default else "0", ("1", "0"))
    return lambda: choice() == "1"


def env_finite_float(name: str, default: float, maximum: float | None = None) -> Callable[[], float]:
    """A getter for a finite number, at most ``maximum`` when given; unset or empty reads as ``default``."""

    def _get() -> float:
        text = os.environ.get(name) or str(default)
        try:
            value = float(text)
        except ValueError as e:
            raise ValueError(f"{name}={text!r}: {e}") from e
        if not math.isfinite(value):
            raise ValueError(f"{name}={text!r}: expected a finite number")
        if maximum is not None and value > maximum:
            raise ValueError(f"{name}={value}: expected at most {maximum}")
        return value

    return _get


def env_path(name: str, default: str | None = None) -> Callable[[], Path | None]:
    """A getter for a directory, made absolute against the working directory of the first read;
    unset or empty reads as ``default`` (``None`` stays ``None``)."""

    def _get() -> Path | None:
        directory = os.environ.get(name) or default
        return Path(directory).absolute() if directory else None

    return _get


def _kernel_cache_dir() -> Path | None:
    """Reads HOME itself, not ``Path.home()``, which falls back to the password database."""
    if directory := os.environ.get("AKLR_KERNEL_CACHE_DIR"):
        return Path(directory).absolute()
    if directory := os.environ.get("XDG_CACHE_HOME"):
        return Path(directory, "aklr", "kernels").absolute()
    if directory := os.environ.get("HOME"):
        return Path(directory, ".cache", "aklr", "kernels").absolute()
    return None


environment_variables: dict[str, Callable[[], Any]] = {
    # ================== Dispatch ==================
    # Emergency stop: "1" falls back for every contract, "0" (also unset) for none, anything else a
    # comma-separated list of the contract ids to fall back for (``all_disabled()``,
    # ``disabled_contracts()``); dispatch rejects an item that is not a contract id when it loads.
    "AKLR_DISABLE": lambda: os.environ.get("AKLR_DISABLE") or "0",
    # The least measured ``speedup`` over the baseline a workload needs to be served, a finite
    # number; 0 or less also serves unmeasured workloads, never a ``failed`` one. Validation plans
    # a run's incumbents at it too.
    "AKLR_MIN_SPEEDUP": env_finite_float("AKLR_MIN_SPEEDUP", DEFAULT_MIN_SPEEDUP),
    # ================== Validation ==================
    # Validation only: the least speedup over its opponent at which a kernel file the base already
    # holds stays admitted (Soft Entry), a finite number at most 1.05 (the Hard Entry); dispatch
    # does not read it.
    "AKLR_SOFT_MIN_SPEEDUP": env_finite_float(
        "AKLR_SOFT_MIN_SPEEDUP", DEFAULT_SOFT_MIN_SPEEDUP, DEFAULT_MIN_SPEEDUP
    ),
    # A directory laid out like the checkout whose schemas replace the committed ones they name,
    # e.g. the schemas/ directory a validation run writes. Unset serves the committed schemas.
    "AKLR_MEASURED_DIR": env_path("AKLR_MEASURED_DIR"),
    # ================== Kernel cache ==================
    # Where kernels are materialized: this directory, else $XDG_CACHE_HOME/aklr/kernels, else
    # $HOME/.cache/aklr/kernels; with none of the three set, building a kernel fails.
    "AKLR_KERNEL_CACHE_DIR": _kernel_cache_dir,
    # ================== Export ==================
    # "1" records the calls dispatch sees into AKLR_EXPORT_DIR; "0" (also unset) records nothing.
    "AKLR_EXPORT": env_flag("AKLR_EXPORT"),
    # The export directory, also ``python -m aklr export``'s default for --from and --to. Setting
    # it alone records nothing.
    "AKLR_EXPORT_DIR": env_path("AKLR_EXPORT_DIR", "aklr_export"),
    # ================== Plugins ==================
    # "1": the sglang plugin hooks sglang's layers to its ops and registers its monokernel specs
    # (``aklr/plugins/README.md``).
    "AKLR_SGLANG_PLUGIN": env_flag("AKLR_SGLANG_PLUGIN"),
    # "1": the vllm plugin sends the vLLM calls it routes to AKLR.
    "AKLR_VLLM_PLUGIN": env_flag("AKLR_VLLM_PLUGIN"),
    # "1": the sglang and vllm plugins enable AKLR as a provider of aiter's kernel plugin interface,
    # whatever AKLR_SGLANG_PLUGIN and AKLR_VLLM_PLUGIN say. "capture" (sglang only; the vllm plugin
    # ends the process): AKLR stays out of aiter's enabled providers except while sglang captures a
    # decode CUDA graph, its warm-ups included, so eager forwards (prefill) skip aiter's per-call
    # routing and the decode graphs still run AKLR's kernels.
    "AKLR_AITER_PLUGIN": env_choice("AKLR_AITER_PLUGIN", "0", ("1", "capture", "0")),
    # ================== SGLang routes ==================
    # The sglang plugin's DeepSeek-V4 / V4.1 routes and steps (paths under ``aklr/plugins/sglang/``),
    # on by default under AKLR_SGLANG_PLUGIN=1; each is read where its route decides, and "0"
    # leaves the call to SGLang.
    #
    # DeepSeek-V4.1's sparse decode in one launch where that measured faster
    # (``layers/sparse_mla/dsv4_decode_route.py``): "1", "0", or "bitwise" for the calls whose
    # result is bitwise SGLang's only (at most two key tiles).
    "AKLR_DSV4_SPARSE_DECODE": env_choice("AKLR_DSV4_SPARSE_DECODE", "1", ("0", "1", "bitwise")),
    # DeepSeek-V4.1's MoE sort and stage-1 MXFP8 quant in one launch
    # (``layers/moe_topk/dsv4_sort_quant_route.py``), installed with SGLang's small-batch sort patch.
    "AKLR_DSV4_SORT_QUANT": env_flag("AKLR_DSV4_SORT_QUANT", default=True),
    # DeepSeek-V4.1's MoE experts as one ``fused_moe`` call of AKLR's own
    # (``layers/moe_topk/dsv4_moe_experts_route.py``).
    "AKLR_DSV4_MOE_EXPERTS": env_flag("AKLR_DSV4_MOE_EXPERTS", default=True),
    # DeepSeek-V4.1-Flash's DSpark step glue on SGLang's own forward (``speculative/dsv41_glue.py``),
    # installed once a process when SGLang builds the model.
    "AKLR_SGLANG_DSV41_GLUE": env_flag("AKLR_SGLANG_DSV41_GLUE", default=True),
    # With the same step: SGLang's own DSpark host-path folds for DeepSeek-V4.1 (``SGLANG_KNOBS``)
    # turned on; a value the server sets stays, and "0" leaves them to the server.
    "AKLR_SGLANG_DSV41_DSPARK_FOLDS": env_flag("AKLR_SGLANG_DSV41_DSPARK_FOLDS", default=True),
    # With the same step: the dense layers' fp8 weights kept in aiter's (16, 16) shuffle for aiter's
    # preshuffled MXFP8 GEMM (``SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE``, read when the weights are processed
    # after loading); a value the server sets stays, and "0" leaves it to the server.
    "AKLR_SGLANG_DSV41_MXFP8_PRESHUFFLE": env_flag("AKLR_SGLANG_DSV41_MXFP8_PRESHUFFLE", default=True),
    # A DSpark static verify graph's logits left sharded where its own greedy accept reads them
    # (``speculative/dspark_verify_logits.py``); "0" gathers them at every verify, as SGLang does.
    "AKLR_SGLANG_DSPARK_VERIFY_LOGITS": env_flag("AKLR_SGLANG_DSPARK_VERIFY_LOGITS", default=True),
    # The draft graph's step logits left sharded until a sampled accept reads them
    # (``speculative/dspark_step_logits.py``); "0" gathers them at every step, as SGLang's draft does.
    "AKLR_SGLANG_DSPARK_STEP_LOGITS": env_flag("AKLR_SGLANG_DSPARK_STEP_LOGITS", default=True),
    # ================== vLLM routes ==================
    # The vllm plugin's Kimi-K3 verify-step limits (``models/kimi_k3/layer_post/api.py``,
    # ``served_rows``), read raw: a value that is not a count of rows takes every step back to vLLM.
    # The most rows of a verify step the route takes; unset or empty: every count the committed
    # kimi_k3_layer_post schemas hold.
    "AKLR_KIMI_K3_LAYER_POST_MAX_ROWS": lambda: os.environ.get("AKLR_KIMI_K3_LAYER_POST_MAX_ROWS", ""),
    # The most rows of a verify step whose KDA layers run their attention on kimi_k3_kda_pre; unset
    # or empty: a one-request step's, 0: none.
    "AKLR_KIMI_K3_KDA_PRE_MAX_ROWS": lambda: os.environ.get("AKLR_KIMI_K3_KDA_PRE_MAX_ROWS", ""),
    # ================== Diagnostics ==================
    # Log, as warnings, each distinct hooked call once per process: "plugin" the vLLM and sglang
    # routes (``[aklr plugin]`` lines, logger ``aklr.trace.plugin``), "op" every op api dispatch,
    # including the ones aiter makes (``[aklr op]`` lines, logger ``aklr.trace.op``: the Point, and
    # the kernel serving it or the fallback reason), "all" both, unset, empty or "0" none. CUDA graph
    # replays run no Python and log nothing.
    "AKLR_TRACE": env_choice("AKLR_TRACE", "", ("plugin", "op", "all", "0", "")),
}


_cache: dict[str, Any] = {}
_cache_enabled = True


def __getattr__(name: str) -> Any:
    """The value of ``name``, parsed at its first read and cached from then on."""
    if name not in environment_variables:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        return _cache[name]
    except KeyError:
        pass
    value = environment_variables[name]()
    if _cache_enabled:
        _cache[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *environment_variables})


def _check_declared(name: str) -> None:
    if name not in environment_variables:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def is_set(name: str) -> bool:
    """Whether ``name`` is present in the environment right now (never cached)."""
    _check_declared(name)
    return name in os.environ


def set_env(name: str, value: str | None) -> None:
    """Write ``name`` into ``os.environ`` (``None`` removes it) and drop its cached value.

    The next read of ``env.<name>`` parses the new value.
    """
    _check_declared(name)
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value
    _cache.pop(name, None)


def reset_cache(*names: str) -> None:
    """Drop the cached values of ``names`` (all variables if none are given).

    The next read of each one parses the environment again.
    """
    if not names:
        _cache.clear()
        return
    for name in names:
        _check_declared(name)
        _cache.pop(name, None)


def disable_envs_cache() -> None:
    """Read every variable from the environment on each access, until ``enable_envs_cache()``."""
    global _cache_enabled
    _cache_enabled = False
    _cache.clear()


def enable_envs_cache() -> None:
    """Go back to the default: cache each variable at its first read."""
    global _cache_enabled
    _cache_enabled = True


def all_disabled() -> bool:
    """Whether AKLR_DISABLE turns every contract off."""
    return __getattr__("AKLR_DISABLE") == "1"


def disabled_contracts() -> frozenset[str]:
    """The items of an AKLR_DISABLE that lists contract ids; empty for "1" and "0"."""
    disable = __getattr__("AKLR_DISABLE")
    return frozenset() if disable in ("0", "1") else frozenset(item.strip() for item in disable.split(","))
