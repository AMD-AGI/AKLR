# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Helpers a task driver imports to report structured correctness to KernelForge.

A driver runs under the same interpreter as ``kernel-agents``, so it can do::

    from kernel_agents.driver_api import emit_result, snr_db, tensor_digest

    ref_logits = torch_reference_logits(q, kv)          # independent reference
    emit_result(
        shape=args.shape,
        mode=args.mode,
        checks={
            "logits": {"snr_db": snr_db(ref_logits, logits)},
            "qk_cache": {"bitexact": torch.equal(ref_cache, kv_cache)},
            "topk": {"passed": got_sets == ref_sets},    # vs torch.topk(ref_logits)
        },
        digests={"logits": logits, "kv_cache": kv_cache, "topk": out},
    )

Each check must compare one kernel's output against a reference that does not
reuse any candidate output; otherwise a bug upstream in the chain can make a
downstream check pass. ``emit_result`` also prints the legacy ``SNR:`` and
``allclose:`` lines so older KernelForge readers keep working.

Nothing here imports torch at module import time.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from typing import Any

from kernel_agents.pipeline.driver_contract import KF_RESULT_MARKER


def _digest_bytes(value: Any) -> bytes:
    """Exact byte identity of a tensor, array, sequence of them, or scalar."""
    if hasattr(value, "detach"):
        import torch

        tensor = value.detach()
        # Materialize lazy conj/neg views and flatten so 0-dim tensors can be
        # reinterpreted as bytes; the header keeps the original shape.
        tensor = tensor.resolve_conj().resolve_neg().contiguous().cpu()
        header = f"tensor|{tensor.dtype}|{tuple(tensor.shape)}|".encode()
        flat = tensor.reshape(-1)
        # view(uint8) is exact for every dtype, including float8 variants
        # that numpy cannot represent.
        raw = flat.view(torch.uint8).numpy().tobytes() if flat.numel() else b""
        return header + raw
    if hasattr(value, "tobytes") and hasattr(value, "dtype"):  # numpy array/scalar
        header = f"ndarray|{value.dtype}|{getattr(value, 'shape', ())}|".encode()
        return header + value.tobytes()
    if isinstance(value, (tuple, list)):  # includes torch.topk's namedtuple
        parts = [hashlib.sha256(_digest_bytes(item)).digest() for item in value]
        return f"seq|{type(value).__name__}|{len(parts)}|".encode() + b"".join(parts)
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return f"scalar|{type(value).__name__}|{value!r}".encode()
    raise TypeError(f"cannot digest {type(value).__name__}; pass a tensor, array or sequence")


def tensor_digest(value: Any) -> str:
    """SHA-256 of the exact bytes of a tensor (or array / sequence of them)."""
    return hashlib.sha256(_digest_bytes(value)).hexdigest()[:32]


def snr_db(reference: Any, candidate: Any) -> float:
    """10·log10(signal / error) in dB; +inf when the outputs are identical.

    Returns -inf when the candidate has an infinite error or the reference is
    all zeros while the candidate is not, and NaN when either side has NaN, so
    a check reports a failure instead of crashing the driver.
    """
    ref = reference.float()
    noise = float((candidate.float() - ref).pow(2).mean())
    if noise == 0.0:
        return math.inf
    if math.isnan(noise):
        return math.nan
    signal = float(ref.pow(2).mean())
    if math.isinf(noise) or signal == 0.0:
        return -math.inf
    return float(10.0 * math.log10(signal / noise))


def _jsonable_check(value: Any) -> Any:
    if isinstance(value, Mapping):
        out = {}
        for key, item in value.items():
            if isinstance(item, float) and math.isinf(item):
                item = 999.0 if item > 0 else -999.0
            elif hasattr(item, "item"):
                item = item.item()
            out[str(key)] = item
        return out
    if hasattr(value, "item"):
        return value.item()
    return value


def emit_result(
    *,
    shape: str | None,
    mode: str | None,
    checks: Mapping[str, Any],
    digests: Mapping[str, Any] | None = None,
    print_fn=print,
) -> dict:
    """Print one ``KF_RESULT`` line (plus legacy SNR/allclose lines) and return it."""
    payload: dict[str, Any] = {
        "shape": shape or "default",
        "mode": mode or "",
        "checks": {str(name): _jsonable_check(value) for name, value in checks.items()},
    }
    if digests:
        payload["digests"] = {
            str(name): value if isinstance(value, str) else tensor_digest(value)
            for name, value in digests.items()
        }
    snrs = [
        float(value["snr_db"])
        for value in payload["checks"].values()
        if isinstance(value, dict) and isinstance(value.get("snr_db"), (int, float))
    ]
    def _ok(value: Any) -> bool:
        if not isinstance(value, dict):
            return value is not False and not (isinstance(value, float) and math.isnan(value))
        snr = value.get("snr_db")
        if isinstance(snr, float) and math.isnan(snr):
            return False
        return value.get("passed", True) is True and value.get("bitexact", True) is True

    passed = all(_ok(value) for value in payload["checks"].values())
    if snrs and not any(math.isnan(value) for value in snrs):
        print_fn(f"SNR: {min(snrs):.6f} dB")
    print_fn(f"allclose: {passed}")
    print_fn(f"{KF_RESULT_MARKER} {json.dumps(payload, sort_keys=True)}")
    return payload


__all__ = ["emit_result", "snr_db", "tensor_digest"]
