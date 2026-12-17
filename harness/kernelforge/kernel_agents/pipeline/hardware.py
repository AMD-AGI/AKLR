# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Hardware facts used by the optimizer — resolved by PROBE first, knowledge-base second.

The CU (compute-unit) count drives the occupancy verdict and the roofline concurrency
directive, so it must be the *real* device value, not a hardcoded guess: a wrong count
(e.g. the MI300's 304 applied to an MI355X) skews every downstream occupancy verdict.
Resolution order:

  1. Real probe  — parse ``rocminfo`` output captured from the actual device (authoritative).
  2. Knowledge base — ``CU_COUNTS`` keyed on the gfx arch (when no probe is available, e.g.
     unit tests, or a headless run without ``rocminfo``).
  3. A conservative default, only if the arch is unknown too.

The parsing + resolution are PURE (they take already-captured ``rocminfo`` text), so they
unit-test without a GPU; the subprocess that captures the text is the caller's GPU seam.
"""

from __future__ import annotations

# Knowledge base: CUs per AMD Instinct arch. Fallback only — the probe overrides it.
# gfx950/MI355X = 256; gfx942/MI300X = 304; gfx90a/MI200 = 104.
CU_COUNTS = {"gfx950": 256, "gfx942": 304, "gfx90a": 104, "gfx908": 120}

DEFAULT_CU_COUNT = 256   # last resort when arch is unknown and no probe succeeded


def cu_count_from_kb(gpu_target: str | None) -> int | None:
    """CU count from the knowledge base for a gfx target (substring match), or None."""
    if not gpu_target:
        return None
    t = gpu_target.lower()
    for arch, cus in CU_COUNTS.items():
        if arch in t:
            return cus
    return None


def parse_rocminfo_cu_count(text: str, gfx: str | None = None) -> int | None:
    """Extract the GPU compute-unit count from ``rocminfo`` output (authoritative probe).

    Scans agent blocks; reads ``Compute Unit:`` only inside a ``Device Type: GPU`` agent
    (CPU agents also report a Compute Unit line — using it would be wrong). When ``gfx`` is
    given, prefers the agent whose Name matches that arch; otherwise returns the first GPU
    agent's count. Returns None if no GPU agent is found.
    """
    if not text:
        return None
    dev_type = None
    name = None
    first_gpu = None
    for raw in text.splitlines():
        s = raw.strip()
        if s.startswith("Name:"):
            name = s.split(":", 1)[1].strip()
        elif s.startswith("Device Type:"):
            dev_type = s.split(":", 1)[1].strip().upper()
        elif s.startswith("Compute Unit:"):
            try:
                cus = int(s.split(":", 1)[1].strip())
            except (ValueError, IndexError):
                continue
            if dev_type != "GPU":
                continue
            if gfx and name and gfx.lower() in name.lower():
                return cus                      # exact arch match wins immediately
            if first_gpu is None:
                first_gpu = cus
    return first_gpu


def capture_rocminfo(*, timeout: int = 20) -> str | None:
    """Run ``rocminfo`` and return its stdout, or None if unavailable (the one GPU seam here).
    Callers pass the result to ``resolve_cu_count`` / ``parse_rocminfo_cu_count`` (both pure)."""
    import subprocess
    try:
        out = subprocess.run(
            ["rocminfo"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return out.stdout or None
    except (OSError, subprocess.SubprocessError):
        return None


def resolve_cu_count(gpu_target: str | None = None, *, rocminfo_text: str | None = None,
                     default: int = DEFAULT_CU_COUNT) -> int:
    """Resolve the CU count: probe (rocminfo text) → knowledge base → default.

    ``rocminfo_text`` is captured by the caller's GPU seam (a subprocess); passing it keeps
    this function pure. Never returns None so callers always have a usable number.
    """
    probed = parse_rocminfo_cu_count(rocminfo_text, gpu_target) if rocminfo_text else None
    if probed and probed > 0:
        return probed
    kb = cu_count_from_kb(gpu_target)
    if kb and kb > 0:
        return kb
    return default
