# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Plateau → diversify lever policy.

The best kernels required *crossing* deceptive plateaus, and both loop and run mode are
basin-dependent: they settle into either the split-K basin or the small-N/MFMA basin and
stop. A kernel can sit on a plateau for many rounds and only break out after switching to a
different lever family — e.g. a `matrix_instr_nonkdim` MFMA-shape change that single-knob
split-K tuning never reaches.

So on a plateau we (a) rotate to a *different* lever family than the last one, and (b) treat
the AMD-microarch levers as a systematic checklist the agent must try (or explicitly rule
out). All pure/deterministic — the loop calls these to compose a directive string.
"""

from __future__ import annotations

# Lever families — distinct optimization basins for this skinny-GEMM problem.
LEVER_FAMILIES = ["split_k", "mfma_small_n", "cache_eviction", "occupancy"]

# AMD/CDNA4 microarch knobs that must each be attempted or ruled out over a run.
MICROARCH_LEVERS = ["matrix_instr_nonkdim", "evict_first", "ENABLE_AMD_BUFFER_LOADS", "waves_per_eu"]

# Source-token → lever-family, for best-effort detection of what a candidate already tried.
_FAMILY_TOKENS: dict[str, str] = {
    "SPLIT_K": "split_k", "split_k": "split_k", "atomic_add": "split_k",
    "matrix_instr_nonkdim": "mfma_small_n", "mfma": "mfma_small_n",
    "evict_first": "cache_eviction", "evict_last": "cache_eviction", "cache_modifier": "cache_eviction",
    "ENABLE_AMD_BUFFER_LOADS": "occupancy", "waves_per_eu": "occupancy",
    "num_warps": "occupancy", "num_stages": "occupancy",
}


def detect_lever_families(source: str) -> set[str]:
    """Best-effort: which lever families a kernel source appears to exercise."""
    src = source or ""
    return {fam for tok, fam in _FAMILY_TOKENS.items() if tok in src}


def detect_microarch_levers(source: str) -> set[str]:
    """Which of the MICROARCH_LEVERS checklist appear in a kernel source."""
    src = source or ""
    return {lever for lever in MICROARCH_LEVERS if lever in src}


def next_lever_family(last_family: str | None, tried_families: set[str] | None,
                      *, families: list[str] = LEVER_FAMILIES) -> str:
    """Pick the next lever family to steer toward on a plateau.

    Prefer any family not yet tried (in listed order); otherwise rotate deterministically
    to the family after ``last_family`` so we don't re-propose the same basin.
    """
    tried = tried_families or set()
    for fam in families:
        if fam not in tried:
            return fam
    if last_family in families:
        i = families.index(last_family)
        return families[(i + 1) % len(families)]
    return families[0]


def pending_microarch_levers(attempted: set[str] | None,
                             *, levers: list[str] = MICROARCH_LEVERS) -> list[str]:
    """Checklist items not yet attempted, in canonical order."""
    done = attempted or set()
    return [lever for lever in levers if lever not in done]


def diversify_directive(last_family: str | None, tried_families: set[str] | None,
                        attempted_levers: set[str] | None) -> str:
    """Compose a plateau-breaking directive: switch basin + name the untried microarch knobs."""
    fam = next_lever_family(last_family, tried_families)
    pending = pending_microarch_levers(attempted_levers)
    parts = [
        (f"Plateau reached in the current approach. Switch lever family to '{fam}' "
        f"(a different optimization basin) rather than tuning the current one further.")
    ]
    if pending:
        parts.append(
            "Systematically try (or explicitly rule out with a reason) these AMD microarch "
            "levers not yet attempted: " + ", ".join(pending) + "."
        )
    parts.append(
        "The strongest kernels combine levers (e.g. split-K + evict_first + matrix_instr_nonkdim "
        "+ waves_per_eu) — prefer stacking over single-knob tuning."
    )
    return " ".join(parts)
