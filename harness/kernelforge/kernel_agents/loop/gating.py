# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Loop gating — make the KB *binding*, not advisory, in the default runner.

Three pure helpers the runner uses each iteration:

  1. grounding_gaps()   — did the agent Read the backend hazard files (pitfalls +
                          gpu_arch) before editing? If not, the edit is ungrounded.
  2. pmc_axis_conflict() — did the edit target the axis the PMC directive pointed at
                          (memory vs compute), or the known anti-pattern?
  3. TriedFailedLog     — persistent closed-search evidence so the agent does not
                          re-propose a reverted edit or an approved no-patch proof.

All logic is pure/string-based so it is unit-testable without a GPU or the SDK.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

# ─── 1.1 KB grounding gate (topic-aware) ─────────────────────────────────────

def required_grounding_files(backend: str, kb_dir: str | Path) -> list[Path]:
    """The hazard files an agent must consult before editing this backend.

    The backend's own ``pitfalls.md`` (silent-corruption / occupancy / quant traps)
    plus the shared per-arch hardware constraints (``shared/gpu_arch_*.md`` — not
    baked to one arch, so it still enforces on non-gfx950 targets). Existing files only.
    """
    kb = Path(kb_dir)
    candidates = [kb / backend / "pitfalls.md"]
    # Gluon is implemented on Triton but has its own gfx950-specific distilled
    # guidance. Keep the generic backend contract while binding this cross-dir
    # supplement when it is installed.
    if backend == "gluon":
        candidates += sorted((kb / "triton").glob("gluon_*.md"))
    candidates += sorted((kb / "shared").glob("gpu_arch_*.md"))
    return [p for p in candidates if p.exists()]


def _read_satisfies(read_path: str, req: Path, backend: str) -> bool:
    """Does a single Read/Grep path satisfy the requirement `req`?

    Anchored on the FULL filename (not a stem substring) so `hip/pitfalls_summary.md`
    does NOT count for `hip/pitfalls.md`. Accepts: the exact file (by
    ``<dir>/<name>`` suffix), or a directory Read/Grep of the requirement's dir.
    """
    p = Path(read_path)
    posix = p.as_posix()
    rel = f"{req.parent.name}/{req.name}"          # e.g. "hip/pitfalls.md"
    if posix == str(req) or posix.endswith("/" + rel) or posix == rel:
        return True
    # Exact filename anywhere; for a backend file require the backend dir present
    # (so hip/pitfalls.md doesn't ground a triton edit); shared filenames are unique.
    if p.name == req.name:
        if req.parent.name == backend:
            return backend in p.parts
        return True
    # A grep/glob of the containing dir itself counts (last path segment == dir).
    segs = posix.rstrip("/").split("/")
    return bool(segs) and segs[-1] == req.parent.name


def grounding_gaps(backend: str, reads: list[str], kb_dir: str | Path) -> list[str]:
    """Required hazard files the agent did NOT read/grep this iteration.

    Empty list == grounded. Uses filename-anchored matching (see _read_satisfies)
    so a *similarly named* file cannot spoof grounding.
    """
    reads = [r for r in reads if r]
    gaps = []
    for req in required_grounding_files(backend, kb_dir):
        if not any(_read_satisfies(r, req, backend) for r in reads):
            gaps.append(str(req))
    return gaps


# ─── 1.2 PMC-axis conflict ───────────────────────────────────────────────────
# The KB rule: memory-bound (wait/MFMA high) → reduce HBM traffic (occupancy,
# prefetch, LDS reuse); compute-bound (wait/MFMA low) → reduce MFMA count (tile,
# warp/MFMA config). An edit that touches ONLY the opposite axis is the anti-pattern.

_COMPUTE_TOKENS = ("mfma", "num_warps", "warps", "block_m", "block_n", "block_k",
                   "tile", "kpack", "mma", "wave_tile", "mfma_heads")
_MEMORY_TOKENS = ("occupancy", "waves_per_eu", "wpe", "prefetch", "pre_load",
                  "lds", "num_stages", "buffer", "cache", "swizzle", "vgpr")


def _tokens_in(diff_text: str, tokens: tuple[str, ...]) -> set[str]:
    low = diff_text.lower()
    return {t for t in tokens if t in low}


def pmc_axis_conflict(directive: str, diff_text: str) -> str | None:
    """Return a warning if the diff targets the axis OPPOSITE the PMC directive.

    Conservative: only fires when the diff touches the wrong-axis tokens and NONE
    of the right-axis tokens (an unambiguous anti-pattern). Advisory by design —
    the levers overlap, so this warns rather than hard-blocks.
    """
    d = directive.lower()
    if not diff_text:
        return None
    compute = _tokens_in(diff_text, _COMPUTE_TOKENS)
    memory = _tokens_in(diff_text, _MEMORY_TOKENS)
    if "memory-bound" in d or "memory bound" in d:
        if compute and not memory:
            return (f"PMC says MEMORY-bound but this edit only touches compute-axis "
                    f"knobs ({', '.join(sorted(compute))}). Target HBM traffic instead "
                    f"(occupancy/prefetch/LDS reuse).")
    elif ("compute-bound" in d or "compute bound" in d) and memory and not compute:
        return (f"PMC says COMPUTE-bound but this edit only touches memory-axis "
                f"knobs ({', '.join(sorted(memory))}). Reduce MFMA count instead "
                f"(tile shape / warp config).")
    return None


# ─── 1.3 Persistent tried-and-failed list ────────────────────────────────────

class TriedFailedLog:
    """Remembers measured failures and proven no-candidate search branches.

    History fed to the agent is a rolling window (last N); a config tried in
    iteration 3 and reverted can scroll out and be re-tried at iteration 12. This
    keeps a de-duplicated, persistent list surfaced in every iteration's prompt.
    """

    def __init__(self) -> None:
        self._entries: list[tuple[str, str, str]] = []

    def record(self, signature: str, reason: str, fingerprint: str = "") -> None:
        """Record one failed proposal.

        ``signature`` is human-readable prompt memory. ``fingerprint`` is an
        exact normalized diff identity used by the host admission gate. Keeping
        them separate avoids rejecting a genuinely different implementation
        merely because the model reused a broad rationale such as "reduce LDS".
        """
        entry = (signature, reason, fingerprint)
        if signature and entry not in self._entries:
            self._entries.append(entry)

    def repeated_diff_reason(self, fingerprint: str) -> str | None:
        """Return the prior failure reason for an exactly repeated candidate."""
        if not fingerprint:
            return None
        for _signature, reason, known in reversed(self._entries):
            if known and known == fingerprint:
                return reason
        return None

    def as_prompt_block(self, max_entries: int = 20) -> str:
        if not self._entries:
            return ""
        shown = self._entries[-max_entries:]
        return ("[ALREADY TRIED OR PROVEN CLOSED — require new evidence to reopen]\n"
                + "\n".join(f"  - {signature} — {reason}"
                            for signature, reason, _fingerprint in shown))

    def __len__(self) -> int:
        return len(self._entries)


def golden_lookup(
    golden: dict,
    operation: str,
    backend: str,
    shape: dict,
    gpu_target: str = "gfx950",
    dtype: str = "bf16",
) -> dict | None:
    """Exact-match lookup into the tuning DB golden table (Phase 2 warm-start anchor).

    Exact only (op|backend|gpu|dtype|shape) — never a similar-shape fallback — so the
    keep/revert bar is anchored to a trustworthy, reproducible known-good number.
    """
    if not (backend and shape):
        return None
    from kernel_agents.learning.tuning_db import golden_key
    return golden.get(golden_key(operation, backend, gpu_target, dtype, shape))


def change_signature(rationale: str, diff_text: str = "") -> str:
    """A short stable signature for a change, for dedup in the tried-failed log."""
    base = (rationale or "").strip().lower()
    # collapse whitespace + keep it short so near-identical rationales dedup
    sig = re.sub(r"\s+", " ", base)[:80]
    return sig or (diff_text.strip()[:80] if diff_text else "")


def diff_fingerprint(diff_text: str) -> str:
    """Stable identity for the source changes in a unified diff.

    File offsets and Git metadata are deliberately ignored, while signs,
    values, and source text are retained. This catches a literal replay after a
    revert without collapsing legitimate parameter-search points.
    """
    changed: list[str] = []
    for line in (diff_text or "").splitlines():
        if line.startswith(("+++", "---")):
            continue
        if line.startswith(("+", "-")):
            changed.append(line[0] + re.sub(r"\s+", " ", line[1:].strip()))
    if not changed:
        return ""
    payload = "\n".join(changed).encode()
    return hashlib.sha256(payload).hexdigest()[:20]
