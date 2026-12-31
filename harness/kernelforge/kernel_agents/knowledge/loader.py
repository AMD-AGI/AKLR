# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Knowledge base loader — reads markdown files and injects into system prompts.

The knowledge base is organised into three tiers (see ``knowledge_base/MANIFEST.md``):

  1. Injected knowledge — flat ``*.md`` files directly under a backend dir
     (``shared/`` + one of ``KNOWLEDGE_BACKENDS``). These are surfaced to a
     fellow's system prompt via :func:`build_knowledge_index`. This loader only
     reads the *top level* of each dir, so injected knowledge MUST be flat.
  2. Reference corpus — the ``reference/`` subtree (ISA extracts, disassembly,
     vendored skill packs). Never auto-injected; a fellow reaches it with the
     ``Read``/``Grep`` tools on demand. :func:`build_knowledge_index` emits a
     one-line pointer so the corpus stays discoverable.
  3. Machine state — ``skills/`` (evolved-skill JSON) and ``tuning_db/``
     (config→perf state). Owned by the learning subsystem, not this loader.

The :data:`KNOWLEDGE_BACKENDS` / :data:`NON_KNOWLEDGE_DIRS` constants make that
split explicit so ``reference/``, ``skills/`` and ``tuning_db/`` are never
accidentally injected as prose knowledge, and so tests can assert the layout.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

# Default knowledge base location (sibling to kernel_agents/)
_DEFAULT_KB_DIR = Path(__file__).resolve().parent.parent.parent / "knowledge_base"

# Backend dirs whose top-level ``*.md`` files are injectable knowledge.
# ``shared/`` is loaded alongside every backend and is intentionally not listed
# here (it is not a backend); use :data:`KNOWLEDGE_DIRS` for "everything that
# holds injectable markdown".
KNOWLEDGE_BACKENDS: tuple[str, ...] = ("flydsl", "hip", "triton")

# The shared bucket injected into every fellow, plus the per-backend buckets.
KNOWLEDGE_DIRS: tuple[str, ...] = ("shared", *KNOWLEDGE_BACKENDS)

# Top-level dir holding the on-demand reference corpus (never auto-injected).
REFERENCE_DIR: str = "reference"

# Top-level dirs under knowledge_base/ that are NOT prompt-injected markdown.
# Kept out of :func:`load_knowledge`'s all-dirs scan so a stray ``*.md`` dropped
# into e.g. ``skills/`` never leaks into a system prompt. ``skills_pack`` is listed
# defensively — the rocm-docs pack is no longer vendored in-tree (library skills come
# from the workspace checkout / upstream fetch), but this keeps the loader correct if
# an operator drops an external pack here.
NON_KNOWLEDGE_DIRS: frozenset[str] = frozenset(
    {REFERENCE_DIR, "skills", "skills_pack", "tuning_db"}
)


@lru_cache(maxsize=128)
def _read_file_cached(path: Path, mtime: float) -> str:
    return path.read_text(encoding="utf-8")


def _read_file(path: Path) -> str:
    """Read a file with mtime-aware caching (edits invalidate; no stale content)."""
    try:
        mtime = path.stat().st_mtime
    except OSError:
        mtime = 0.0
    return _read_file_cached(path, mtime)


def load_knowledge(
    kb_dir: str | Path | None = None,
    subdirs: list[str] | None = None,
) -> dict[str, str]:
    """Load knowledge base markdown files (top-level ``*.md`` per dir).

    Args:
        kb_dir: Root of knowledge base. Defaults to project's knowledge_base/.
        subdirs: Specific subdirectories to load. If None, loads every
            knowledge dir, skipping :data:`NON_KNOWLEDGE_DIRS` (reference/
            corpus + machine-state dirs).

    Returns:
        Dict mapping "subdir/filename" to file content.
    """
    kb_path = Path(kb_dir) if kb_dir else _DEFAULT_KB_DIR
    if not kb_path.exists():
        return {}

    if subdirs:
        dirs_to_scan = [kb_path / sd for sd in subdirs if (kb_path / sd).exists()]
    else:
        dirs_to_scan = [
            d for d in sorted(kb_path.iterdir())
            if d.is_dir() and d.name not in NON_KNOWLEDGE_DIRS
        ]

    result = {}
    for subdir in dirs_to_scan:
        for md_file in sorted(subdir.glob("*.md")):
            key = f"{subdir.name}/{md_file.stem}"
            result[key] = _read_file(md_file)

    return result


def load_knowledge_for_backend(
    backend: str,
    kb_dir: str | Path | None = None,
) -> str:
    """Load shared + backend-specific knowledge as a single formatted string.

    This is what gets injected into a fellow agent's system prompt.
    """
    kb = load_knowledge(kb_dir, subdirs=["shared", backend])

    sections = []
    for key in sorted(kb.keys()):
        category, name = key.split("/", 1)
        sections.append(f"## [{category}] {name}\n\n{kb[key]}")

    return "\n\n---\n\n".join(sections)


# High-value searchable terms — if present in a file, surfaced in the index so an
# agent grepping the (titles-only) index for "fp8" / "BLOCK_M" finds the right file.
_INDEX_HAZARD_VOCAB: tuple[str, ...] = (
    "fp8", "e4m3", "fnuz", "mxfp4", "mxfp8", "block_m", "block_n", "occupancy",
    "vgpr", "lds", "wpe", "waves_per_eu", "num_stages", "snr", "sparse", "mfma",
    "roofline", "wait/mfma", "preshuffle", "transpose", "ds_read", "cbsz", "blgp",
)


def _index_keywords(path: Path, max_h2: int = 6) -> str:
    """Compact per-file keyword hint: H2 section names + matched hazard terms.

    Titles-only indexing hides the actual hazards (which live in H2s like
    "Data Corruption Traps"). This makes them string-matchable in the index.
    """
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""
    low = text.lower()
    h2 = [ln.strip()[3:].strip() for ln in text.splitlines()
          if ln.strip().startswith("## ")][:max_h2]
    hits = [t for t in _INDEX_HAZARD_VOCAB if t in low]
    parts = []
    if h2:
        parts.append("§ " + " · ".join(h2))
    if hits:
        parts.append("kw: " + " ".join(dict.fromkeys(hits)))
    return "  |  ".join(parts)


def _first_h1_title(path: Path) -> str:
    """Return the first H1 heading of a markdown file, or the file stem."""
    try:
        with open(path, encoding="utf-8") as fp:
            for line in fp:
                s = line.strip()
                if s.startswith("# ") and not s.startswith("##"):
                    return s[2:].strip()
                if s.startswith("#"):
                    continue
                if s:
                    break
    except OSError:
        return path.stem
    return path.stem


@lru_cache(maxsize=8)
def _reference_pointer_cached(ref_root: Path, mtime: float) -> tuple[str, ...]:
    """Compute the reference-corpus pointer block. Cached per (dir, mtime) so the
    per-fellow build_knowledge_index calls don't re-stat thousands of ISA/disasm
    files every time; recomputed only when the reference/ dir changes."""
    lines = ["## reference/ (large corpus — Grep/Read on demand, never bulk-loaded)"]
    for sub in sorted(p for p in ref_root.iterdir() if p.is_dir()):
        files = [f for f in sub.rglob("*") if f.is_file()]
        nbytes = sum(f.stat().st_size for f in files)
        lines.append(f"  - {sub}/  ({len(files)} files, {nbytes:,} B)")
    lines.append("")
    return tuple(lines)


def _reference_pointer(kb_path: Path) -> list[str]:
    """One compact block pointing at the on-demand reference corpus (cached)."""
    ref_root = kb_path / REFERENCE_DIR
    if not ref_root.is_dir():
        return []
    try:
        mtime = ref_root.stat().st_mtime
    except OSError:
        mtime = 0.0
    return list(_reference_pointer_cached(ref_root, mtime))


def build_knowledge_index(
    backend: str,
    kb_dir: str | Path | None = None,
) -> str:
    """Build a compact KB index — absolute paths + sizes + H1 titles.

    Injected into fellow system prompts instead of the full KB contents.
    The fellow uses the Read tool to fetch a specific file when relevant.
    Cuts ~5-27k tokens per fellow session depending on backend.
    """
    kb_path = Path(kb_dir) if kb_dir else _DEFAULT_KB_DIR
    if not kb_path.exists():
        return ""

    subdirs = ["shared"] if backend == "shared" else ["shared", backend]

    lines = [
        "# Knowledge base (index only — full content is on disk)",
        "",
        "Each entry shows the file, its H2 sections (§) and searchable keywords (kw:).",
        "**ALWAYS Read the backend `pitfalls.md` and `shared/gpu_arch_gfx950.md`",
        "before your first edit** — their hazards (silent-corruption / occupancy /",
        "quantization traps) are exactly the knowledge you can't judge relevant until",
        "after you've read them. For everything else, `Read` a file when its § / kw",
        "matches your current problem.",
        "",
    ]
    total_files = 0
    total_bytes = 0
    for sd in subdirs:
        subdir = kb_path / sd
        if not subdir.exists():
            continue
        md_files = sorted(subdir.glob("*.md"))
        if not md_files:
            continue
        lines.append(f"## {sd}/")
        for f in md_files:
            size = f.stat().st_size
            total_bytes += size
            total_files += 1
            title = _first_h1_title(f)
            kw = _index_keywords(f)
            lines.append(f"  - {f}  ({size:,} B) — {title}")
            if kw:
                lines.append(f"      {kw}")
        lines.append("")
    lines.extend(_reference_pointer(kb_path))
    lines.append(
        f"[index: {total_files} file(s), {total_bytes:,} B of detail available via Read]"
    )
    return "\n".join(lines).rstrip()


# ─── Structure audit ────────────────────────────────────────────────────────
# Used by tests and the `kernel-agents knowledge --audit` command to enforce the
# three-tier layout and catch the "file on disk but unreachable by the loader"
# drift that this module previously suffered from.

@dataclass
class KnowledgeAudit:
    """Result of :func:`audit_knowledge_base`."""

    # backend/shared dir name -> sorted list of injectable *.md stems
    backends: dict[str, list[str]] = field(default_factory=dict)
    # reference subtree name -> (file_count, byte_total)
    reference: dict[str, tuple[int, int]] = field(default_factory=dict)
    # files inside an injected dir that the loader can NOT see (nested, or
    # a non-.md at the top level). MUST stay empty — injected dirs are flat *.md.
    orphans: list[str] = field(default_factory=list)
    # dirs present under knowledge_base/ that we don't recognise at all.
    unknown_dirs: list[str] = field(default_factory=list)

    @property
    def reachable_md_count(self) -> int:
        return sum(len(v) for v in self.backends.values())


def audit_knowledge_base(kb_dir: str | Path | None = None) -> KnowledgeAudit:
    """Walk the knowledge base and classify every file against the tiers.

    An injected dir (``shared/`` or a :data:`KNOWLEDGE_BACKENDS` entry) is
    expected to contain ONLY flat ``*.md``. Anything else there is an "orphan"
    — content the loader silently ignores — and is the exact failure mode the
    layout is meant to prevent.
    """
    kb_path = Path(kb_dir) if kb_dir else _DEFAULT_KB_DIR
    audit = KnowledgeAudit()
    if not kb_path.exists():
        return audit

    for d in sorted(kb_path.iterdir()):
        if not d.is_dir():
            continue
        name = d.name
        if name in KNOWLEDGE_DIRS:
            stems = []
            for f in sorted(d.rglob("*")):
                if not f.is_file():
                    continue
                rel = f.relative_to(d)
                # Reachable only if a flat top-level *.md.
                if len(rel.parts) == 1 and f.suffix == ".md":
                    stems.append(f.stem)
                else:
                    audit.orphans.append(str(f.relative_to(kb_path)))
            audit.backends[name] = stems
        elif name == REFERENCE_DIR:
            for sub in sorted(d.iterdir()):
                if sub.is_dir():
                    files = [f for f in sub.rglob("*") if f.is_file()]
                    audit.reference[sub.name] = (
                        len(files), sum(f.stat().st_size for f in files)
                    )
        elif name in NON_KNOWLEDGE_DIRS:
            continue
        else:
            audit.unknown_dirs.append(name)

    return audit
