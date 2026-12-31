# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Skill loader — exposes rocm-docs-markdown skill packs to fellow prompts.

Each backend maps to a `<backend>_skill/` directory inside `skills_dir`.
The fellow's system prompt gets the SKILL.md verbatim plus a grep-friendly
directory listing of `references/`. The fellow uses Read/Grep tools to pull
specific pages on demand — full docs (hundreds of pages per skill) never get
inlined.
"""

from __future__ import annotations

from pathlib import Path

# Map fellow backend → skill directory name under skills_dir.
BACKEND_SKILL_DIR: dict[str, str] = {
    "hip": "hip_skill",
    "triton": "triton_amd_skill",
    "flydsl": "flydsl_skill",
}


def _list_references(refs_dir: Path, max_entries: int = 80) -> list[str]:
    """Return a compact listing of the references/ tree.

    For small trees (≤ max_entries .md files): full listing with file sizes.
    For large trees: top-level directory summary with file counts + byte totals,
    plus a pointer to the per-subtree INDEX.md for navigation. This keeps
    the always-loaded fellow prompt bounded in size.
    """
    if not refs_dir.exists():
        return []

    all_md: list[tuple[Path, int]] = []
    for md in sorted(refs_dir.rglob("*.md")):
        if md.name == "INDEX.md":
            continue
        try:
            all_md.append((md, md.stat().st_size))
        except OSError:
            continue

    root = refs_dir.parent

    if len(all_md) <= max_entries:
        # Small tree — list everything
        return [
            f"  - {md.relative_to(root).as_posix()}  ({size:,} B)"
            for md, size in all_md
        ]

    # Large tree — summarize by top-level subdirectory under references/
    buckets: dict[str, list[tuple[Path, int]]] = {}
    for md, size in all_md:
        rel = md.relative_to(refs_dir)
        bucket_key = rel.parts[0] if len(rel.parts) > 1 else "<root>"
        buckets.setdefault(bucket_key, []).append((md, size))

    lines = [
        (f"  [{len(all_md)} markdown files total — summarized by directory to "
        f"save prompt tokens; use Read + Grep to navigate]")
    ]
    for bucket, items in sorted(buckets.items()):
        total_bytes = sum(s for _, s in items)
        sub_rel = (refs_dir / bucket).relative_to(root)
        lines.append(
            f"  - {sub_rel.as_posix()}/  —  {len(items)} files, {total_bytes:,} B"
        )
        # Show up to 5 example entries per directory
        for md, size in items[:5]:
            lines.append(f"      · {md.relative_to(root).as_posix()}  ({size:,} B)")
        if len(items) > 5:
            lines.append(f"      · ... and {len(items) - 5} more")

    # Point at INDEX.md files if present
    indexes = sorted(refs_dir.rglob("INDEX.md"))
    if indexes:
        lines.append("")
        lines.append("  Full TOC in:")
        for idx in indexes[:5]:
            lines.append(f"    · {idx.relative_to(root).as_posix()}")
    return lines


def build_skill_context(
    backend: str,
    skills_dir: str | Path | None,
) -> str:
    """Build the `<skill>` section to splice into a fellow's system prompt.

    Loads the skill's SKILL.md (full body, small by design — ≤ ~10 KB) and
    appends a directory listing of references/. The fellow is expected to
    use Read/Grep tools to load specific reference pages on demand.

    Returns an empty string if the skill is not available.
    """
    if not skills_dir:
        return ""
    skills_root = Path(skills_dir)
    skill_name = BACKEND_SKILL_DIR.get(backend)
    if not skill_name:
        return ""

    skill_dir = skills_root / skill_name
    skill_md = skill_dir / "SKILL.md"
    if not skill_md.exists():
        return ""

    try:
        skill_body = skill_md.read_text(encoding="utf-8")
    except OSError:
        return ""

    refs_dir = skill_dir / "references"
    listing = _list_references(refs_dir)

    parts = [
        f"# Skill: {backend} (loaded from {skill_dir})",
        "",
        skill_body.strip(),
    ]
    if listing:
        parts += [
            "",
            "## Reference files available for `Read` / `Grep`",
            "",
            *listing,
            "",
            f"(tip: `grep -rn '<term>' {refs_dir}` to search all docs)",
        ]
    return "\n".join(parts)


# ─── Workspace-native skill discovery ────────────────────────────────────────
# The libraries a fellow works on (FlyDSL, Triton, …) ship their OWN agent
# knowledge in-repo: `.claude/skills/`, `AGENTS.md`, `CLAUDE.md`, `docs/`. Because
# it ships WITH the checkout, it is always version-matched and upstream-maintained
# — strictly better than a static KB mirror for anything the repo documents itself.
# This scans the live workspace and surfaces that knowledge as an index (SKILL.md
# read / dirs grepped on demand — never bulk-inlined).

# Bounded glob depths: repo root, one level down (multi-repo workspaces), two
# levels down (submodules under 3rdparty/).
_CLAUDE_SKILL_GLOBS = (
    ".claude/skills/*/SKILL.md",
    "*/.claude/skills/*/SKILL.md",
    "*/*/.claude/skills/*/SKILL.md",
)
_AGENT_DOC_GLOBS = ("AGENTS.md", "CLAUDE.md", "*/AGENTS.md", "*/CLAUDE.md")


def _skill_description(skill_md: Path) -> str:
    """Best one-line description of a skill: YAML frontmatter `description:` else H1/first line."""
    try:
        lines = skill_md.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return ""
    in_fm = False
    for i, raw in enumerate(lines[:40]):
        s = raw.strip()
        if i == 0 and s == "---":
            in_fm = True
            continue
        if in_fm:
            if s == "---":
                in_fm = False
                continue
            if s.lower().startswith("description:"):
                return s.split(":", 1)[1].strip().strip('"').strip("'")[:160]
            continue
        if s.startswith("# "):
            return s[2:].strip()[:160]
        if s and not s.startswith("#"):
            return s[:160]
    return ""


def build_workspace_skill_context(
    workspace_dir: str | Path | None,
    max_skills: int = 60,
) -> str:
    """Index the workspace checkout's own `.claude/skills/`, `AGENTS.md`, `docs/`.

    Returns a compact, always-version-matched block to splice into a fellow's
    prompt, or "" when no workspace / no in-repo knowledge is present.
    """
    if not workspace_dir:
        return ""
    root = Path(workspace_dir)
    if not root.is_dir():
        return ""

    skills: list[tuple[str, str]] = []  # (repo-relative skill dir, description)
    seen: set[Path] = set()
    for pattern in _CLAUDE_SKILL_GLOBS:
        for skill_md in root.glob(pattern):
            sd = skill_md.parent
            if sd in seen:
                continue
            seen.add(sd)
            try:
                rel = sd.relative_to(root).as_posix()
            except ValueError:
                rel = str(sd)
            skills.append((rel, _skill_description(skill_md)))
            if len(skills) >= max_skills:
                break
        if len(skills) >= max_skills:
            break

    agent_docs: list[str] = []
    for pattern in _AGENT_DOC_GLOBS:
        for f in root.glob(pattern):
            if f.is_file():
                try:
                    agent_docs.append(f.relative_to(root).as_posix())
                except ValueError:
                    agent_docs.append(str(f))
    docs_dirs = [
        d.relative_to(root).as_posix()
        for d in list(root.glob("docs")) + list(root.glob("*/docs"))
        if d.is_dir()
    ]

    if not (skills or agent_docs or docs_dirs):
        return ""

    lines = [
        f"# Workspace-native knowledge (version-matched to your checkout at {root})",
        "",
        "These ship WITH the code you are optimizing, so they are always the right",
        "version and are maintained upstream. **Prefer them over any static KB",
        "description of the same library.** `Read` a SKILL.md when its topic matches;",
        "`Grep` the source for exact locations — the checkout is the source of truth.",
        "",
    ]
    if skills:
        lines.append(f"## In-repo skills ({len(skills)}) — `<dir>/SKILL.md`")
        for rel, desc in sorted(skills):
            lines.append(f"  - {rel}" + (f" — {desc}" if desc else ""))
        lines.append("")
    if agent_docs:
        lines.append("## Agent docs: " + ", ".join(sorted(set(agent_docs))))
    if docs_dirs:
        lines.append("## Docs trees (grep for topics): " + ", ".join(sorted(set(docs_dirs))))
    lines.append("")
    lines.append(f"(tip: `grep -rn '<symbol>' {root}` beats any stored file:line map.)")
    return "\n".join(lines).rstrip()


def build_fellow_skill_context(
    backend: str,
    skills_dir: str | Path | None,
    workspace_dir: str | Path | None,
    upstream_cache_dir: str | Path | None = None,
) -> str:
    """Skill context for a fellow, in strict freshness precedence:

      1. **workspace checkout** — its own `.claude/skills` (version-matched — best)
      2. **upstream fetch cache** — the library's own skills pulled fresh from its
         upstream repo (`kernel-agents skills sync`), when a checkout isn't present
      3. **external pack** via `$KERNEL_AGENTS_SKILLS_DIR` — optional offline last resort

    Each tier is skipped when empty, so the freshest available source wins and the
    static pack is used only when there is neither a checkout nor a synced upstream.
    """
    workspace = build_workspace_skill_context(workspace_dir)
    if workspace:
        return workspace

    from kernel_agents.knowledge.upstream_skills import cached_upstream_dir
    cached = cached_upstream_dir(backend, upstream_cache_dir)
    if cached:
        ctx = build_workspace_skill_context(cached)
        if ctx:
            return ctx

    return build_skill_context(backend, skills_dir)


def skill_status(skills_dir: str | Path | None) -> dict[str, dict[str, object]]:
    """Summarize which skills are present on disk (used by `kernel-agents status`)."""
    out: dict[str, dict[str, object]] = {}
    if not skills_dir:
        return out
    root = Path(skills_dir)
    if not root.exists():
        return out
    for backend, skill_name in BACKEND_SKILL_DIR.items():
        skill_dir = root / skill_name
        skill_md = skill_dir / "SKILL.md"
        refs = skill_dir / "references"
        n_refs = sum(1 for _ in refs.rglob("*.md")) if refs.exists() else 0
        out[backend] = {
            "skill_dir": str(skill_dir),
            "skill_md_present": skill_md.exists(),
            "reference_files": n_refs,
        }
    return out
