# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Patch-only Codex adapter for token-lean kernel edits.

The normal Codex adapter lets the model inspect the checkout and edit files
directly.  Patch-only mode makes the boundary sharper: KernelForge host prepares
a bounded prompt, Codex returns a JSON ``patch_bundle`` with one unified diff,
and the host applies/validates that diff before the deterministic runner takes
over.
"""

from __future__ import annotations

import ast
import difflib
import json
import re
import shutil
import subprocess
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kernel_agents.config import Config
from kernel_agents.loop.gating import required_grounding_files
from kernel_agents.orchestrator.prompt_budget import (
    limit_text,
    production_quality_section,
)
from kernel_agents.pipeline.change_set import FilePatch, Lever, parse_patch_bundle, validate_change_set

if TYPE_CHECKING:
    from kernel_agents.tracker.usage import UsageAccumulator


_JSON_BLOCK = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_HUNK_HEADER = re.compile(
    r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@(.*?)(\r?\n)?$"
)
_BACKTICK_SYMBOL = re.compile(r"`([A-Za-z_]\w*)`")
_DEBUG_CALL = re.compile(
    r"\b(?:breakpoint|print|printf|console\.log|tl\.device_print)\s*\("
)
_UNFINISHED_MARKER = re.compile(
    r"\b(?:TODO|FIXME|XXX|NotImplementedError)\b",
    re.IGNORECASE,
)


@dataclass
class PatchOnlyEdit:
    path: str
    unified_diff: str = ""
    search: str = ""
    replace: str = ""
    rationale: str = ""
    rewrite_reason: str = ""


@dataclass(frozen=True)
class _FileSnapshot:
    exists: bool
    data: bytes = b""
    mode: int = 0


def _repo_root(path: str | Path) -> Path:
    path = Path(path).resolve()
    cwd = path if path.is_dir() else path.parent
    result = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    )
    return Path(result.stdout.strip()).resolve()


def _repo_relative(path: str | Path, root: Path) -> str:
    return str(Path(path).resolve().relative_to(root))


def _normalize_relative(path: str) -> str:
    candidate = Path(path)
    if candidate.is_absolute() or ".." in candidate.parts or not path.strip():
        raise ValueError(f"patch path must be a safe repo-relative path: {path!r}")
    return str(candidate)


def _diff_paths(unified_diff: str) -> set[str]:
    paths: set[str] = set()
    for line in unified_diff.splitlines():
        if line.startswith("diff --git "):
            parts = line.split()
            for value in parts[2:4]:
                if value.startswith(("a/", "b/")) and value != "/dev/null":
                    paths.add(value[2:])
        elif line.startswith(("--- ", "+++ ")):
            value = line[4:].strip().split("\t", 1)[0]
            if value.startswith(("a/", "b/")) and value != "/dev/null":
                paths.add(value[2:])
            elif value not in {"/dev/null"} and "/" in value:
                paths.add(value)
    return paths


def _normalize_unified_diff(path: str, unified_diff: str) -> str:
    """Make common patch-only diff forms acceptable to ``git apply``.

    Codex sometimes returns only a unified hunk even though the surrounding JSON
    already names the target path.  That is unambiguous in patch-only mode, so
    add the missing git headers host-side instead of spending another model turn
    for a formatting-only retry.
    """
    text = unified_diff.strip("\n")
    if text.lstrip().startswith("@@"):
        text = (
            f"diff --git a/{path} b/{path}\n"
            f"--- a/{path}\n"
            f"+++ b/{path}\n"
            f"{text}\n"
        )
    else:
        text = unified_diff
    return _recount_unified_diff_hunks(text)


def _recount_unified_diff_hunks(unified_diff: str) -> str:
    """Repair model-generated hunk counts without changing patch contents."""
    lines = unified_diff.splitlines(keepends=True)
    for index, line in enumerate(lines):
        match = _HUNK_HEADER.match(line)
        if match is None:
            continue
        end = index + 1
        while end < len(lines) and not lines[end].startswith(("@@ ", "diff --git ")):
            end += 1
        body = lines[index + 1 : end]
        old_count = sum(
            item.startswith((" ", "-")) and not item.startswith("--- ")
            for item in body
        )
        new_count = sum(
            item.startswith((" ", "+")) and not item.startswith("+++ ")
            for item in body
        )
        newline = match.group(4) or ""
        lines[index] = (
            f"@@ -{match.group(1)},{old_count} +{match.group(2)},{new_count} "
            f"@@{match.group(3)}{newline}"
        )
    return "".join(lines)


def _patch_json_objects(text: str) -> list[dict[str, Any]]:
    objects: list[dict[str, Any]] = []
    for match in _JSON_BLOCK.finditer(text):
        try:
            obj = json.loads(match.group(1))
        except (TypeError, ValueError):
            continue
        if isinstance(obj, dict):
            objects.append(obj)
    return objects


def _parse_patch_only_edits(text: str) -> list[PatchOnlyEdit]:
    edits: list[PatchOnlyEdit] = []
    for obj in _patch_json_objects(text):
        bundle = obj.get("patch_bundle")
        if not isinstance(bundle, list):
            continue
        parsed: list[PatchOnlyEdit] = []
        rationale = obj.get("rationale")
        for item in bundle:
            if not isinstance(item, dict) or not item.get("path"):
                continue
            parsed.append(
                PatchOnlyEdit(
                    path=str(item.get("path") or ""),
                    unified_diff=str(item.get("unified_diff") or ""),
                    search=str(item.get("search") or item.get("old") or ""),
                    replace=str(item.get("replace") or item.get("new") or ""),
                    rationale=str(rationale or item.get("rationale") or ""),
                    rewrite_reason=str(obj.get("rewrite_reason") or item.get("rewrite_reason") or ""),
                )
            )
        edits = parsed
    if edits:
        return edits
    return [
        PatchOnlyEdit(
            path=p.path,
            unified_diff=p.unified_diff,
            search="",
            replace="",
            rationale="",
            rewrite_reason="",
        )
        for p in parse_patch_bundle(text)
    ]


def _empty_patch_rationale(text: str) -> str | None:
    for obj in _patch_json_objects(text):
        bundle = obj.get("patch_bundle")
        if isinstance(bundle, list) and not bundle:
            rationale = str(obj.get("rationale") or "").strip()
            return rationale or "Codex proposed no patch"
    return None


def _changed_line_count(edit: PatchOnlyEdit) -> int:
    if edit.unified_diff:
        changed = 0
        for line in edit.unified_diff.splitlines():
            if line.startswith(("+++", "---")):
                continue
            if line.startswith(("+", "-")):
                changed += 1
        return changed
    matcher = difflib.SequenceMatcher(
        a=edit.search.splitlines(),
        b=edit.replace.splitlines(),
        autojunk=False,
    )
    return sum(
        (old_end - old_start) + (new_end - new_start)
        for tag, old_start, old_end, new_start, new_end in matcher.get_opcodes()
        if tag != "equal"
    )


def _added_edit_lines(edit: PatchOnlyEdit) -> list[str]:
    """Return only newly introduced lines, excluding diff metadata."""
    if edit.unified_diff:
        return [
            line[1:]
            for line in edit.unified_diff.splitlines()
            if line.startswith("+") and not line.startswith("+++")
        ]
    return [
        line[2:]
        for line in difflib.ndiff(
            edit.search.splitlines(),
            edit.replace.splitlines(),
        )
        if line.startswith("+ ")
    ]


def _production_quality_issues(edits: list[PatchOnlyEdit]) -> list[str]:
    """Find unambiguous development residue before touching the checkout."""
    issues: set[str] = set()
    for edit in edits:
        for line in _added_edit_lines(edit):
            if _UNFINISHED_MARKER.search(line):
                issues.add(f"{edit.path}: unfinished marker")
            if _DEBUG_CALL.search(line):
                issues.add(f"{edit.path}: debug call")
    return sorted(issues)


def _extra_patch_paths(config: Config, root: Path) -> list[str]:
    rels: list[str] = []
    for raw in (getattr(config, "codex_patch_only_extra_files", "") or "").split(","):
        value = raw.strip()
        if not value:
            continue
        path = Path(value)
        if path.is_absolute():
            try:
                value = str(path.resolve().relative_to(root))
            except ValueError as exc:
                raise ValueError(
                    f"extra patch-only file must be under repo root {root}: {value}"
                ) from exc
        rels.append(_normalize_relative(value))
    return rels


def _validate_patch_only_edits(
    edits: list[PatchOnlyEdit],
    kernel_rel: str,
    *,
    allowed_rels: set[str] | None = None,
    large_rewrite_lines: int = 0,
    force_search_replace: bool = False,
) -> list[PatchOnlyEdit]:
    allowed_rels = allowed_rels or {kernel_rel}
    patches = [
        FilePatch(path=edit.path, unified_diff=edit.unified_diff)
        for edit in edits
        if edit.unified_diff
    ]
    if patches:
        problems = validate_change_set(Lever(name="codex_patch_only", kind="change_set", patch_bundle=patches))
    else:
        problems = []
    if not edits:
        problems.append("patch-only mode requires at least one file patch")
    normalized: list[PatchOnlyEdit] = []
    for edit in edits:
        has_diff = bool(edit.unified_diff)
        # An exact replacement may intentionally delete the matched text, so
        # an empty replacement is valid whenever a non-empty search is present.
        has_search_replace = bool(edit.search)
        if has_diff == has_search_replace:
            problems.append(
                f"patch-only entry for {edit.path!r} must set exactly one of "
                "unified_diff or search/replace"
            )
        if force_search_replace and has_diff:
            problems.append(
                f"patch-only entry for {edit.path!r} used unified_diff while "
                "KERNEL_AGENTS_CODEX_PATCH_ONLY_FORCE_SEARCH_REPLACE is enabled"
            )
        try:
            patch_path = _normalize_relative(edit.path)
        except ValueError as exc:
            problems.append(str(exc))
            patch_path = edit.path
        if patch_path not in allowed_rels:
            problems.append(
                f"patch path {patch_path!r} is not allowed; expected one of "
                f"{sorted(allowed_rels)!r}"
            )
        diff_paths = _diff_paths(edit.unified_diff) if has_diff else set()
        if has_diff and diff_paths and diff_paths != {patch_path}:
            if allowed_rels == {kernel_rel}:
                problems.append(
                    f"unified diff touches {sorted(diff_paths)!r}; expected only "
                    f"{kernel_rel!r}"
                )
                continue
            problems.append(
                f"unified diff for {patch_path!r} touches {sorted(diff_paths)!r}; "
                "split multi-file patches into one bundle entry per file"
            )
        unified_diff = (
            _normalize_unified_diff(patch_path, edit.unified_diff)
            if has_diff
            else edit.unified_diff
        )
        normalized.append(PatchOnlyEdit(
            path=patch_path,
            unified_diff=unified_diff,
            search=edit.search,
            replace=edit.replace,
            rationale=edit.rationale,
            rewrite_reason=edit.rewrite_reason,
        ))
    if problems:
        raise RuntimeError("invalid patch-only response: " + "; ".join(problems))
    changed_lines = sum(_changed_line_count(edit) for edit in normalized)
    has_rewrite_reason = any(edit.rewrite_reason.strip() for edit in normalized)
    if large_rewrite_lines > 0 and changed_lines > large_rewrite_lines and not has_rewrite_reason:
        # A top-level rationale already records the model's intent.  Treat it as
        # the rewrite justification rather than spending another model turn on
        # a metadata-only retry; still reject unexplained large rewrites.
        fallback_reason = next(
            (edit.rationale.strip() for edit in normalized if edit.rationale.strip()),
            "",
        )
        if not fallback_reason:
            raise RuntimeError(
                f"invalid patch-only response: large rewrite ({changed_lines} changed lines) "
                "requires rewrite_reason or rationale"
            )
        normalized = [
            PatchOnlyEdit(
                path=edit.path,
                unified_diff=edit.unified_diff,
                search=edit.search,
                replace=edit.replace,
                rationale=edit.rationale,
                rewrite_reason=edit.rewrite_reason or fallback_reason,
            )
            for edit in normalized
        ]
    return normalized


def _parse_patch_only_responses(
    text: str,
    *,
    kernel_rel: str,
    allowed_rels: set[str] | None = None,
    large_rewrite_lines: int = 0,
    force_search_replace: bool = False,
) -> list[PatchOnlyEdit]:
    edits = _parse_patch_only_edits(text)
    return _validate_patch_only_edits(
        edits,
        kernel_rel,
        allowed_rels=allowed_rels,
        large_rewrite_lines=large_rewrite_lines,
        force_search_replace=force_search_replace,
    )


def parse_patch_only_response(
    text: str,
    *,
    kernel_rel: str,
    allowed_rels: set[str] | None = None,
    large_rewrite_lines: int = 0,
    force_search_replace: bool = False,
) -> PatchOnlyEdit:
    """Parse one patch-only edit.

    Kept for compatibility with the original single-file API. Multi-file callers
    use the internal list-returning helper.
    """
    edits = _parse_patch_only_responses(
        text,
        kernel_rel=kernel_rel,
        allowed_rels=allowed_rels,
        large_rewrite_lines=large_rewrite_lines,
        force_search_replace=force_search_replace,
    )
    if len(edits) != 1:
        raise RuntimeError(
            f"parse_patch_only_response expected one edit, got {len(edits)}"
        )
    return edits[0]


def _changed_paths(root: Path) -> set[str]:
    paths: set[str] = set()
    for args in (
        ["git", "diff", "--name-only", "-z"],
        ["git", "diff", "--cached", "--name-only", "-z"],
        ["git", "ls-files", "--others", "--exclude-standard", "-z"],
    ):
        result = subprocess.run(
            args, cwd=root, capture_output=True, text=True, check=True
        )
        paths.update(value for value in result.stdout.split("\0") if value)
    return paths


def _snapshot_files(root: Path, rels: set[str]) -> tuple[dict[str, _FileSnapshot], bytes]:
    snapshots: dict[str, _FileSnapshot] = {}
    for rel in rels:
        path = root / rel
        if path.is_symlink():
            raise RuntimeError(f"patch-only mode does not edit symlinks: {rel}")
        if path.exists() or path.is_symlink():
            snapshots[rel] = _FileSnapshot(True, path.read_bytes(), path.stat().st_mode)
        else:
            snapshots[rel] = _FileSnapshot(False)
    staged = subprocess.run(
        ["git", "diff", "--cached", "--binary", "--", *sorted(rels)],
        cwd=root,
        capture_output=True,
        check=True,
    ).stdout
    return snapshots, staged


def _restore_files(
    root: Path,
    snapshots: dict[str, _FileSnapshot],
    staged_diff: bytes,
) -> None:
    rels = sorted(snapshots)
    subprocess.run(
        ["git", "reset", "-q", "HEAD", "--", *rels],
        cwd=root,
        capture_output=True,
        check=False,
    )
    for rel, snapshot in snapshots.items():
        path = root / rel
        if snapshot.exists:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(snapshot.data)
            path.chmod(snapshot.mode)
        elif path.is_symlink() or path.is_file():
            path.unlink()
        elif path.is_dir():
            shutil.rmtree(path)
    if staged_diff:
        restored = subprocess.run(
            ["git", "apply", "--cached", "--whitespace=nowarn"],
            cwd=root,
            input=staged_diff,
            capture_output=True,
            check=False,
        )
        if restored.returncode:
            raise RuntimeError(
                "failed to restore pre-existing staged patch: "
                + restored.stderr.decode(errors="replace")[-400:]
            )


def _run_git_apply(root: Path, args: list[str], unified_diff: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        cwd=root,
        input=unified_diff,
        capture_output=True,
        text=True,
        check=False,
    )


def _apply_unified_diff(root: Path, kernel_rel: str, unified_diff: str) -> None:
    check_attempts = (
        ["git", "apply", "--check", "--whitespace=nowarn"],
        ["git", "apply", "--check", "--unidiff-zero", "--whitespace=nowarn"],
        ["git", "apply", "--check", "--3way", "--whitespace=nowarn"],
    )
    errors: list[str] = []
    checked_args: list[str] | None = None
    for args in check_attempts:
        result = _run_git_apply(root, args, unified_diff)
        if result.returncode == 0:
            checked_args = args
            break
        errors.append(f"{' '.join(args)}: {(result.stderr or result.stdout).strip()[-300:]}")
    if checked_args is None:
        raise RuntimeError("git apply failed: " + " | ".join(errors)[-600:])

    apply_args = ["git", "apply", "--whitespace=nowarn"]
    if "--3way" in checked_args:
        apply_args = ["git", "apply", "--3way", "--whitespace=nowarn"]
    elif "--unidiff-zero" in checked_args:
        apply_args = ["git", "apply", "--unidiff-zero", "--whitespace=nowarn"]
    target = root / kernel_rel
    existed = target.exists()
    before_source = target.read_bytes() if existed else b""
    result = _run_git_apply(root, apply_args, unified_diff)
    if result.returncode != 0:
        subprocess.run(
            ["git", "reset", "-q", "--", kernel_rel],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        if existed:
            target.write_bytes(before_source)
        elif target.exists():
            target.unlink()
        raise RuntimeError(
            f"{' '.join(apply_args)} failed: {(result.stderr or result.stdout).strip()[-500:]}"
        )


def apply_patch_only_response(
    text: str,
    *,
    kernel_path: str | Path,
    config: Config | None = None,
    large_rewrite_lines: int = 0,
) -> str:
    root = _repo_root(kernel_path)
    kernel_rel = _repo_relative(kernel_path, root)
    allowed = {kernel_rel}
    if config is not None:
        allowed.update(_extra_patch_paths(config, root))
    edits = _parse_patch_only_responses(
        text,
        kernel_rel=kernel_rel,
        allowed_rels=allowed,
        large_rewrite_lines=large_rewrite_lines,
        force_search_replace=bool(
            getattr(config, "codex_patch_only_force_search_replace", False)
        ),
    )
    quality_issues = _production_quality_issues(edits)
    if quality_issues:
        raise RuntimeError(
            "patch-only production quality gate rejected: "
            + "; ".join(quality_issues)
        )
    before = _changed_paths(root)
    if before:
        raise RuntimeError(
            "patch-only mode requires a clean workspace before apply; found "
            + ", ".join(sorted(before))
        )
    snapshots, staged_diff = _snapshot_files(root, allowed)
    try:
        for edit in edits:
            if edit.unified_diff:
                _apply_unified_diff(root, edit.path, edit.unified_diff)
            else:
                target = root / edit.path
                source = target.read_text(errors="replace")
                count = source.count(edit.search)
                if count != 1:
                    raise RuntimeError(
                        f"patch-only search text must match exactly once in {edit.path}; "
                        f"matched {count}"
                    )
                target.write_text(source.replace(edit.search, edit.replace, 1))
        after = _changed_paths(root)
        if after - allowed:
            raise RuntimeError(
                "patch-only diff escaped allowed files: "
                + ", ".join(sorted(after - allowed))
            )
        touched = sorted(after & allowed)
        if not touched:
            raise RuntimeError("patch-only diff applied no allowed-file change")
        return ", ".join(touched)
    except BaseException:
        _restore_files(root, snapshots, staged_diff)
        raise


def _high_signal_feedback(text: str, *, max_lines: int = 18) -> str:
    """Keep the compact facts that preserve optimization ability.

    Patch-only mode saves tokens by withholding long logs, but it must not lose
    the "do not repeat this" and "optimize this bottleneck" facts that make the
    next edit intelligent.  Preserve those labelled loop hints first, then a few
    recent iteration verdicts.
    """
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    priority_prefixes = (
        "[ALREADY TRIED",
        "[GATE]",
        "[PROFILER DIRECTIVE]",
        "[PROFILER EVIDENCE]",
        "[ROOFLINE]",
        "[SEARCH POLICY]",
        "[DIVERSIFY]",
        "[VALLEY-CROSSING]",
    )
    selected: list[str] = []
    for line in lines:
        if line.startswith(priority_prefixes) and line not in selected:
            selected.append(line[:500])
    for line in reversed(lines):
        if line.startswith("iter ") and line not in selected:
            selected.append(line[:500])
    for line in reversed(lines):
        if line.startswith("- ") and line not in selected:
            selected.append(line[:500])
    for line in lines:
        if len(selected) >= max_lines:
            break
        lower = line.lower()
        if any(
            word in lower
            for word in ("revert", "regress", "do not repeat", "failed", "not better")
        ) and line not in selected:
            selected.append(line[:500])
    return "\n".join(selected[:max_lines])


def _relevant_kernel_excerpt(source: str, program_md: str, max_chars: int) -> str:
    """Prefer task-named definitions over blind file head/tail truncation."""
    if len(source) <= max_chars:
        return source
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return _relevant_c_like_excerpt(source, program_md, max_chars)
    nodes: dict[str, ast.AST] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            nodes.setdefault(node.name, node)
    requested = list(dict.fromkeys(_BACKTICK_SYMBOL.findall(program_md)))
    requested.extend(
        name for name in nodes if name in program_md and name not in requested
    )
    if not requested:
        return limit_text(source, label="target kernel", max_chars=max_chars)
    selected = [(name, nodes[name]) for name in requested if name in nodes]
    if not selected:
        return limit_text(source, label="target kernel", max_chars=max_chars)
    # Include the next top-level definition: optimization tasks often name the
    # compiler but describe its unnamed dispatch/selector as the second edit.
    top_level = [
        node
        for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    selected_names = {name for name, _ in selected}
    for index, node in enumerate(top_level[:-1]):
        if node.name in selected_names:
            neighbor = top_level[index + 1]
            if neighbor.name not in selected_names:
                selected.append((neighbor.name, neighbor))
                selected_names.add(neighbor.name)

    lines = source.splitlines(keepends=True)
    prefix_budget = min(1200, max_chars // 5)
    prefix = limit_text(
        "".join(lines[:40]),
        label="module prelude",
        max_chars=prefix_budget,
    )
    definition_budget = max(400, (max_chars - len(prefix)) // len(selected))
    parts = [prefix]
    for name, node in selected:
        start = max(0, int(node.lineno) - 2)
        end = int(getattr(node, "end_lineno", node.lineno))
        definition = "".join(lines[start:end])
        parts.append(
            f"\n# task-relevant definition: {name}\n"
            + limit_text(
                definition,
                label=f"definition {name}",
                max_chars=definition_budget,
            )
        )
    excerpt = "".join(parts)
    return excerpt[:max_chars]


def _relevant_c_like_excerpt(source: str, program_md: str, max_chars: int) -> str:
    """Extract task-named C/C++/HIP definitions with balanced braces.

    Large generated HIP sources commonly place the active kernel in the middle
    of the file, where a head/tail truncation cannot expose it. Task cards can
    name the required symbols in backticks; this scanner keeps those complete
    definitions without pretending to be a full C++ parser.
    """
    requested = list(dict.fromkeys(_BACKTICK_SYMBOL.findall(program_md)))
    if not requested:
        return limit_text(source, label="target kernel", max_chars=max_chars)

    lines = source.splitlines(keepends=True)
    offsets: list[int] = []
    cursor = 0
    for line in lines:
        offsets.append(cursor)
        cursor += len(line)

    spans: list[tuple[str, int, int]] = []
    for symbol in requested:
        signature = re.compile(rf"\b{re.escape(symbol)}\s*(?:<[^;{{}}]*>)?\s*\(")
        for match in signature.finditer(source):
            brace = source.find("{", match.end())
            semicolon = source.find(";", match.end())
            if brace < 0 or (0 <= semicolon < brace):
                continue
            # A definition's opening brace should be near its signature. This
            # rejects call sites whose next brace belongs to a later statement.
            if brace - match.end() > 1200:
                continue
            depth = 0
            end = None
            for index in range(brace, len(source)):
                char = source[index]
                if char == "{":
                    depth += 1
                elif char == "}":
                    depth -= 1
                    if depth == 0:
                        end = index + 1
                        break
            if end is None:
                continue
            line_index = source.count("\n", 0, match.start())
            while line_index > 0 and lines[line_index - 1].lstrip().startswith(
                ("template", "__attribute__", "[[", "#pragma")
            ):
                line_index -= 1
            start = offsets[line_index] if offsets else 0
            spans.append((symbol, start, end))
            break

    if not spans:
        return limit_text(source, label="target kernel", max_chars=max_chars)

    prefix_budget = min(1200, max_chars // 6)
    parts = [
        limit_text(
            "".join(lines[:40]),
            label="module prelude",
            max_chars=prefix_budget,
        )
    ]
    definition_budget = max(800, (max_chars - len(parts[0])) // len(spans))
    for symbol, start, end in spans:
        parts.append(
            f"\n// task-relevant definition: {symbol}\n"
            + limit_text(
                source[start:end],
                label=f"definition {symbol}",
                max_chars=definition_budget,
            )
        )
    return "".join(parts)[:max_chars]


def target_kernel_excerpt(source: str, program_md: str, config: Config) -> str:
    """Keep a complete medium-sized target before symbol-aware compaction."""
    full_target_limit = max(
        config.codex_patch_only_max_kernel_chars,
        config.codex_patch_only_full_target_chars,
    )
    if len(source) <= full_target_limit:
        return source
    return _relevant_kernel_excerpt(
        source,
        program_md,
        config.codex_patch_only_max_kernel_chars,
    )


def _build_patch_prompt(
    config: Config,
    *,
    program_md: str,
    pre_task_context: str,
    kernel_path: str | Path,
    experiment_history: str,
    grounding_context: str = "",
) -> str:
    root = _repo_root(kernel_path)
    kernel_rel = _repo_relative(kernel_path, root)
    extra_rels = _extra_patch_paths(config, root)
    allowed_rels = [kernel_rel, *[p for p in extra_rels if p != kernel_rel]]
    kernel_text = Path(kernel_path).read_text(errors="replace")
    kernel_excerpt = target_kernel_excerpt(kernel_text, program_md, config)
    related_sections: list[str] = []
    for rel in extra_rels:
        path = root / rel
        if not path.exists() or rel == kernel_rel:
            continue
        excerpt = _relevant_kernel_excerpt(
            path.read_text(errors="replace"),
            program_md,
            config.codex_patch_only_max_kernel_chars,
        )
        related_sections.append(f"## Related editable file: {rel}\n```text\n{excerpt}\n```")
    related_text = "\n\n".join(related_sections)
    feedback = _high_signal_feedback(
        "\n".join(part for part in (pre_task_context, experiment_history) if part)
    )
    feedback = limit_text(
        feedback,
        label="performance feedback",
        max_chars=config.codex_patch_only_max_feedback_chars,
    )
    force_search_replace = bool(config.codex_patch_only_force_search_replace)
    if force_search_replace:
        response_examples = (
            f'{{"patch_bundle":[{{"path":"{kernel_rel}",'
            '"search":"<exact old text>","replace":"<exact new text>"}}],'
            '"rationale":"<one sentence>","rewrite_reason":"<required only for large rewrites>"}}'
        )
        edit_rule = (
            "- unified_diff is disabled for this run. Use exact search/replace only,\n"
            "  or return an empty patch_bundle if exact replacement is not safe."
        )
        fallback_rule = (
            "- For search/replace, the search string must be copied verbatim from the Target\n"
            "  kernel excerpt. If the exact old text is not present, return an empty\n"
            "  patch_bundle."
        )
    else:
        response_examples = (
            f'{{"patch_bundle":[{{"path":"{kernel_rel}",'
            '"unified_diff":"<git apply-able unified diff>"}}],'
            '"rationale":"<one sentence>","rewrite_reason":"<required only for large rewrites>"}}\n\n'
            "If you are not certain you can produce a valid unified diff, use exact search/replace instead:\n"
            f'{{"patch_bundle":[{{"path":"{kernel_rel}",'
            '"search":"<exact old text>","replace":"<exact new text>"}}],'
            '"rationale":"<one sentence>","rewrite_reason":"<required only for large rewrites>"}}'
        )
        edit_rule = (
            "- Use unified_diff or exact search/replace only; do not return full-file new_content.\n"
            "- Prefer exact search/replace for small local edits; use unified_diff only when\n"
            "  the diff has complete git-style headers and enough copied context to apply."
        )
        fallback_rule = (
            "- For search/replace, the search string must be copied verbatim from the Target\n"
            "  kernel excerpt. If the exact old text is not present, use unified_diff or\n"
            "  return an empty patch_bundle."
        )
    return f"""\
You are KernelForge's patch-only kernel editor.

Return exactly one fenced ```json block and no prose outside it:
{response_examples}

Rules:
- Do not run shell commands, tests, benchmarks, profilers, Docker, git, or package tools.
- Touch only these allowed files: {", ".join(allowed_rels)}
- For multi-file changes, return one patch_bundle entry per file; each unified
  diff must touch only its own `path`.
{edit_rule}
- If Program text conflicts with Recent feedback or the Target kernel excerpt,
  trust the Target kernel and Recent feedback. Do not make a guard-only edit
  from stale Program evidence when the current excerpt no longer contains that
  guard.
{fallback_rule}
- Preserve numerics and public API unless the task explicitly says otherwise.
- Make one logical performance edit.
- Treat Recent feedback as binding: do not repeat hard negatives or reverted levers.
- If you cannot propose a new non-repeated lever from this evidence, return an empty
  patch_bundle instead of making a cosmetic or repeated edit.
- A large rewrite is allowed when required, but must include a concrete rewrite_reason.
- Keep rationale to one concise sentence; KernelForge records long findings outside
  the model turn.
{production_quality_section()}

## Program
{program_md}

## Recent feedback
{feedback or "(none)"}

## Backend hazards (host-provided, binding)
{grounding_context or "(no backend-specific hazard files installed)"}

## Target kernel: {kernel_rel}
```text
{kernel_excerpt}
```

{related_text}

Before responding, reread the proposed diff against the Production code quality checklist.
"""


def make_codex_patch_only_agent_fn(
    config: Config,
    program_md: str,
    fellow_name: str = "triton-fellow",
    pre_task_context: str = "",
    usage: UsageAccumulator | None = None,
    usage_label: str = "patch_builder",
) -> Callable[[str, str], Awaitable[str]]:
    backend = fellow_name.removesuffix("-fellow")
    grounding_paths = required_grounding_files(backend, config.knowledge_dir)
    grounding_context = "\n\n".join(
        f"### {path.name}\n{path.read_text(errors='replace')}"
        for path in grounding_paths
    )

    async def agent_fn(kernel_path: str, experiment_history: str) -> str:
        from kernel_agents.orchestrator.codex import run_codex_exec

        agent_fn.last_rewrite_reason = ""
        prompt = _build_patch_prompt(
            config,
            program_md=program_md,
            pre_task_context=pre_task_context,
            kernel_path=kernel_path,
            experiment_history=experiment_history,
            grounding_context=grounding_context,
        )
        result = await run_codex_exec(
            prompt,
            cwd=str(_repo_root(kernel_path)),
            model=config.codex_model,
            cli_path=config.codex_cli,
            timeout_sec=config.codex_timeout_sec,
            sandbox="read-only",
            restrict_tmp=True,
            usage=usage,
            usage_label=usage_label,
        )
        if result.commands:
            raise RuntimeError(
                "patch-only Codex turn used shell commands: "
                + "; ".join(command[:120] for command in result.commands[:3])
            )
        empty_rationale = _empty_patch_rationale(result.final_text)
        if empty_rationale is not None:
            return empty_rationale[:200]
        kernel_rel = _repo_relative(kernel_path, _repo_root(kernel_path))
        allowed_rels = {kernel_rel}
        allowed_rels.update(_extra_patch_paths(config, _repo_root(kernel_path)))
        parsed_edits = _parse_patch_only_responses(
            result.final_text,
            kernel_rel=kernel_rel,
            allowed_rels=allowed_rels,
            large_rewrite_lines=config.codex_patch_only_large_rewrite_lines,
            force_search_replace=config.codex_patch_only_force_search_replace,
        )
        apply_patch_only_response(
            result.final_text,
            kernel_path=kernel_path,
            config=config,
            large_rewrite_lines=config.codex_patch_only_large_rewrite_lines,
        )
        rationale = next(
            (edit.rationale for edit in parsed_edits if edit.rationale),
            "Codex returned a patch-only diff",
        )
        agent_fn.last_rewrite_reason = next(
            (
                edit.rewrite_reason.strip()
                for edit in parsed_edits
                if edit.rewrite_reason.strip()
            ),
            "",
        )
        return rationale[:200]

    # Patch-only agents cannot use shell/read tools. The host injects the full
    # required hazard files above, which is equivalent grounding for the loop gate.
    agent_fn.reads_this_call = [str(path) for path in grounding_paths]
    agent_fn.last_rewrite_reason = ""
    return agent_fn


__all__ = [
    "apply_patch_only_response",
    "make_codex_patch_only_agent_fn",
    "parse_patch_only_response",
]
