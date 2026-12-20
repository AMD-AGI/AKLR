# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Native Codex CLI adapter for KernelForge agent workflows.

The adapter intentionally targets the stable, non-interactive ``codex exec``
surface instead of scraping the interactive TUI.  Each invocation:

* sends the prompt over stdin (so large task/knowledge context is not exposed in
  process listings),
* defaults to ``workspace-write`` access, with an explicit isolated-container
  override for GPU device access,
* disables interactive approval requests (they cannot be answered in a batch
  campaign),
* consumes JSONL events for final text, usage, failures, and grounding evidence,
* uses an ephemeral Codex thread.

Claude remains the default provider; this adapter never launches the Claude SDK.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import fcntl
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import signal
import socket
import stat
import statistics
import subprocess
import sys
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from kernel_agents.config import Config
from kernel_agents.loop.gating import (
    diff_fingerprint,
    grounding_gaps,
    required_grounding_files,
)
from kernel_agents.orchestrator.errors import SDKErrorKind, SDKResultError, error_for
from kernel_agents.orchestrator.prompt_budget import (
    apply_lean_prompt_budget,
    lean_policy_section,
    limit_text,
    production_quality_section,
)
from kernel_agents.pipeline.kernel_roofline import analyze_kernel_task, compact_summary
from kernel_agents.pipeline.roofline_gap import build_roofline_gap_distribution

if TYPE_CHECKING:
    from kernel_agents.tracker.usage import UsageAccumulator


class _CodexConfigError(ValueError):
    """Invalid user-supplied Codex campaign configuration."""


class _CodexStateError(RuntimeError):
    """Invalid or inconsistent persisted Codex campaign state."""

_KB_PATH_RE = re.compile(
    r"(?:/|(?:\.\.?/))?(?:[\w@.+~-]+/)*knowledge_base/"
    r"(?:[\w@.+~-]+/)*[\w@.+~-]+"
)
_GROUNDING_ITEM_TYPES = {
    "command_execution",
    "mcp_tool_call",
    "dynamic_tool_call",
}
_CODEX_SANDBOX_MODES = {"read-only", "workspace-write", "danger-full-access"}
_CODEX_MAX_YAML_BYTES = 8 * 1024 * 1024
_CODEX_MAX_YAML_NODES = 50_000
_CODEX_MAX_YAML_DEPTH = 100
_CODEX_MAX_CONTROLLER_JSON_BYTES = 8 * 1024 * 1024
_CODEX_MAX_ARTIFACT_BYTES = 64 * 1024 * 1024
_CODEX_SUPERVISOR_SOURCE = Path(__file__).with_name("_codex_supervisor.py").read_bytes()
_CODEX_SUPERVISOR_TIMEOUT_EXIT = 124
_CODEX_SUPERVISOR_FAILURE_EXIT = 125
_CODEX_SUPERVISOR_GRACE_SEC = 10
# Stable Linux UAPI values from include/uapi/linux/fcntl.h. Some Python builds
# expose memfd_create but omit these fcntl names; that is an stdlib surface gap,
# not a kernel capability gap.
_F_ADD_SEALS = getattr(fcntl, "F_ADD_SEALS", 1033)
_F_GET_SEALS = getattr(fcntl, "F_GET_SEALS", 1034)
_F_SEAL_SEAL = getattr(fcntl, "F_SEAL_SEAL", 0x0001)
_F_SEAL_SHRINK = getattr(fcntl, "F_SEAL_SHRINK", 0x0002)
_F_SEAL_GROW = getattr(fcntl, "F_SEAL_GROW", 0x0004)
_F_SEAL_WRITE = getattr(fcntl, "F_SEAL_WRITE", 0x0008)
_READ_COMMANDS = {
    "cat",
    "sed",
    "head",
    "tail",
    "grep",
    "rg",
    "awk",
    "less",
    "more",
}
_READ_TOOL_RE = re.compile(
    r"(?:^|[_:.])(?:read|grep|query|get_page|fetch)(?:$|[_:.])",
    re.IGNORECASE,
)


@dataclass
class CodexExecResult:
    """Normalized result of one ``codex exec --json`` invocation."""

    final_text: str = ""
    thread_id: str = ""
    completed: bool = False
    usage: dict[str, int] = field(default_factory=dict)
    knowledge_reads: list[str] = field(default_factory=list)
    tool_inputs: list[str] = field(default_factory=list)
    commands: list[str] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    failure_text: str = ""
    malformed_lines: list[str] = field(default_factory=list)


def _resolve_codex_cli(explicit: str = "") -> str:
    """Resolve the Codex executable, honoring operator overrides first."""
    overrides = [
        ("argument", explicit),
        ("KERNEL_AGENTS_CODEX_CLI", os.environ.get("KERNEL_AGENTS_CODEX_CLI", "")),
        ("FORGE_CODEX_BIN", os.environ.get("FORGE_CODEX_BIN", "")),
        ("CODEX_CLI_PATH", os.environ.get("CODEX_CLI_PATH", "")),
    ]
    for source, candidate in overrides:
        candidate = candidate.strip()
        if not candidate:
            continue
        expanded = str(Path(candidate).expanduser())
        if os.path.isfile(expanded) and os.access(expanded, os.X_OK):
            return expanded
        found = shutil.which(candidate)
        if found:
            return found
        raise RuntimeError(f"Codex CLI configured via {source} is not executable: {candidate!r}")

    found = shutil.which("codex")
    if found:
        return found
    for candidate in (
        Path.home() / ".local/bin/codex",
        Path.home() / ".npm-global/bin/codex",
        Path.home() / ".cargo/bin/codex",
        Path("/usr/local/bin/codex"),
        Path("/usr/bin/codex"),
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    raise RuntimeError(
        "Codex provider selected, but the `codex` CLI was not found. Install "
        "Codex, run `codex login`, or set KERNEL_AGENTS_CODEX_CLI."
    )


def build_codex_command(
    executable: str,
    *,
    cwd: str,
    model: str = "",
    reasoning_effort: str = "",
    sandbox: str = "workspace-write",
    additional_dirs: list[str] | None = None,
    restrict_tmp: bool = False,
    web_search: bool = False,
) -> list[str]:
    """Build the least-privilege, non-interactive Codex command."""
    command = [
        executable,
        "--ask-for-approval",
        "never",
    ]
    if web_search:
        # This is a top-level Codex option and therefore must precede `exec`.
        # Kernel edit turns leave it disabled; only the read-only precedent
        # scout opts in.
        command.append("--search")
    if reasoning_effort:
        # Keep read-only planning/review turns economical without lowering the
        # effort of the implementation turn. This is a top-level Codex config
        # override and must precede ``exec``.
        command.extend(
            ["-c", f'model_reasoning_effort="{reasoning_effort}"']
        )
    if sandbox == "workspace-write" and restrict_tmp:
        # Codex otherwise grants its generic temporary roots as writable. A
        # source-edit-only turn should write just its checkout plus explicit
        # --add-dir roots. End-to-end build/test flows keep normal temp access.
        command.extend(
            [
                "-c",
                "sandbox_workspace_write.writable_roots=[]",
                "-c",
                "sandbox_workspace_write.exclude_tmpdir_env_var=true",
                "-c",
                "sandbox_workspace_write.exclude_slash_tmp=true",
            ]
        )
    command.extend(
        [
            "exec",
            "--json",
            "--ephemeral",
            # KernelForge campaign roots are often artifact workspaces rather
            # than Git repositories (the actual source checkout can live under
            # ``source/``).  Codex otherwise exits before reading the task.
            "--skip-git-repo-check",
            "--sandbox",
            sandbox,
            "-C",
            cwd,
        ]
    )
    for directory in additional_dirs or []:
        command.extend(["--add-dir", directory])
    if model:
        command.extend(["--model", model])
    command.append("-")
    return command


def _walk_strings(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from _walk_strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_strings(child)


def _knowledge_paths(value: Any) -> list[str]:
    paths: list[str] = []
    for text in _walk_strings(value):
        for match in _KB_PATH_RE.finditer(text):
            path = match.group(0).rstrip(".,:;)'\"`]")
            if path and path not in paths:
                paths.append(path)
    return paths


def _is_read_command(command: str) -> bool:
    """Conservatively recognize a direct, non-mutating shell read command."""
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars="|&;<>")
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        return False
    if not tokens:
        return False
    if tokens[0] == "rtk":
        tokens = tokens[1:]
    if not tokens:
        return False
    executable = Path(tokens[0]).name.lower()
    if executable in {"bash", "sh"}:
        if len(tokens) == 3 and tokens[1] in {"-c", "-lc"}:
            return _is_read_command(tokens[2])
        return False
    if any(token in {"|", "||", "&", "&&", ";", "<", ">", ">>", "<<"} for token in tokens):
        return False
    if executable not in _READ_COMMANDS:
        return False
    return not (executable == "sed" and any(token.startswith("--in-place") or token.startswith("-") and not token.startswith("--") and "i" in token[1:] for token in tokens[1:]))


def _read_inputs(item: dict[str, Any]) -> list[str]:
    """Raw command and read-tool inputs of a successful, read-like invocation, before KB path filtering."""
    item_type = str(item.get("type") or "")
    status = str(item.get("status") or "").lower()
    if status in {"failed", "error", "cancelled"}:
        return []
    exit_code = item.get("exit_code")
    if exit_code not in (None, 0, "0"):
        return []

    if item_type == "command_execution":
        command = item.get("command")
        if isinstance(command, list):
            command = shlex.join(str(part) for part in command)
        if not isinstance(command, str) or not _is_read_command(command):
            return []
        return [command]

    if item_type in {"mcp_tool_call", "dynamic_tool_call"}:
        tool_name = str(item.get("tool_name") or item.get("name") or item.get("tool") or "")
        if not _READ_TOOL_RE.search(tool_name):
            return []
        arguments = item.get("arguments")
        if arguments is None:
            arguments = item.get("input")
        return list(_walk_strings(arguments))
    return []


def _grounding_paths(item: dict[str, Any]) -> list[str]:
    """Extract KB evidence only from successful, read-like tool invocations.

    Agent prose, command output, and file-change patches are deliberately
    ignored: mentioning or writing a KB path is not evidence that its contents
    were consulted.
    """
    paths: list[str] = []
    for text in _read_inputs(item):
        for path in _knowledge_paths(text):
            if path not in paths:
                paths.append(path)
    return paths


def _failure_text(event: dict[str, Any]) -> str:
    for key in ("error", "message", "reason", "detail"):
        value = event.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, dict):
            nested = " ".join(_walk_strings(value)).strip()
            if nested:
                return nested
    return json.dumps(event, ensure_ascii=False)


def _direct_run_sandbox() -> str:
    """Resolve the direct-run sandbox, keeping workspace isolation by default.

    GPU device nodes are intentionally hidden by Codex's Linux sandbox. A
    container that already provides the process isolation can therefore opt in
    to ``danger-full-access`` for an end-to-end kernel run without weakening the
    default used on a host checkout.
    """
    sandbox = os.getenv("KERNEL_AGENTS_CODEX_RUN_SANDBOX", "workspace-write").strip()
    if sandbox not in _CODEX_SANDBOX_MODES:
        choices = ", ".join(sorted(_CODEX_SANDBOX_MODES))
        raise ValueError(
            f"invalid KERNEL_AGENTS_CODEX_RUN_SANDBOX {sandbox!r}; expected one of: {choices}"
        )
    return sandbox


def _task_path_value(task: dict[str, Any], key: str) -> str:
    paths = task.get("paths")
    if not isinstance(paths, dict):
        return ""
    value = paths.get(key)
    return value.strip() if isinstance(value, str) else ""


def _direct_run_extra_patch_files(
    task: dict[str, Any],
    *,
    workspace: Path,
    kernel_path: Path,
) -> list[str]:
    """Return task-declared same-workspace source files patch-only may edit.

    Run-mode tasks often need a wrapper/dispatcher update together with the hot
    kernel.  Patch-only mode should allow those explicitly named source files
    without opening the validation driver or arbitrary repository paths.
    """
    paths = task.get("paths")
    if not isinstance(paths, dict):
        return []
    source_suffixes = {
        ".c",
        ".cc",
        ".cpp",
        ".cu",
        ".cuh",
        ".h",
        ".hip",
        ".hpp",
        ".py",
    }
    blocked_keys = {
        "correctness_cmd",
        "performance_cmd",
        "patch_guard_cmd",
        "benchmark_cmd",
        "test_cmd",
        "driver",
        "test_driver",
    }
    root = workspace.resolve(strict=False)
    kernel = kernel_path.resolve(strict=False)
    extra: list[str] = []
    seen: set[str] = set()
    for key, value in paths.items():
        if key == "kernel" or key in blocked_keys or not isinstance(value, str):
            continue
        candidate = Path(value).expanduser()
        if not candidate.is_absolute():
            candidate = root / candidate
        resolved = candidate.resolve(strict=False)
        if resolved == kernel or not _path_is_within(resolved, root):
            continue
        if resolved.suffix not in source_suffixes:
            continue
        rel = str(resolved.relative_to(root))
        if rel not in seen:
            extra.append(rel)
            seen.add(rel)
    return extra


def _merge_patch_only_extra_files(config: Config, extra_files: list[str]) -> str:
    existing = [
        item.strip()
        for item in str(getattr(config, "codex_patch_only_extra_files", "")).split(",")
        if item.strip()
    ]
    merged: list[str] = []
    seen: set[str] = set()
    for item in existing + extra_files:
        if item not in seen:
            merged.append(item)
            seen.add(item)
    return ",".join(merged)


def _git_is_worktree(path: Path) -> bool:
    try:
        subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "--is-inside-work-tree"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return True
    except subprocess.CalledProcessError:
        return False


def _git_head(path: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "--short=12", "HEAD"],
        text=True,
        stderr=subprocess.DEVNULL,
    ).strip()


def _git_dirty_diff_sha(path: Path) -> str:
    status = subprocess.check_output(
        ["git", "-C", str(path), "status", "--porcelain=v1"],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    unstaged = subprocess.check_output(
        ["git", "-C", str(path), "diff", "--binary"],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    staged = subprocess.check_output(
        ["git", "-C", str(path), "diff", "--cached", "--binary"],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    return hashlib.sha256((status + "\0" + staged + "\0" + unstaged).encode()).hexdigest()[:12]


def _git_status_paths(path: Path) -> set[str]:
    status = subprocess.check_output(
        ["git", "-C", str(path), "status", "--porcelain=v1"],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    paths: set[str] = set()
    for line in status.splitlines():
        if len(line) < 4:
            continue
        payload = line[3:]
        if " -> " in payload:
            payload = payload.rsplit(" -> ", 1)[-1]
        paths.add(payload)
    return paths


def _direct_run_commit_before_validation(
    workspace: Path,
    task: dict[str, Any],
    *,
    allowed_rels: set[str],
) -> str | None:
    """Create a local candidate commit so HEAD-keyed JIT caches see the edit."""
    raw = os.getenv("KERNEL_AGENTS_CODEX_RUN_COMMIT_BEFORE_VALIDATE", "1")
    if raw.strip().lower() not in {"1", "true", "yes", "on"}:
        return None
    if not _git_is_worktree(workspace):
        return None
    changed = _git_status_paths(workspace)
    if not changed:
        return None
    outside = changed - allowed_rels
    if outside:
        raise RuntimeError(
            "Codex patch-only direct run left changes outside allowed source files: "
            + ", ".join(sorted(outside))
        )
    task_id = str(task.get("task_id") or "codex-run").strip() or "codex-run"
    message = f"codex-run candidate: {task_id}"
    subprocess.check_call(["git", "-C", str(workspace), "add", "--", *sorted(changed)])
    subprocess.check_call(
        ["git", "-C", str(workspace), "commit", "-m", message],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return _git_head(workspace)


def _direct_run_revert_candidate(workspace: Path, commit: str | None) -> None:
    if not commit:
        return
    subprocess.check_call(
        ["git", "-C", str(workspace), "revert", "--no-edit", commit],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _run_command_timeout_sec() -> int:
    raw = os.getenv("KERNEL_AGENTS_RUN_COMMAND_TIMEOUT_SEC", "1800").strip()
    try:
        value = int(raw)
    except ValueError:
        return 1800
    return max(1, value)


def _run_task_command(command: str, *, cwd: Path, cache_key: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.setdefault("KERNELFORGE_CANDIDATE_CACHE_KEY", cache_key)
    env.setdefault("KERNEL_AGENTS_CANDIDATE_CACHE_KEY", cache_key)
    return subprocess.run(
        command,
        cwd=cwd,
        env=env,
        shell=True,
        text=True,
        capture_output=True,
        timeout=_run_command_timeout_sec(),
        check=False,
    )


_ROOFLINE_TERM_RE = re.compile(
    r"\b("
    r"byte|bytes|traffic|hbm|vmem|lds|read|reads|write|writes|partial|partials|"
    r"record|records|handoff|producer|"
    r"workgroup|workgroups|cta|ctas|wave|waves|occupancy|resident|latency|wait|"
    r"cache|grid|grids|mapping|schedule|scheduling|"
    r"graph|sync|synchronization|mfma|mfmas|barrier|"
    r"critical[-_ ]path|roofline"
    r")\b",
    re.IGNORECASE,
)
_ROOFLINE_ACTION_RE = re.compile(
    r"\b("
    r"reduce|reduces|reduced|reducing|cut|cuts|eliminate|eliminates|remove|removes|"
    r"removing|prevent|prevents|prevented|preventing|correct|corrects|corrected|correcting|"
    r"avoid|avoids|replace|replaces|replaced|replacing|reuse|reuses|hoist|hoists|fuse|fuses|shrink|shrinks"
    r"|shorten|shortens|shortening|overlap|overlaps|overlapping"
    r"|halve|halves|halved|halving|coalesce|coalesces|coalesced|coalescing|hide|hides|hidden|hiding"
    r"|tile|tiles|tiled|tiling|pack|packs|packed|packing|reorder|reorders|reordered|reordering"
    r"|increase|increases|increasing|raise|raises|raising"
    r"|attack|attacks|attacking|target|targets|targeted|targeting"
    r")\b",
    re.IGNORECASE,
)


def _roofline_gap_gate_enabled() -> bool:
    raw = os.getenv("KERNEL_AGENTS_ROOFLINE_GATE", "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _task_requires_roofline_gap_rationale(task: dict[str, Any]) -> bool:
    if "roofline_gap_contract" in task:
        return True
    first_principles = task.get("first_principles_target")
    if isinstance(first_principles, dict) and "roofline_gap_contract" in first_principles:
        return True
    return _roofline_gap_gate_enabled()


def _roofline_gap_rationale_ok(rationale: str) -> bool:
    text = rationale.strip()
    if not text:
        return False
    lowered = text.lower()
    has_roofline_frame = "gap" in lowered or "roofline" in lowered
    has_measurable_action = bool(_ROOFLINE_ACTION_RE.search(text))
    if not has_roofline_frame and not has_measurable_action:
        return False
    return bool(_ROOFLINE_TERM_RE.search(text))


def _restore_direct_patch_candidate(workspace: Path, allowed_rels: set[str]) -> None:
    if not allowed_rels or not _git_is_worktree(workspace):
        return
    tracked = subprocess.run(
        ["git", "-C", str(workspace), "ls-files", "--", *sorted(allowed_rels)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    if tracked:
        subprocess.check_call(
            [
                "git",
                "-C",
                str(workspace),
                "restore",
                "--staged",
                "--worktree",
                "--",
                *tracked,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    untracked = subprocess.run(
        [
            "git",
            "-C",
            str(workspace),
            "ls-files",
            "--others",
            "--exclude-standard",
            "--",
            *sorted(allowed_rels),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    for rel in untracked:
        path = workspace / rel
        if path.is_file() or path.is_symlink():
            path.unlink()


def _direct_dirty_diff(workspace: Path, allowed_rels: set[str]) -> str:
    """Return the candidate source delta, including allowed untracked files."""
    if not _git_is_worktree(workspace):
        return ""
    diff = subprocess.run(
        ["git", "-C", str(workspace), "diff", "--binary", "--", *sorted(allowed_rels)],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    status = _git_status_paths(workspace)
    extras: list[str] = []
    for rel in sorted(status & allowed_rels):
        path = workspace / rel
        tracked = subprocess.run(
            ["git", "-C", str(workspace), "ls-files", "--error-unmatch", "--", rel],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        ).returncode == 0
        if not tracked and path.is_file():
            extras.append(f"--- /dev/null\n+++ b/{rel}\n" + "".join(
                f"+{line}\n" for line in path.read_text(errors="replace").splitlines()
            ))
    return diff + "\n".join(extras)


def _changed_source_lines(diff_text: str) -> int:
    return sum(
        line.startswith(("+", "-")) and not line.startswith(("+++", "---"))
        for line in (diff_text or "").splitlines()
    )


def _diff_term_failures(
    diff_text: str,
    *,
    required: tuple[str, ...] = (),
    forbidden: tuple[str, ...] = (),
) -> tuple[list[str], list[str]]:
    """Check task-specific API facts in added source before expensive gates."""
    added = "\n".join(
        line[1:]
        for line in (diff_text or "").splitlines()
        if line.startswith("+") and not line.startswith("+++")
    ).casefold()
    missing = [term for term in required if term.casefold() not in added]
    present = [term for term in forbidden if term.casefold() in added]
    return missing, present


def _direct_history(experiments_dir: str | Path, target: str) -> list[dict[str, Any]]:
    path = Path(experiments_dir) / "direct-runs.jsonl"
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(errors="replace").splitlines():
        try:
            record = json.loads(line)
        except (TypeError, ValueError):
            continue
        if isinstance(record, dict) and record.get("target") == target:
            records.append(record)
    return records


def _direct_kernel_history(
    experiments_dir: str | Path,
    *,
    workspace: Path,
    kernel_rel: str,
) -> list[dict[str, Any]]:
    """Load direct-run outcomes for one checkout/kernel across task-card scopes."""
    path = Path(experiments_dir) / "direct-runs.jsonl"
    if not path.exists():
        return []
    prefix = f"{workspace.resolve(strict=False)}:"
    suffix = f":{kernel_rel}"
    records: list[dict[str, Any]] = []
    for line in path.read_text(errors="replace").splitlines():
        try:
            record = json.loads(line)
        except (TypeError, ValueError):
            continue
        target = str(record.get("target") or "") if isinstance(record, dict) else ""
        if target.startswith(prefix) and target.endswith(suffix):
            records.append(record)
    return records


def _direct_history_context(records: list[dict[str, Any]], max_runs: int = 6) -> str:
    """Return a compact, evidence-only ledger for the next patch builder."""
    useful = [record for record in records if record.get("rationale")]
    if not useful:
        return ""
    lines = ["## Recent host-validated attempts on this kernel"]
    for record in useful[-max_runs:]:
        outcome = str(record.get("outcome") or "unknown")
        rationale = " ".join(str(record.get("rationale") or "").split())[:280]
        validation = record.get("validation")
        if not isinstance(validation, dict):
            validation = {}
        failed = validation.get(outcome.removesuffix("_failed")) or {}
        summary_value = failed.get("summary") if isinstance(failed, dict) else ""
        summary = " ".join(str(summary_value or "").split())[:280]
        line = f"- {record.get('task_id', 'task')}: {outcome}; {rationale}"
        roofline = record.get("roofline")
        if isinstance(roofline, dict):
            efficiency = roofline.get("efficiency")
            gap_us = roofline.get("gap_us")
            target_us = roofline.get("target_latency_us")
            values = []
            if isinstance(efficiency, (int, float)):
                values.append(f"efficiency={100 * efficiency:.1f}%")
            if isinstance(gap_us, (int, float)):
                values.append(f"gap={gap_us:.3f}us")
            if isinstance(target_us, (int, float)):
                values.append(f"target={target_us:.3f}us")
            if values:
                line += "; roofline: " + ", ".join(values)
        if summary:
            line += f"; host: {summary}"
        lines.append(line)
    lines.append("Do not repeat a rejected mechanism unless new evidence changes its premise.")
    return "\n".join(lines)


def _direct_structural_required(
    records: list[dict[str, Any]],
    *,
    escalate_after: int,
    max_changed_lines: int,
) -> bool:
    """Require a basin change after consecutive small candidates fail to KEEP."""
    if escalate_after <= 0:
        return False
    after_keep: list[dict[str, Any]] = []
    for record in records:
        if record.get("outcome") == "retained":
            after_keep = []
        else:
            after_keep.append(record)
    streak = 0
    required = False
    for record in after_keep:
        changed = int(record.get("changed_lines") or 0)
        if changed <= 0:
            continue
        if required:
            continue
        if changed <= max_changed_lines:
            streak += 1
            required = streak >= escalate_after
        else:
            streak = 0
    return required


async def _run_codex_patch_only_direct(
    task: dict[str, Any],
    task_yaml: str,
    *,
    config: Config,
    cwd: str,
    fellow_name: str,
    expertise: str,
    resume_context: str,
    precedent_context: str = "",
    trio: bool = False,
) -> None:
    from kernel_agents.mcp_server.tools.pmc import profile_pmc
    from kernel_agents.tracker import UsageAccumulator

    kernel_value = _task_path_value(task, "kernel")
    if not kernel_value:
        raise ValueError("Codex --patch-only run requires paths.kernel in the task YAML")
    workspace = Path(cwd)
    kernel_path = Path(kernel_value).expanduser()
    if not kernel_path.is_absolute():
        kernel_path = workspace / kernel_path
    kernel_path = kernel_path.resolve(strict=False)
    extra_files = _direct_run_extra_patch_files(
        task,
        workspace=workspace,
        kernel_path=kernel_path,
    )
    kernel_rel = str(kernel_path.relative_to(workspace.resolve(strict=False)))
    allowed_rels = {kernel_rel, *extra_files}
    candidate_policy = task.get("candidate_policy") or {}
    if not isinstance(candidate_policy, dict):
        candidate_policy = {}

    def policy_terms(name: str) -> tuple[str, ...]:
        value = candidate_policy.get(name, ())
        if isinstance(value, str):
            return (value,)
        if isinstance(value, (list, tuple)):
            return tuple(str(term) for term in value)
        raise ValueError(f"candidate_policy.{name} must be a string or list")

    escalate_after = int(candidate_policy.get("small_change_escalate_after", 2) or 0)
    max_changed_lines = int(candidate_policy.get("small_change_max_diff_lines", 40) or 40)
    policy_scope = str(
        candidate_policy.get("scope")
        or task.get("operation")
        or Path(kernel_rel).stem
    )
    # Candidate history is workspace-local. Repository-relative kernel names
    # alone collide across unrelated checkouts and can spuriously force a
    # structural rewrite in a fresh campaign.
    policy_target = f"{workspace.resolve(strict=False)}:{policy_scope}:{kernel_rel}"
    prior_runs = _direct_history(config.experiments_dir, policy_target)
    kernel_runs = _direct_kernel_history(
        config.experiments_dir,
        workspace=workspace,
        kernel_rel=kernel_rel,
    )
    require_structural = bool(candidate_policy.get("require_structural_rewrite")) or (
        _direct_structural_required(
            prior_runs,
            escalate_after=escalate_after,
            max_changed_lines=max_changed_lines,
        )
    )
    profiling = task.get("profiling") or {}
    profiling = profiling if isinstance(profiling, dict) else {}
    profile_driver = _task_path_value(task, "driver")
    if profile_driver and not Path(profile_driver).is_absolute():
        profile_driver = str((workspace / profile_driver).resolve(strict=False))

    async def collect_pmc() -> dict[str, Any] | None:
        if not profile_driver or not profiling:
            return None
        primary_shape = (task.get("shapes") or {}).get("primary", {}) or {}
        shape_arg = ",".join(f"{key}={value}" for key, value in primary_shape.items())
        driver_args = ["--mode", "benchmark", "--iters", "1"]
        if shape_arg:
            driver_args.extend(["--shape", shape_arg])
        result = await profile_pmc(
            profile_driver,
            driver_args=driver_args,
            counter_set=str(profiling.get("counter_set") or "standard"),
            kernel_filter=profiling.get("kernel_filter"),
            timeout_sec=900,
            cu_count=int(
                ((task.get("roofline_model") or {}).get("hardware") or {}).get(
                    "cu_count", 256
                )
            ),
            execution_mode=str(profiling.get("execution") or "host"),
            environment=profiling.get("environment") or {},
        )
        kernels = result.get("analysis_kernels") or result.get("kernels") or []
        compact = {
            key: result.get(key)
            for key in (
                "success",
                "compact",
                "n_dispatches",
                "n_kernels",
                "requested_counters",
                "actual_counters",
                "message",
            )
            if key in result
        }
        compact["kernels"] = kernels[:4]
        return compact

    baseline_pmc = await collect_pmc() if trio else None
    if baseline_pmc:
        status = "ok" if baseline_pmc.get("success") else "failed"
        print(f"  [trio:profile] baseline PMC {status}")
        if baseline_pmc.get("success"):
            resume_context = "\n".join(
                part
                for part in (
                    resume_context,
                    "[PROFILER EVIDENCE] "
                    + json.dumps(baseline_pmc, separators=(",", ":")),
                )
                if part
            )
        elif profiling.get("required"):
            raise RuntimeError(
                "required baseline PMC failed: "
                + str(baseline_pmc.get("message") or "unknown profiler error")
            )
    if _git_is_worktree(workspace):
        dirty_before = _git_status_paths(workspace)
        if dirty_before:
            raise RuntimeError(
                "Codex patch-only direct run requires a clean workspace before editing; found "
                + ", ".join(sorted(dirty_before))
            )
    previous_extra = config.codex_patch_only_extra_files
    config.codex_patch_only_extra_files = _merge_patch_only_extra_files(config, extra_files)
    roofline_gap_distribution = build_roofline_gap_distribution(
        task,
        gpu_target=config.gpu_target,
    )
    learned_context = "\n\n".join(
        section
        for section in (
            _direct_history_context(kernel_runs),
            precedent_context,
        )
        if section
    )
    structural_policy = ""
    if require_structural:
        structural_policy = f"""\
- SEARCH POLICY: recent local edits failed. This candidate must be a structural
  rewrite that changes dataflow, partial work/traffic, launch geometry, or the
  producer/consumer contract. A concise structural edit is valid when its
  patch response includes `rewrite_reason`; without that evidence, a diff of
  <= {max_changed_lines} changed lines will be rejected before GPU validation."""
    minimum_gain = candidate_policy.get("min_improvement_us")
    if minimum_gain is not None:
        try:
            minimum_gain = float(minimum_gain)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "candidate_policy.min_improvement_us must be numeric"
            ) from exc
        if not math.isfinite(minimum_gain) or minimum_gain <= 0:
            raise ValueError(
                "candidate_policy.min_improvement_us must be finite and positive"
            )
        candidate_admission = f"""\
## Candidate admission
- The roofline target is the campaign completion condition, not a per-candidate
  threshold.
- This candidate needs a credible path to at least {minimum_gain:g} us latency
  reduction. Do not substitute the full remaining distance to the campaign
  target for this per-candidate minimum.
- Host correctness, performance, and accepted-best gates remain authoritative."""
    else:
        candidate_admission = """\
## Candidate admission
- The roofline target is the campaign completion condition, not a per-candidate
  threshold. Host correctness, performance, and accepted-best gates remain
  authoritative."""
    program_md = f"""\
{roofline_gap_distribution}

{candidate_admission}

## Task Definition
```yaml
{task_yaml}
```

## GPU target
{config.gpu_target}

## Backend expertise ({fellow_name})
{expertise or "(none)"}

{f"## Compact prior evidence{chr(10)}{learned_context}" if learned_context else ""}

{f"## Resumed experiment history{chr(10)}{resume_context}" if resume_context else ""}

Patch-only direct-run contract:
- Return only a kernel/source diff. Do not run correctness, benchmark, profiler,
  Docker, git, package tools, or other deterministic validation commands.
- Treat roofline gap reduction as the default objective, even when the task does
  not spell out a roofline section. The candidate rationale must name the
  concrete gap it attacks, such as bytes/traffic, partial records, producer
  workgroups, synchronization/barriers, MFMA occupancy, or critical path.
- KernelForge host will apply the diff, create a local validation commit when
  needed, run the task's correctness/performance commands, and keep or revert
  the candidate based on those results.
- Do not push.
{structural_policy}
"""
    usage = UsageAccumulator()
    task_id = re.sub(
        r"[^0-9A-Za-z_.-]+",
        "_",
        str(task.get("task_id") or "task"),
    )
    initial_roofline = None
    if task.get("roofline") or task.get("roofline_model"):
        try:
            initial_roofline = analyze_kernel_task(
                task,
                gpu_target=config.gpu_target,
            )
        except (OSError, TypeError, ValueError):
            pass
    run_record: dict[str, Any] = {
        "version": 1,
        "task_id": task_id,
        "mode": "codex_patch_only_host_validation",
        "outcome": "agent_error",
        "candidate_commit": None,
        "rationale": "",
        "roofline": initial_roofline,
        "target": policy_target,
        "candidate_fingerprint": "",
        "candidate_patch_path": None,
        "changed_lines": 0,
        "rewrite_reason": "",
        "admission_status": "agent_error",
        "validation": {},
        "baseline_pmc": baseline_pmc,
        "candidate_pmc": None,
    }

    def persist_run_record() -> None:
        totals = usage.totals()
        input_tokens = int(totals.get("input_tokens") or 0)
        cached_tokens = int(totals.get("cache_read_input_tokens") or 0)
        output_tokens = int(totals.get("output_tokens") or 0)
        run_record["llm_usage"] = totals
        run_record["total_tokens"] = input_tokens + output_tokens
        run_record["uncached_input_tokens"] = max(0, input_tokens - cached_tokens)
        run_record["cached_input_fraction"] = (
            round(cached_tokens / input_tokens, 4) if input_tokens else None
        )
        run_record["recorded_at_ns"] = time.time_ns()
        root = Path(config.experiments_dir)
        output = root / f"{task_id}.run.json"
        try:
            root.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(run_record, indent=2) + "\n")
            with (root / "direct-runs.jsonl").open("a") as history:
                fcntl.flock(history.fileno(), fcntl.LOCK_EX)
                history.write(json.dumps(run_record, separators=(",", ":")) + "\n")
                history.flush()
                fcntl.flock(history.fileno(), fcntl.LOCK_UN)
        except OSError as exc:
            print(f"  [usage] could not persist direct-run ledger: {exc}", file=sys.stderr)

    try:
        if trio:
            agent_fn = make_codex_trio_agent_fn(
                config,
                program_md=program_md,
                fellow_name=fellow_name,
                driver_script=_task_path_value(task, "driver"),
                primary_shape=(task.get("shapes") or {}).get("primary", {}),
                usage=usage,
                required_plan_terms=policy_terms("required_plan_terms"),
                forbidden_plan_terms=policy_terms("forbidden_plan_terms"),
            )
        else:
            from kernel_agents.orchestrator.patch_only import (
                make_codex_patch_only_agent_fn,
            )

            agent_fn = make_codex_patch_only_agent_fn(
                config,
                program_md=program_md,
                fellow_name=fellow_name,
                usage=usage,
            )
        rationale = await agent_fn(str(kernel_path), resume_context)
        run_record["rationale"] = rationale
        rewrite_reason = str(getattr(agent_fn, "last_rewrite_reason", "") or "").strip()
        run_record["rewrite_reason"] = rewrite_reason
    except BaseException:
        _restore_direct_patch_candidate(workspace, allowed_rels)
        persist_run_record()
        raise
    finally:
        config.codex_patch_only_extra_files = previous_extra
    print(f"  [patch-only] {rationale}")

    if _git_is_worktree(workspace):
        status_after_patch = await asyncio.to_thread(
            subprocess.check_output,
            ["git", "-C", str(workspace), "status", "--porcelain=v1"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        if not status_after_patch.strip():
            print("  [patch-only] no source change proposed; nothing to validate")
            no_candidate_status = str(
                getattr(agent_fn, "no_candidate_status", "") or "no_change"
            )
            if no_candidate_status not in {"no_change", "design_rejected"}:
                no_candidate_status = "no_change"
            run_record["outcome"] = no_candidate_status
            run_record["admission_status"] = no_candidate_status
            persist_run_record()
            return
        candidate_diff = _direct_dirty_diff(workspace, allowed_rels)
        candidate_fp = diff_fingerprint(candidate_diff)
        changed_lines = _changed_source_lines(candidate_diff)
        run_record["candidate_fingerprint"] = candidate_fp
        run_record["changed_lines"] = changed_lines
        patch_path = (
            Path(config.experiments_dir)
            / f"{task_id}.{candidate_fp[:12]}.candidate.patch"
        )
        try:
            patch_path.parent.mkdir(parents=True, exist_ok=True)
            patch_path.write_text(candidate_diff)
            run_record["candidate_patch_path"] = str(patch_path)
        except OSError as exc:
            print(
                f"  [patch-only] could not persist candidate patch: {exc}",
                file=sys.stderr,
            )
        previous = next(
            (
                record
                for record in reversed(prior_runs)
                if candidate_fp
                and record.get("candidate_fingerprint") == candidate_fp
                and record.get("outcome") != "retained"
            ),
            None,
        )
        if previous is not None:
            _restore_direct_patch_candidate(workspace, allowed_rels)
            run_record["outcome"] = "duplicate_rejected"
            run_record["admission_status"] = "duplicate"
            persist_run_record()
            raise RuntimeError(
                "candidate admission rejected an exact replay of a previously "
                f"failed diff ({previous.get('outcome', 'failed')})"
            )
        missing_diff_terms, forbidden_diff_terms = _diff_term_failures(
            candidate_diff,
            required=policy_terms("required_diff_terms"),
            forbidden=policy_terms("forbidden_diff_terms"),
        )
        if missing_diff_terms or forbidden_diff_terms:
            failures = []
            if missing_diff_terms:
                failures.append("missing: " + ", ".join(missing_diff_terms))
            if forbidden_diff_terms:
                failures.append("forbidden: " + ", ".join(forbidden_diff_terms))
            summary = "; ".join(failures)
            _restore_direct_patch_candidate(workspace, allowed_rels)
            run_record["outcome"] = "diff_policy_rejected"
            run_record["admission_status"] = "diff_policy_rejected"
            run_record["validation"]["diff_policy"] = {"summary": summary}
            persist_run_record()
            raise RuntimeError(f"candidate diff policy rejected source ({summary})")
        if (
            require_structural
            and 0 < changed_lines <= max_changed_lines
            and not rewrite_reason
        ):
            _restore_direct_patch_candidate(workspace, allowed_rels)
            run_record["outcome"] = "structural_required"
            run_record["admission_status"] = "structural_required"
            persist_run_record()
            raise RuntimeError(
                "candidate admission rejected a local edit after the small-change "
                f"plateau ({changed_lines} <= {max_changed_lines} changed lines)"
            )
        run_record["admission_status"] = "admitted"
    if _task_requires_roofline_gap_rationale(task) and not _roofline_gap_rationale_ok(rationale):
        _restore_direct_patch_candidate(workspace, allowed_rels)
        run_record["outcome"] = "rationale_rejected"
        persist_run_record()
        raise RuntimeError(
            "roofline-centered patch-only run requires the candidate rationale "
            "to name a concrete roofline gap term"
        )

    patch_guard = _task_path_value(task, "patch_guard_cmd")
    if patch_guard:
        print("  [host-validate] running patch_guard_cmd")
        guard_key = _git_dirty_diff_sha(workspace) if _git_is_worktree(workspace) else ""
        try:
            proc = _run_task_command(patch_guard, cwd=workspace, cache_key=guard_key)
        except BaseException:
            _restore_direct_patch_candidate(workspace, allowed_rels)
            run_record["outcome"] = "patch_guard_error"
            run_record["admission_status"] = "patch_guard_failed"
            persist_run_record()
            raise
        output = (proc.stdout + proc.stderr)[-4000:]
        if output.strip():
            print(output.rstrip())
        summary_lines = [line.strip() for line in output.splitlines() if line.strip()]
        run_record["validation"]["patch_guard"] = {
            "returncode": proc.returncode,
            "summary": summary_lines[-1][:500] if summary_lines else "",
        }
        if proc.returncode:
            _restore_direct_patch_candidate(workspace, allowed_rels)
            run_record["outcome"] = "patch_guard_failed"
            persist_run_record()
            raise RuntimeError(
                f"patch_guard_cmd failed with exit code {proc.returncode}; "
                "candidate restored before GPU validation"
            )

    commit: str | None = None
    try:
        if _git_is_worktree(workspace):
            cache_key = _git_dirty_diff_sha(workspace)
        else:
            cache_key = hashlib.sha256(kernel_path.read_bytes()).hexdigest()[:12]
        commit = _direct_run_commit_before_validation(
            workspace,
            task,
            allowed_rels=allowed_rels,
        )
        if commit:
            cache_key = commit
            run_record["candidate_commit"] = commit
            print(f"  [host-validate] committed candidate {commit} for HEAD-keyed caches")
        elif cache_key:
            print(f"  [host-validate] candidate cache key {cache_key}")

        for label in ("correctness_cmd", "performance_cmd", "accepted_best_cmd"):
            command = _task_path_value(task, label)
            if not command:
                continue
            print(f"  [host-validate] running {label}")
            proc = _run_task_command(command, cwd=workspace, cache_key=cache_key)
            full_output = proc.stdout + proc.stderr
            output = full_output[-4000:]
            if output.strip():
                print(output.rstrip())
            summary_lines = [line.strip() for line in full_output.splitlines() if line.strip()]
            run_record["validation"][label] = {
                "returncode": proc.returncode,
                "summary": summary_lines[-1][:500] if summary_lines else "",
            }
            if label == "performance_cmd":
                try:
                    assessment = analyze_kernel_task(
                        task,
                        benchmark_output=full_output,
                        gpu_target=config.gpu_target,
                    )
                    print(f"  [roofline] {compact_summary(assessment)}")
                    run_record["roofline"] = assessment
                    ledger_path = (
                        Path(config.experiments_dir) / f"{task_id}.roofline.json"
                    )
                    ledger_path.parent.mkdir(parents=True, exist_ok=True)
                    ledger_path.write_text(json.dumps(assessment, indent=2) + "\n")
                    print(f"  [roofline] ledger: {ledger_path}")
                except (OSError, TypeError, ValueError) as exc:
                    print(f"  [roofline] assessment unavailable: {exc}")
            if proc.returncode:
                run_record["outcome"] = f"{label}_failed"
                if commit:
                    _direct_run_revert_candidate(workspace, commit)
                else:
                    _restore_direct_patch_candidate(workspace, allowed_rels)
                persist_run_record()
                print(
                    f"  [host-validate] REJECT: candidate failed {label} "
                    f"(exit {proc.returncode}) and reverted"
                )
                return
            if label == "correctness_cmd" and profiling:
                print("  [host-validate] running candidate PMC")
                candidate_pmc = await collect_pmc()
                run_record["candidate_pmc"] = candidate_pmc
                profile_ok = bool(candidate_pmc and candidate_pmc.get("success"))
                print(f"  [host-validate] candidate PMC {'ok' if profile_ok else 'failed'}")
                if not profile_ok and profiling.get("required"):
                    run_record["outcome"] = "pmc_failed"
                    if commit:
                        _direct_run_revert_candidate(workspace, commit)
                    else:
                        _restore_direct_patch_candidate(workspace, allowed_rels)
                    persist_run_record()
                    print("  [host-validate] REJECT: required candidate PMC failed")
                    return
    except BaseException:
        if run_record["outcome"] == "agent_error":
            run_record["outcome"] = "host_validation_error"
        try:
            if commit:
                _direct_run_revert_candidate(workspace, commit)
            else:
                _restore_direct_patch_candidate(workspace, allowed_rels)
        finally:
            persist_run_record()
        raise
    run_record["outcome"] = "retained"
    persist_run_record()
    print("  [host-validate] candidate retained")


_DETERMINISTIC_EXECUTABLES = {
    "cmake",
    "ctest",
    "docker",
    "make",
    "ninja",
    "podman",
    "pytest",
    "rocprof",
    "rocprofv3",
}
_DETERMINISTIC_SCRIPT_PATTERNS = (
    # A bench.jsonl/.json/.csv path is the loop's timing data, not a bench script.
    re.compile(r"(^|[/_-])bench(mark)?(?!\.(jsonl?|csv)\b)([_.-]|$)", re.IGNORECASE),
    re.compile(r"(^|/)test_[^/]*\.py$", re.IGNORECASE),
    re.compile(r"(^|/)verify_[^/]*\.py$", re.IGNORECASE),
    re.compile(r"(^|/)run_in_container\.sh$", re.IGNORECASE),
)


def _command_from_item(item: dict[str, Any]) -> str:
    command = item.get("command") or item.get("cmd")
    if isinstance(command, list):
        return shlex.join(str(part) for part in command)
    return command.strip() if isinstance(command, str) else ""


def _split_command(command: str) -> list[str]:
    try:
        return shlex.split(command)
    except ValueError:
        return command.split()


def _effective_command_tokens(command: str) -> list[str]:
    """Return the command tokens that decide whether this is deterministic work.

    Codex often wraps calls as ``bash -lc '<payload>'`` or prefixes them with
    ``env VAR=...``.  Peel those wrappers so a Docker/pytest/bench command is
    still caught, while read-only commands like ``rg pytest src`` remain legal.
    """
    current = command
    for _ in range(4):
        tokens = _split_command(current)
        if not tokens:
            return []
        while tokens and "=" in tokens[0] and not tokens[0].startswith("-"):
            tokens = tokens[1:]
        if not tokens:
            return []
        exe = Path(tokens[0]).name
        if exe == "env":
            rest = tokens[1:]
            while rest and (rest[0].startswith("-") or ("=" in rest[0] and not rest[0].startswith("-"))):
                rest = rest[1:]
            tokens = rest
            if not tokens:
                return []
            exe = Path(tokens[0]).name
        if exe in {"bash", "sh", "zsh"}:
            for index, token in enumerate(tokens[1:], start=1):
                option = token.lstrip("-")
                if "c" in option and index + 1 < len(tokens):
                    current = tokens[index + 1]
                    break
            else:
                return tokens
            continue
        return tokens
    return _split_command(current)


def _deterministic_command_reason(command: str) -> str:
    tokens = _effective_command_tokens(command)
    if not tokens:
        return ""
    exe = Path(tokens[0]).name
    if exe in _DETERMINISTIC_EXECUTABLES:
        return exe
    if exe.startswith("python"):
        for index, token in enumerate(tokens[1:], start=1):
            if token == "-m" and index + 1 < len(tokens):
                module = tokens[index + 1]
                if module == "pytest" or module.startswith("pytest."):
                    return f"python -m {module}"
            name = token.split("=", 1)[-1]
            for pattern in _DETERMINISTIC_SCRIPT_PATTERNS:
                if pattern.search(name):
                    return name
    return ""


def _first_forbidden_deterministic_command(commands: list[str]) -> tuple[str, str] | None:
    for command in commands:
        reason = _deterministic_command_reason(command)
        if reason:
            return command, reason
    return None


def _guard_codex_result(config: Config, result: CodexExecResult) -> None:
    if not (
        getattr(config, "lean_mode", False)
        or getattr(config, "codex_forbid_deterministic_tests", False)
    ):
        return
    forbidden = _first_forbidden_deterministic_command(result.commands)
    if not forbidden:
        return
    command, reason = forbidden
    raise RuntimeError(
        "Codex ran deterministic validation inside an edit turn "
        f"({reason}: {command[:180]}). KernelForge host runner owns build/test/"
        "bench/PMC; rerun with a patch-only edit."
    )


def parse_codex_jsonl(output: str) -> CodexExecResult:
    """Normalize Codex JSONL without depending on unstable Python SDK types."""
    result = CodexExecResult()
    agent_messages: list[str] = []
    knowledge_reads: list[str] = []

    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            result.malformed_lines.append(line[:500])
            continue
        if not isinstance(event, dict):
            result.malformed_lines.append(line[:500])
            continue

        result.events.append(event)
        event_item = event.get("item")
        if isinstance(event_item, dict) and str(event_item.get("type") or "") == "command_execution":
            command = _command_from_item(event_item)
            if command and command not in result.commands:
                result.commands.append(command)
            if command and command not in result.tool_inputs:
                result.tool_inputs.append(command)
        event_type = str(event.get("type") or "")
        if event_type == "thread.started":
            result.thread_id = str(event.get("thread_id") or "")
        elif event_type == "item.completed":
            item = event.get("item")
            if isinstance(item, dict):
                item_type = str(item.get("type") or "")
                if item_type == "agent_message":
                    text = item.get("text")
                    if isinstance(text, str) and text.strip():
                        agent_messages.append(text.strip())
                if item_type in _GROUNDING_ITEM_TYPES:
                    for text in _read_inputs(item):
                        if text not in result.tool_inputs:
                            result.tool_inputs.append(text)
                        for path in _knowledge_paths(text):
                            if path not in knowledge_reads:
                                knowledge_reads.append(path)
        elif event_type == "turn.completed":
            result.completed = True
            usage = event.get("usage")
            if isinstance(usage, dict):
                for key, value in usage.items():
                    try:
                        result.usage[key] = result.usage.get(key, 0) + int(value or 0)
                    except (TypeError, ValueError):
                        pass
        elif event_type in {"turn.failed", "error"}:
            text = _failure_text(event)
            result.failure_text = (
                f"{result.failure_text}; {text}".strip("; ") if result.failure_text else text
            )

    # Codex may emit progress messages around tool calls. Only the final agent
    # message is the turn result/rationale; all earlier messages remain in
    # ``events`` for diagnostics.
    result.final_text = agent_messages[-1] if agent_messages else ""
    result.knowledge_reads = knowledge_reads
    return result


async def _kill_and_reap(process: Any) -> None:
    terminate = getattr(process, "terminate", None)
    if callable(terminate):
        try:
            terminate()
        except ProcessLookupError:
            return
        cleanup = asyncio.create_task(process.communicate())
        try:
            done, _ = await asyncio.wait(
                {cleanup},
                timeout=_CODEX_SUPERVISOR_GRACE_SEC,
            )
            if cleanup in done:
                await asyncio.gather(cleanup, return_exceptions=True)
                return
            cleanup.cancel()
            await asyncio.gather(cleanup, return_exceptions=True)
        except Exception:  # noqa: BLE001 - cleanup must not mask the original error
            cleanup.cancel()
            await asyncio.gather(cleanup, return_exceptions=True)

    killed_group = False
    if os.name == "posix":
        pid = getattr(process, "pid", None)
        if isinstance(pid, int):
            try:
                # Codex is launched in its own session, so this also stops shell
                # commands/benchmarks that inherited its stdout/stderr pipes.
                os.killpg(pid, signal.SIGKILL)
                killed_group = True
            except (ProcessLookupError, PermissionError):
                pass
    try:
        if not killed_group:
            process.kill()
    except ProcessLookupError:
        pass

    cleanup = asyncio.create_task(process.communicate())
    try:
        done, _ = await asyncio.wait({cleanup}, timeout=5)
        if cleanup not in done:
            cleanup.cancel()
            await asyncio.gather(cleanup, return_exceptions=True)
    except Exception:  # noqa: BLE001 - cleanup must not mask the original error
        cleanup.cancel()
        await asyncio.gather(cleanup, return_exceptions=True)


def _sealed_codex_supervisor_fd() -> int:
    required_os = ("memfd_create", "MFD_ALLOW_SEALING", "MFD_CLOEXEC")
    if any(not hasattr(os, name) for name in required_os):
        raise RuntimeError("Codex subprocess containment requires Linux memfd sealing")
    descriptor = os.memfd_create(
        "kernelforge-codex-supervisor",
        os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING,
    )
    try:
        view = memoryview(_CODEX_SUPERVISOR_SOURCE)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise OSError("short write while staging the Codex supervisor")
            view = view[written:]
        seals = _F_SEAL_GROW | _F_SEAL_SEAL | _F_SEAL_SHRINK | _F_SEAL_WRITE
        fcntl.fcntl(descriptor, _F_ADD_SEALS, seals)
        if fcntl.fcntl(descriptor, _F_GET_SEALS) & seals != seals:
            raise OSError("Codex supervisor memfd sealing failed")
        os.lseek(descriptor, 0, os.SEEK_SET)
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


_CODEX_COMPACT_PROMPT = """\
Preserve the task objective, explicit user constraints, accepted and rejected
design decisions, files changed, correctness and performance evidence, current
blockers, and the next concrete action. Preserve exact commands only when they
are needed to reproduce a result. Drop repeated prose, superseded hypotheses,
and raw build, profiler, search, and test output that is already summarized.
"""


def _sdk_item_dict(item: Any) -> dict[str, Any]:
    """Convert one typed SDK item to the stable KernelForge event shape."""
    value = item.root if hasattr(item, "root") else item
    if hasattr(value, "model_dump"):
        dumped = value.model_dump(by_alias=False, exclude_none=True, mode="json")
    elif isinstance(value, dict):
        dumped = dict(value)
    else:
        return {}
    item_type = str(dumped.get("type") or "")
    dumped["type"] = {
        "agentMessage": "agent_message",
        "commandExecution": "command_execution",
        "fileChange": "file_change",
        "mcpToolCall": "mcp_tool_call",
        "dynamicToolCall": "dynamic_tool_call",
    }.get(item_type, item_type)
    return dumped


async def _run_codex_sdk(
    prompt: str,
    *,
    cwd: str,
    model: str = "",
    reasoning_effort: str = "",
    timeout_sec: int = 1800,
    sandbox: str = "workspace-write",
    additional_dirs: list[str] | None = None,
    restrict_tmp: bool = False,
    web_search: bool = False,
    usage: UsageAccumulator | None = None,
    usage_label: str = "",
    compact_token_limit: int = 64_000,
) -> CodexExecResult:
    """Run Codex through the Python SDK with in-turn automatic compaction."""
    try:
        from openai_codex import ApprovalMode, AsyncCodex, CodexConfig, Sandbox
    except ImportError as exc:
        raise RuntimeError(
            "Codex SDK runtime selected but openai-codex is not installed; "
            "install KernelForge dependencies or set KERNEL_AGENTS_CODEX_RUNTIME=cli"
        ) from exc

    sandbox_map = {
        "read-only": Sandbox.read_only,
        "workspace-write": Sandbox.workspace_write,
        "danger-full-access": Sandbox.full_access,
    }
    if sandbox not in sandbox_map:
        raise ValueError(f"unsupported Codex sandbox: {sandbox!r}")

    resolved_cwd = str(Path(cwd).resolve())
    thread_config: dict[str, Any] = {
        "model_auto_compact_token_limit": max(8_000, int(compact_token_limit)),
        # Pinned app-server currently defaults to total active context. Keep it
        # explicit so a future default change cannot silently alter policy.
        "model_auto_compact_token_limit_scope": "total",
        "compact_prompt": _CODEX_COMPACT_PROMPT,
    }
    if web_search:
        thread_config["web_search"] = "live"
    if sandbox == "workspace-write" and (restrict_tmp or additional_dirs):
        writable_roots = [
            str(_absolute_lexical_path(directory))
            for directory in (additional_dirs or [])
        ]
        thread_config["sandbox_workspace_write"] = {
            "writable_roots": writable_roots,
            "exclude_tmpdir_env_var": bool(restrict_tmp),
            "exclude_slash_tmp": bool(restrict_tmp),
        }

    result = CodexExecResult()
    started = time.monotonic()
    last_usage: dict[str, int] = {}
    compactions = 0
    handle: Any = None
    try:
        # The published SDK owns and talks JSON-RPC to its pinned app-server.
        # It reuses the normal Codex home/login and does not shell out to
        # ``codex exec`` or scrape CLI JSONL.
        sdk_config = CodexConfig(cwd=resolved_cwd)
        async with AsyncCodex(sdk_config) as client:
            thread = await client.thread_start(
                approval_mode=ApprovalMode.deny_all,
                config=thread_config,
                cwd=resolved_cwd,
                ephemeral=True,
                model=model or None,
                sandbox=sandbox_map[sandbox],
            )
            result.thread_id = thread.id
            handle = await thread.turn(
                prompt,
                effort=reasoning_effort or None,
                source="kernelforge",
            )
            completed = asyncio.Event()

            async def consume() -> None:
                nonlocal compactions, last_usage
                try:
                    async for notification in handle.stream():
                        payload = notification.payload
                        event: dict[str, Any] = {"type": notification.method}
                        if hasattr(payload, "model_dump"):
                            event.update(
                                payload.model_dump(
                                    by_alias=False,
                                    exclude_none=True,
                                    mode="json",
                                )
                            )
                        result.events.append(event)

                        if notification.method == "thread/compacted":
                            compactions += 1
                            print(
                                f"  [codex-sdk:{usage_label or 'agent'}] "
                                "context compacted",
                                flush=True,
                            )
                        elif notification.method in {"item/started", "item/completed"}:
                            item = _sdk_item_dict(getattr(payload, "item", {}))
                            item_type = str(item.get("type") or "")
                            if notification.method == "item/started":
                                if item_type == "command_execution":
                                    command = _command_from_item(item)
                                    if command:
                                        print(
                                            f"  [codex-sdk:{usage_label or 'agent'}] "
                                            f"command: {command[:240]}",
                                            flush=True,
                                        )
                                elif item_type == "file_change":
                                    print(
                                        f"  [codex-sdk:{usage_label or 'agent'}] "
                                        "applying file change",
                                        flush=True,
                                    )
                                continue
                            if item_type == "agent_message":
                                text = item.get("text")
                                if isinstance(text, str) and text.strip():
                                    result.final_text = text.strip()
                            if item_type == "command_execution":
                                command = _command_from_item(item)
                                if command and command not in result.commands:
                                    result.commands.append(command)
                                if command and command not in result.tool_inputs:
                                    result.tool_inputs.append(command)
                            if item_type in _GROUNDING_ITEM_TYPES:
                                for text in _read_inputs(item):
                                    if text not in result.tool_inputs:
                                        result.tool_inputs.append(text)
                                    for path in _knowledge_paths(text):
                                        if path not in result.knowledge_reads:
                                            result.knowledge_reads.append(path)
                        elif notification.method == "thread/tokenUsage/updated":
                            token_usage = getattr(payload, "token_usage", None)
                            last = getattr(token_usage, "last", None)
                            total = getattr(token_usage, "total", None)
                            if last is not None and hasattr(last, "model_dump"):
                                last_usage = last.model_dump(
                                    by_alias=False,
                                    exclude_none=True,
                                    mode="json",
                                )
                            accounting = total if total is not None else last
                            if accounting is not None and hasattr(
                                accounting, "model_dump"
                            ):
                                result.usage = accounting.model_dump(
                                    by_alias=False,
                                    exclude_none=True,
                                    mode="json",
                                )
                        elif notification.method == "turn/completed":
                            turn = getattr(payload, "turn", None)
                            status = str(getattr(turn, "status", ""))
                            result.completed = status.endswith("completed")
                            error = getattr(turn, "error", None)
                            message = getattr(error, "message", "") if error else ""
                            if message:
                                result.failure_text = str(message)
                finally:
                    completed.set()

            async def heartbeat() -> None:
                while not completed.is_set():
                    try:
                        await asyncio.wait_for(completed.wait(), timeout=60)
                    except asyncio.TimeoutError:
                        now = time.monotonic()
                        print(
                            f"  [codex-sdk:{usage_label or 'agent'}] active "
                            f"elapsed={int(now - started)}s "
                            f"context_input_tokens={last_usage.get('input_tokens', 0)} "
                            f"total_input_tokens={result.usage.get('input_tokens', 0)}",
                            flush=True,
                        )

            await asyncio.wait_for(
                asyncio.gather(consume(), heartbeat()),
                timeout=max(1, timeout_sec),
            )
    except asyncio.TimeoutError as exc:
        if handle is not None:
            with contextlib.suppress(Exception):
                await handle.interrupt()
        raise SDKResultError(
            SDKErrorKind.TRANSPORT,
            f"Codex SDK turn exceeded the {timeout_sec}s timeout",
        ) from exc
    except asyncio.CancelledError:
        if handle is not None:
            with contextlib.suppress(Exception):
                await handle.interrupt()
        raise
    except Exception as exc:
        classified = error_for(True, "codex_sdk", str(exc))
        if classified is not None:
            raise classified from exc
        raise

    result.events.insert(
        0,
        {
            "type": "kernelforge.context_compaction",
            "runtime": "sdk",
            "threshold_tokens": max(8_000, int(compact_token_limit)),
            "compactions": compactions,
            "last_input_tokens": last_usage.get("input_tokens", 0),
        },
    )
    print(
        "  [codex-sdk] context "
        f"threshold={max(8_000, int(compact_token_limit))} tokens, "
        f"compactions={compactions}, "
        f"context_input_tokens={last_usage.get('input_tokens', 0)}, "
        f"total_input_tokens={result.usage.get('input_tokens', 0)}"
    )
    if usage is not None and result.completed:
        record_inputs = getattr(usage, "add_tool_inputs", None)
        if callable(record_inputs):
            record_inputs(result.tool_inputs)
        usage.add_usage(
            result.usage,
            label=usage_label,
            wall_s=time.monotonic() - started,
            command_count=len(result.commands),
            knowledge_read_count=len(result.knowledge_reads),
        )
    if result.failure_text:
        raise RuntimeError(result.failure_text)
    if not result.completed:
        raise RuntimeError("Codex SDK ended without a completed turn")
    return result


async def run_codex_exec(
    prompt: str,
    *,
    cwd: str,
    model: str = "",
    reasoning_effort: str = "",
    cli_path: str = "",
    timeout_sec: int = 1800,
    sandbox: str = "workspace-write",
    additional_dirs: list[str] | None = None,
    restrict_tmp: bool = False,
    web_search: bool = False,
    usage: UsageAccumulator | None = None,
    usage_label: str = "",
    runtime: str = "cli",
    compact_token_limit: int = 64_000,
) -> CodexExecResult:
    """Run one Codex turn and return provider-neutral output.

    KernelForge production callers select the Python SDK runtime.  The default
    stays ``cli`` here so embedders that call this legacy function directly do
    not change behavior without choosing the new backend explicitly.
    """
    if runtime == "sdk":
        return await _run_codex_sdk(
            prompt,
            cwd=cwd,
            model=model,
            reasoning_effort=reasoning_effort,
            timeout_sec=timeout_sec,
            sandbox=sandbox,
            additional_dirs=additional_dirs,
            restrict_tmp=restrict_tmp,
            web_search=web_search,
            usage=usage,
            usage_label=usage_label,
            compact_token_limit=compact_token_limit,
        )
    if runtime != "cli":
        raise ValueError(f"unsupported Codex runtime: {runtime!r}")
    executable = _resolve_codex_cli(cli_path)
    command = build_codex_command(
        executable,
        cwd=str(Path(cwd).resolve()),
        model=model,
        reasoning_effort=reasoning_effort,
        sandbox=sandbox,
        additional_dirs=[
            str(_absolute_lexical_path(directory)) for directory in (additional_dirs or [])
        ],
        restrict_tmp=restrict_tmp,
        web_search=web_search,
    )
    timeout = max(1, timeout_sec)
    supervised = sys.platform.startswith("linux")
    launch_command = command
    outer_timeout = timeout
    supervisor_fd: int | None = None
    spawn_options: dict[str, Any] = {}
    if supervised:
        supervisor_fd = _sealed_codex_supervisor_fd()
        spawn_options["pass_fds"] = (supervisor_fd,)
        launch_command = [
            sys.executable,
            "-I",
            f"/proc/self/fd/{supervisor_fd}",
            "--timeout-sec",
            str(timeout),
            "--",
            *command,
        ]
        outer_timeout += _CODEX_SUPERVISOR_GRACE_SEC

    started = time.monotonic()
    try:
        process = await asyncio.create_subprocess_exec(
            *launch_command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=(os.name == "posix"),
            **spawn_options,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"Codex CLI not found at {executable!r}; install it or set KERNEL_AGENTS_CODEX_CLI"
        ) from exc
    finally:
        if supervisor_fd is not None:
            os.close(supervisor_fd)

    try:
        stdout, stderr = await asyncio.wait_for(
            process.communicate(prompt.encode("utf-8")),
            timeout=outer_timeout,
        )
    except asyncio.TimeoutError as exc:
        await _kill_and_reap(process)
        raise SDKResultError(
            SDKErrorKind.TRANSPORT,
            f"codex exec exceeded the {timeout_sec}s timeout",
        ) from exc
    except asyncio.CancelledError:
        await _kill_and_reap(process)
        raise
    except Exception:
        await _kill_and_reap(process)
        raise

    if os.name == "posix" and not supervised:
        pid = getattr(process, "pid", None)
        if isinstance(pid, int):
            try:
                os.killpg(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass

    stdout_text = stdout.decode("utf-8", errors="replace")
    stderr_text = stderr.decode("utf-8", errors="replace")
    trace_dir_raw = os.environ.get("KERNEL_AGENTS_CODEX_TRACE_DIR", "").strip()
    if trace_dir_raw:
        try:
            trace_dir = Path(trace_dir_raw).expanduser().resolve()
            trace_dir.mkdir(parents=True, exist_ok=True)
            trace_id = f"{time.time_ns()}-{os.getpid()}"
            (trace_dir / f"{trace_id}.stdout.jsonl").write_text(stdout_text)
            (trace_dir / f"{trace_id}.stderr.log").write_text(stderr_text)
            (trace_dir / f"{trace_id}.meta.json").write_text(
                json.dumps(
                    {
                        "cwd": str(Path(cwd).resolve()),
                        "returncode": process.returncode,
                        "sandbox": sandbox,
                        "web_search": web_search,
                        "supervised": supervised,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n"
            )
        except OSError as exc:
            print(f"  [codex] could not write diagnostic trace: {exc}", file=sys.stderr)
    if supervised and process.returncode == _CODEX_SUPERVISOR_FAILURE_EXIT:
        tail = stderr_text.strip()[-160:]
        raise RuntimeError(f"Codex subprocess containment failed{f': {tail}' if tail else ''}")

    result = parse_codex_jsonl(stdout_text)
    if usage is not None and result.completed:
        record_inputs = getattr(usage, "add_tool_inputs", None)
        if callable(record_inputs):
            record_inputs(result.tool_inputs)
        usage.add_usage(
            result.usage,
            label=usage_label,
            wall_s=time.monotonic() - started,
            command_count=len(result.commands),
            knowledge_read_count=len(result.knowledge_reads),
        )

    failure = result.failure_text
    if supervised and process.returncode == _CODEX_SUPERVISOR_TIMEOUT_EXIT:
        failure = f"codex exec exceeded the {timeout_sec}s timeout"
    elif process.returncode:
        tail = stderr_text.strip()[-160:]
        failure = (
            f"codex exec exited {process.returncode}"
            f"{f': {tail}' if tail else ''}"
            f"{f'; {failure}' if failure else ''}"
        )
    elif not result.events:
        detail = (
            f" malformed output: {' | '.join(result.malformed_lines[:2])}"
            if result.malformed_lines
            else ""
        )
        failure = f"codex exec returned no JSONL events.{detail}"
    elif not result.completed and not failure:
        failure = "codex exec ended without a terminal turn.completed event"

    if failure:
        classified = error_for(True, "codex_exec", failure)
        if classified is not None:
            raise classified
        raise RuntimeError(failure)
    return result


def _workspace_root(kernel_path: str, configured_workspace: str = "") -> str:
    kernel = Path(kernel_path).resolve()
    path = kernel.parent
    for candidate in (path, *path.parents):
        if (candidate / ".git").exists():
            return str(candidate)
    if configured_workspace:
        configured = Path(configured_workspace).expanduser()
        if configured.exists():
            configured = configured.resolve()
            try:
                kernel.relative_to(configured)
            except ValueError:
                pass
            else:
                return str(configured)
    return str(path)


@dataclass(frozen=True)
class _PathSnapshot:
    kind: str
    contents: bytes = b""
    link_target: str = ""
    mode: int = 0


@dataclass
class _AttemptSnapshot:
    root: Path
    target: str
    allowed: set[str]
    changed_before: set[str]
    paths_before: dict[str, _PathSnapshot]
    index_path: Path | None
    index_before: _PathSnapshot | None
    staged_before: bytes | None


def _path_snapshot(path: Path) -> _PathSnapshot:
    if path.is_symlink():
        return _PathSnapshot("symlink", link_target=os.readlink(path))
    if path.is_file():
        return _PathSnapshot(
            "file",
            contents=path.read_bytes(),
            mode=path.stat().st_mode & 0o7777,
        )
    if path.is_dir():
        return _PathSnapshot("directory", mode=path.stat().st_mode & 0o7777)
    return _PathSnapshot("missing")


def _remove_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def _restore_path(path: Path, snapshot: _PathSnapshot) -> None:
    if snapshot.kind == "missing":
        _remove_path(path)
        return
    if snapshot.kind == "symlink":
        if not path.is_symlink() or os.readlink(path) != snapshot.link_target:
            _remove_path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.symlink_to(snapshot.link_target)
        return
    if snapshot.kind == "directory":
        if not path.is_dir() or path.is_symlink():
            _remove_path(path)
            path.mkdir(parents=True, exist_ok=True)
        os.chmod(path, snapshot.mode)
        return
    current = _path_snapshot(path)
    if current.kind != "file" or current.contents != snapshot.contents:
        _remove_path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(snapshot.contents)
    os.chmod(path, snapshot.mode)


def _git_changed_paths(root: Path) -> set[str]:
    tracked = subprocess.run(
        ["git", "diff", "--name-only", "-z", "HEAD", "--"],
        cwd=root,
        capture_output=True,
        check=True,
    ).stdout
    untracked = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard", "-z"],
        cwd=root,
        capture_output=True,
        check=True,
    ).stdout
    return {
        raw.decode("utf-8", errors="surrogateescape")
        for raw in (tracked + untracked).split(b"\0")
        if raw
    }


def _git_index_state(root: Path) -> tuple[Path, _PathSnapshot, bytes]:
    raw_path = subprocess.run(
        ["git", "rev-parse", "--git-path", "index"],
        cwd=root,
        capture_output=True,
        check=True,
        text=True,
    ).stdout.strip()
    index_path = Path(raw_path)
    if not index_path.is_absolute():
        index_path = root / index_path
    index_path = index_path.resolve()
    staged = subprocess.run(
        ["git", "ls-files", "--stage", "-z"],
        cwd=root,
        capture_output=True,
        check=True,
    ).stdout
    return index_path, _path_snapshot(index_path), staged


def _snapshot_attempt(
    kernel_path: str,
    workspace: str,
    allowed_paths: list[str] | None = None,
) -> _AttemptSnapshot:
    target_path = Path(kernel_path).resolve()
    root = Path(_workspace_root(kernel_path, workspace)).resolve()
    try:
        target = str(target_path.relative_to(root))
        allowed = {target}
        for value in allowed_paths or []:
            path = Path(value).expanduser()
            if not path.is_absolute():
                path = root / path
            allowed.add(str(path.resolve(strict=False).relative_to(root)))
        changed = _git_changed_paths(root)
        index_path, index_before, staged_before = _git_index_state(root)
    except (ValueError, OSError, subprocess.SubprocessError):
        root = target_path.parent
        target = target_path.name
        allowed = {target}
        changed = set()
        index_path = None
        index_before = None
        staged_before = None
    paths = changed | allowed
    return _AttemptSnapshot(
        root=root,
        target=target,
        allowed=allowed,
        changed_before=changed,
        paths_before={path: _path_snapshot(root / path) for path in paths},
        index_path=index_path,
        index_before=index_before,
        staged_before=staged_before,
    )


def _rollback_attempt(snapshot: _AttemptSnapshot) -> None:
    try:
        changed_after = _git_changed_paths(snapshot.root)
    except (OSError, subprocess.SubprocessError):
        changed_after = {snapshot.target}
    for relative in changed_after | snapshot.changed_before | snapshot.allowed:
        path = snapshot.root / relative
        before = snapshot.paths_before.get(relative)
        try:
            if before is not None:
                _restore_path(path, before)
            else:
                tracked = (
                    subprocess.run(
                        ["git", "ls-files", "--error-unmatch", "--", relative],
                        cwd=snapshot.root,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=False,
                    ).returncode
                    == 0
                )
                if tracked:
                    subprocess.run(
                        [
                            "git",
                            "restore",
                            "--source=HEAD",
                            "--staged",
                            "--worktree",
                            "--",
                            relative,
                        ],
                        cwd=snapshot.root,
                        capture_output=True,
                        check=True,
                    )
                else:
                    _remove_path(path)
        except (OSError, subprocess.SubprocessError) as exc:
            print(
                f"  Warning: could not restore {path} after failed Codex turn: {exc}",
                file=sys.stderr,
            )
    if snapshot.index_path is not None and snapshot.index_before is not None:
        try:
            _restore_path(snapshot.index_path, snapshot.index_before)
        except OSError as exc:
            print(
                f"  Warning: could not restore the Git index after failed Codex turn: {exc}",
                file=sys.stderr,
            )


def _outside_attempt_changes(snapshot: _AttemptSnapshot) -> list[str]:
    try:
        changed_after = _git_changed_paths(snapshot.root)
    except (OSError, subprocess.SubprocessError):
        return []
    outside: list[str] = []
    for relative in (changed_after | snapshot.changed_before) - snapshot.allowed:
        before = snapshot.paths_before.get(relative)
        if before is None or _path_snapshot(snapshot.root / relative) != before:
            outside.append(relative)
    return sorted(outside)


def _target_changed(snapshot: _AttemptSnapshot) -> bool:
    """Return whether this Codex attempt actually changed the target kernel."""
    return _path_snapshot(snapshot.root / snapshot.target) != snapshot.paths_before[snapshot.target]


def _index_changed(snapshot: _AttemptSnapshot) -> bool:
    """Return whether Codex changed staged state during this loop attempt."""
    if snapshot.staged_before is None:
        return False
    try:
        staged = subprocess.run(
            ["git", "ls-files", "--stage", "-z"],
            cwd=snapshot.root,
            capture_output=True,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return True
    return staged != snapshot.staged_before


def _single_fellow_context(config: Config, fellow_name: str) -> str:
    try:
        from kernel_agents.fellows.base import build_single_fellow_prompt

        return build_single_fellow_prompt(config, fellow_name)
    except Exception as exc:  # noqa: BLE001 - optional expertise, not launch-critical
        print(
            f"  Warning: fellow prompt load failed for {fellow_name} ({exc}); "
            "using generic Codex prompt",
            file=sys.stderr,
        )
        return ""


def make_codex_agent_fn(
    config: Config,
    program_md: str,
    fellow_name: str = "triton-fellow",
    pre_task_context: str = "",
    usage: UsageAccumulator | None = None,
) -> Callable[[str, str], Awaitable[str]]:
    """Create the flat optimization-loop callback backed by ``codex exec``."""
    expertise = _single_fellow_context(config, fellow_name)
    program_md, pre_task_context, _ = apply_lean_prompt_budget(
        config,
        program_md=program_md,
        pre_task_context=pre_task_context,
    )
    if config.lean_mode and not config.lean_include_fellow_prompt and expertise:
        expertise = (
            "Full fellow prompt omitted by KernelForge lean mode. Use the task "
            "contract, measured history, current kernel, and on-demand reads "
            "from the knowledge sources the program names (in AKLR, the "
            "kernel-optimization-book) instead of carrying a large static "
            "backend prompt."
        )
    stable_context = f"""\
You are the {fellow_name} GPU-kernel optimization agent in KernelForge.

## Program
{program_md}

{f"## Prior knowledge{chr(10)}{pre_task_context}" if pre_task_context else ""}

{f"## Backend expertise (reference){chr(10)}{expertise}" if expertise else ""}
{lean_policy_section(config)}
{production_quality_section()}

## Runtime contract (overrides workflow text in the reference material)
Make exactly ONE logical edit to the target kernel per invocation. Do not edit
unrelated files, stage changes, commit, push, build, test, benchmark, or launch
a long-running job: KernelForge performs validation and benchmarking immediately
after your edit. You may inspect files and recent history with shell commands.
Consult the knowledge sources the program names (in AKLR, the
kernel-optimization-book) before editing. Finish with one
concise sentence explaining what changed and why it should improve the measured
bottleneck.
"""

    async def agent_fn(kernel_path: str, experiment_history: str) -> str:
        # Never leak grounding evidence from a previous iteration if this call
        # fails before Codex emits events.
        agent_fn.reads_this_call = []
        _, _, history_for_prompt = apply_lean_prompt_budget(
            config,
            program_md="",
            pre_task_context="",
            experiment_history=experiment_history,
        )
        prompt = f"""\
{stable_context}

## Target kernel
{Path(kernel_path).resolve()}

## Recent iterations
{history_for_prompt or "(none — this is iteration 1)"}

Inspect the current kernel and make one change now.
"""
        snapshot = _snapshot_attempt(kernel_path, config.workspace)
        try:
            result = await run_codex_exec(
                prompt,
                cwd=_workspace_root(kernel_path, config.workspace),
                model=config.codex_model,
                reasoning_effort=config.lean_effort,
                cli_path=config.codex_cli,
                timeout_sec=config.codex_timeout_sec,
                sandbox="workspace-write",
                restrict_tmp=True,
                usage=usage,
                usage_label="flat_builder",
                runtime=config.codex_runtime,
                compact_token_limit=config.codex_compact_token_limit,
            )
            _guard_codex_result(config, result)
            if _index_changed(snapshot):
                raise RuntimeError("Codex changed the Git index; loop turns must not stage files")
            outside = _outside_attempt_changes(snapshot)
            if outside:
                raise RuntimeError(
                    "Codex edited files outside the target kernel: " + ", ".join(outside)
                )
            if not _target_changed(snapshot):
                raise RuntimeError("Codex completed without editing the target kernel")
            agent_fn.reads_this_call = result.knowledge_reads
            rationale = result.final_text.strip()
            return rationale[:200] if rationale else "Codex made an edit without a rationale"
        except BaseException:
            _rollback_attempt(snapshot)
            agent_fn.reads_this_call = []
            raise

    agent_fn.reads_this_call = []
    return agent_fn


def _verdict(text: str) -> str:
    return "REVISE" if "VERDICT: REVISE" in text.upper() else "APPROVE"


def _revision_class(text: str) -> str:
    """Classify a rejected design without guessing when the field is absent."""
    match = re.search(r"\bREVISE_CLASS\s*:\s*(FATAL|FIXABLE)\b", text, re.IGNORECASE)
    return match.group(1).upper() if match else "FIXABLE"


def _plan_requests_no_patch(change: str) -> bool:
    """Return whether the structured CHANGE field explicitly declines an edit."""
    return bool(
        re.match(
            r"^\s*(?:NO[_ -]?PATCH|NO[_ -]?CHANGE)(?:\b|\s*[.:\N{EM DASH}\N{EN DASH}])",
            change,
            re.IGNORECASE,
        )
    )


def _loop_profiler_evidence(experiment_history: str) -> str:
    prefix = "[PROFILER EVIDENCE] "
    for line in experiment_history.splitlines():
        if line.startswith(prefix):
            return line[len(prefix):].strip()
    return ""


def make_codex_trio_agent_fn(
    config: Config,
    program_md: str,
    fellow_name: str = "triton-fellow",
    pre_task_context: str = "",
    driver_script: str | None = None,
    primary_shape: dict | None = None,
    max_revision_rounds: int = 1,
    usage: UsageAccumulator | None = None,
    required_plan_terms: tuple[str, ...] = (),
    forbidden_plan_terms: tuple[str, ...] = (),
) -> Callable[[str, str], Awaitable[str]]:
    """Codex implementation of Builder + design/implementation critic mode."""
    expertise = _single_fellow_context(config, fellow_name)
    program_md, pre_task_context, _ = apply_lean_prompt_budget(
        config,
        program_md=program_md,
        pre_task_context=pre_task_context,
    )

    def bounded(text: str, label: str, max_chars: int | None = None) -> str:
        if not config.lean_mode:
            return text
        return limit_text(
            text,
            label=label,
            max_chars=max_chars or config.lean_max_context_chars,
        )

    if config.lean_mode and not config.lean_include_fellow_prompt and expertise:
        expertise = (
            "Full fellow prompt omitted by KernelForge lean mode. Use the task "
            "contract, measured history, current kernel, and on-demand reads "
            "from the knowledge sources the program names (in AKLR, the "
            "kernel-optimization-book) instead of carrying a large static "
            "backend prompt."
        )
    shape_arg = ",".join(f"{k}={v}" for k, v in (primary_shape or {}).items())
    backend = fellow_name.split("-", 1)[0]
    knowledge_dir = Path(config.knowledge_dir).resolve()
    required_kb_files = required_grounding_files(backend, knowledge_dir)
    required_plan_terms = tuple(
        term.strip().casefold() for term in required_plan_terms if term.strip()
    )
    forbidden_plan_terms = tuple(
        term.strip().casefold() for term in forbidden_plan_terms if term.strip()
    )
    plan_policy = ""
    if required_plan_terms or forbidden_plan_terms:
        lines = [
            "## Host-selected mechanism policy",
            (
                "The CHANGE line must obey this deterministic task policy. Return "
                "CHANGE: NO_PATCH when it cannot be satisfied; do not substitute "
                "another mechanism."
            ),
        ]
        if required_plan_terms:
            lines.append("Required CHANGE terms: " + ", ".join(required_plan_terms))
        if forbidden_plan_terms:
            lines.append("Forbidden CHANGE terms: " + ", ".join(forbidden_plan_terms))
        plan_policy = "\n".join(lines)

    preloaded_kb: list[tuple[Path, str]] = []
    for kb_file in required_kb_files:
        try:
            preloaded_kb.append((kb_file, kb_file.read_text(errors="replace")))
        except OSError as exc:
            print(f"  [trio:grounding-gate] could not preload {kb_file}: {exc}", flush=True)

    def kb_requirements(paths: list[Path] | None = None) -> str:
        selected = required_kb_files if paths is None else paths
        if not selected:
            return "(no backend/architecture grounding files are installed)"
        return "\n".join(f"- {path}" for path in selected)

    def preloaded_kb_context() -> str:
        if not preloaded_kb:
            return "(none; use shell reads for the required paths above)"
        rendered = "\n\n".join(
            f"--- BEGIN REQUIRED KB: {path} ---\n"
            f"{text}\n"
            f"--- END REQUIRED KB: {path} ---"
            for path, text in preloaded_kb
        )
        return bounded(
            rendered,
            "preloaded grounding",
            max(config.lean_max_context_chars, 6000),
        )

    def record_grounding_reads(current: list[str], additions: list[str]) -> None:
        """Append grounding evidence without duplicating relative/absolute paths."""
        known = {
            tuple(Path(path).parts[-2:]) if len(Path(path).parts) >= 2 else (path,)
            for path in current
        }
        for path in additions:
            parts = Path(path).parts
            key = tuple(parts[-2:]) if len(parts) >= 2 else (path,)
            if path and key not in known:
                current.append(path)
                known.add(key)

    async def profile() -> str:
        if not driver_script:
            return "(profiling unavailable; state that static attribution is unverified)"
        command = [sys.executable, driver_script, "--profile"]
        if shape_arg:
            command.extend(["--shape", shape_arg])
        process = None
        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=(os.name == "posix"),
            )
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=480)
        except asyncio.TimeoutError as exc:
            if process is not None:
                await _kill_and_reap(process)
            return f"(profiling failed: {exc}; use static analysis and mark it unverified)"
        except asyncio.CancelledError:
            if process is not None:
                await _kill_and_reap(process)
            raise
        except OSError as exc:
            if process is not None:
                await _kill_and_reap(process)
            return f"(profiling failed: {exc}; use static analysis and mark it unverified)"
        except Exception as exc:  # noqa: BLE001 - profiler failure is non-fatal
            if process is not None:
                await _kill_and_reap(process)
            return f"(profiling failed: {exc}; use static analysis and mark it unverified)"
        output = stdout.decode(errors="replace").strip()
        if process.returncode or not output:
            tail = stderr.decode(errors="replace").strip()[-300:]
            return f"(profiling produced no data; stderr tail: {tail})"
        return output

    async def ask(
        prompt: str,
        cwd: str,
        *,
        writable: bool,
        usage_label: str,
    ) -> CodexExecResult:
        last_error: Exception | None = None
        for attempt in (1, 2):
            try:
                result = await run_codex_exec(
                    prompt,
                    cwd=cwd,
                    model=config.codex_model,
                    # In lean mode, bound the reasoning spend of read-only
                    # architecture and critic roles. Builder implementation
                    # calls deliberately inherit the operator's Codex effort.
                    reasoning_effort=(
                        config.lean_effort
                        if config.lean_mode and not writable
                        else ""
                    ),
                    cli_path=config.codex_cli,
                    timeout_sec=config.codex_timeout_sec,
                    sandbox="workspace-write" if writable else "read-only",
                    runtime=config.codex_runtime,
                    compact_token_limit=config.codex_compact_token_limit,
                    # The optimized kernel normally lives in a separate checkout.
                    # Give read-only trio phases explicit access to KernelForge's
                    # KB without making that repository writable during
                    # implementation turns.
                    additional_dirs=(
                        None
                        if writable or config.codex_patch_only
                        else [str(knowledge_dir)]
                    ),
                    restrict_tmp=writable,
                    usage=usage,
                    usage_label=usage_label,
                )
                _guard_codex_result(config, result)
                if config.codex_patch_only and result.commands:
                    raise RuntimeError(
                        "Codex trio patch-only role used shell commands: "
                        + "; ".join(command[:120] for command in result.commands[:3])
                    )
                return result
            except SDKResultError as exc:
                if not exc.retryable:
                    raise
                last_error = exc
            except Exception as exc:  # noqa: BLE001 - transient CLI boundary
                last_error = exc
            if attempt == 1:
                detail = f"{type(last_error).__name__}: {last_error!r}"
                print(
                    f"  [codex-trio] query failed ({detail}); retrying once in 5s...",
                    flush=True,
                )
                await asyncio.sleep(5)
        assert last_error is not None
        raise last_error

    async def _run_trio(kernel_path: str, experiment_history: str) -> str:
        agent_fn.reads_this_call = []
        cwd = _workspace_root(kernel_path, config.workspace)
        _, _, history_for_prompt = apply_lean_prompt_budget(
            config,
            program_md="",
            pre_task_context="",
            experiment_history=experiment_history,
        )
        # IterationLoop already ran the configured host/container rocprofv3
        # harness and merged all compatible counter passes. Prefer that complete
        # evidence over the optional, non-standard driver ``--profile`` hook.
        measured = _loop_profiler_evidence(experiment_history) or await profile()
        measured = bounded(measured, "profiler evidence", 3000)
        shared_excerpt = ""
        rewrite_reason = ""
        if config.codex_patch_only:
            from kernel_agents.orchestrator.patch_only import target_kernel_excerpt

            shared_excerpt = target_kernel_excerpt(
                Path(kernel_path).read_text(errors="replace"),
                program_md,
                config,
            )
        source_contract = (
            "Use only the host-selected source excerpt and preloaded knowledge below; "
            "do not run shell commands or read the repository."
            if config.codex_patch_only
            else "Read the target kernel and required knowledge with Codex's native tools."
        )
        common = f"""\
## KernelForge task
Target: {Path(kernel_path).resolve()}

{program_md}

{f"Prior knowledge:{chr(10)}{pre_task_context}" if pre_task_context else ""}
{f"Backend expertise:{chr(10)}{expertise}" if expertise else ""}
{lean_policy_section(config)}
{production_quality_section()}
{plan_policy}

Runtime contract: Claude-specific tool names in the expertise text are
reference-only. {source_contract} Do not build, test, benchmark, stage, commit,
or push; KernelForge owns those actions after the trio returns.

{f'''## Host-selected target excerpt
```text
{shared_excerpt}
```''' if shared_excerpt else ''}
"""
        plan_prompt = f"""\
You are the Builder in the PLAN phase. Do not edit any file. Use the supplied
source and grounding evidence, measured profile, and recent experiment history
to propose exactly one concrete performance change.

Start from the engineering roofline. Partition the measured latency gap across
compulsory compute/traffic, occupancy or producer parallelism, synchronization
or launch, and an explicit unknown residual. Do not select a lever until this
gap distribution shows which removable term it attacks. If the evidence cannot
support a numerical distribution, say so instead of inventing one.

The required grounding files are listed below. These are absolute paths because
the target kernel may be in a different checkout from KernelForge:
{kb_requirements()}

KernelForge has also preloaded the exact contents of successfully opened
required files below. This orchestrator-owned content is authoritative
grounding evidence; do not spend another turn re-reading a preloaded file.

## Preloaded required grounding
{preloaded_kb_context()}

Return labelled lines: ROOFLINE, GAP_DISTRIBUTION, PROFILE, KB_BASIS,
BOTTLENECK, CHANGE, LOCATION, EXPECTED, RISKS, TEST. When every in-scope lever
is ruled out by measured evidence or a hard correctness constraint, use
`CHANGE: NO_PATCH - <concise evidence-backed reason>` instead of inventing an
edit.

{common}

## Measured profile
{measured}

## Recent iterations
{history_for_prompt or "(none)"}
"""
        plan_result = await ask(
            plan_prompt, cwd, writable=False, usage_label="trio_plan"
        )
        plan = bounded(plan_result.final_text, "builder plan")
        grounding_reads = [str(path) for path, _ in preloaded_kb]
        record_grounding_reads(grounding_reads, plan_result.knowledge_reads)
        for grounding_revision in range(2):
            gaps = grounding_gaps(backend, grounding_reads, knowledge_dir)
            if not gaps:
                break
            print(
                "  [trio:grounding-gate] REVISE — Codex missed "
                f"{len(gaps)} required knowledge-base file(s)",
                flush=True,
            )
            plan_result = await ask(
                f"""\
You are the Builder revising an ungrounded PLAN. Do not edit files. Before
answering, use a shell read command on every still-missing absolute path below.
Then restate exactly one plan using specific guidance from those files in
KB_BASIS.

## Still-missing required reads
{kb_requirements([Path(path) for path in gaps])}

{common}
## Measured profile
{measured}
## Previous ungrounded plan
{plan}
""",
                cwd,
                writable=False,
                usage_label="trio_grounding_revision",
            )
            plan = bounded(plan_result.final_text, "grounding revision")
            record_grounding_reads(grounding_reads, plan_result.knowledge_reads)
        gaps = grounding_gaps(backend, grounding_reads, knowledge_dir)
        if gaps:
            raise RuntimeError(
                "Codex trio grounding failed after 2 revisions; missing: "
                + ", ".join(gaps)
            )
        print(
            f"  [trio:plan] Codex consulted {len(grounding_reads)} knowledge-base path(s)",
            flush=True,
        )
        plan_change = next(
            (
                line.split(":", 1)[1].strip()
                for line in plan.splitlines()
                if line.strip().upper().startswith("CHANGE:")
            ),
            "",
        )
        if plan_change:
            print(f"  [trio:plan] change: {plan_change[:600]}", flush=True)
        normalized_change = plan_change.casefold()
        missing_terms = [
            term for term in required_plan_terms if term not in normalized_change
        ]
        forbidden_terms = [
            term for term in forbidden_plan_terms if term in normalized_change
        ]
        if missing_terms or forbidden_terms:
            issues = []
            if missing_terms:
                issues.append("missing required term(s): " + ", ".join(missing_terms))
            if forbidden_terms:
                issues.append("used forbidden term(s): " + ", ".join(forbidden_terms))
            feedback = "; ".join(issues)
            print(f"  [trio:plan-policy] REJECT — {feedback}", flush=True)
            agent_fn.reads_this_call = grounding_reads
            agent_fn.no_change_this_call = True
            agent_fn.no_candidate_status = "design_rejected"
            return f"[codex trio plan=REJECT host-policy] {feedback}"[:600]

        design = ""
        design_verdict = "APPROVE"
        design_rounds = 0
        evidence_policy = (
            "Patch-only roles cannot run tools or collect new measurements. Mark "
            "a blocker FATAL when the task requires empirical evidence or a hardware "
            "primitive that is absent from the supplied material. Use FIXABLE only "
            "when arithmetic, a lane mapping, or wording can be completed entirely "
            "from the supplied source and evidence without changing the lever. "
            "Concrete API signatures, instruction spellings, and lane mappings that "
            "the task explicitly labels host-proven are supplied evidence; do not "
            "require a new mechanism to already exist in the target source."
            if config.codex_patch_only
            else "A FIXABLE revision must state exactly which available evidence or read resolves it."
        )
        for revision in range(max_revision_rounds + 1):
            design_result = await ask(
                f"""\
You are KernelForge's GPU-kernel design critic. Review the proposed plan against
the measured profile and task. Do not edit files. End with exactly
`VERDICT: APPROVE` or `VERDICT: REVISE`, followed by concise actionable issues.
Reject a plan that lacks a roofline gap distribution, attacks a non-dominant
term, or cannot close a quantified part of the current gap.
The campaign's final roofline target is not automatically a per-candidate
admission threshold. Approve a quantified monotonic intermediate step when it
meets the task's explicit per-candidate minimum and can advance the accepted
best; the host KEEP gate remains authoritative. For REVISE, return
`REVISE_CLASS: FATAL` when the lever cannot beat the incumbent or cannot meet an
explicit per-candidate minimum even under its optimistic bound, violates a hard
contract, or repeats a closed family. Do not mark a lever FATAL solely because
one candidate cannot reach the final campaign target; otherwise return
`REVISE_CLASS: FIXABLE`.

This is the PLAN review. Do not request a source diff or implementation output.
{evidence_policy}

{common}
## Measured profile
{measured}
## Builder plan
{plan}
""",
                cwd,
                writable=False,
                usage_label=f"trio_design_critic_{revision}",
            )
            design_rounds += 1
            design = bounded(design_result.final_text, "design critique")
            design_verdict = _verdict(design)
            print(f"  [trio:design-critic] {design_verdict} (round {revision})", flush=True)
            if design_verdict != "APPROVE":
                feedback = " ".join(design.split())[:1200]
                print(f"  [trio:design-critic] feedback: {feedback}", flush=True)
            if (
                design_verdict == "APPROVE"
                or _revision_class(design) == "FATAL"
                or revision == max_revision_rounds
            ):
                break
            revised = await ask(
                f"""\
You are the Builder revising a plan. Do not edit files. Address every BLOCKER,
keep exactly one logical change, and return the required labelled plan fields.

{common}
## Measured profile
{measured}
## Previous plan
{plan}
## Critic feedback
{design}
""",
                cwd,
                writable=False,
                usage_label=f"trio_plan_revision_{revision}",
            )
            plan = bounded(revised.final_text, "revised builder plan")
            record_grounding_reads(grounding_reads, revised.knowledge_reads)

        if design_verdict != "APPROVE":
            feedback = " ".join(design.split())[:1200]
            # A rejected design is a valid no-candidate outcome, not a provider
            # or implementation failure. Preserve the critic's blockers so the
            # next self-evolving run can demand the missing proof instead of
            # retrying the same design from scratch.
            agent_fn.reads_this_call = grounding_reads
            agent_fn.no_change_this_call = True
            agent_fn.no_candidate_status = "design_rejected"
            return (
                f"[codex trio plan=REJECT no-change rounds={design_rounds}] "
                f"{feedback}"
            )[:600]

        if _plan_requests_no_patch(plan_change):
            # The independent critic has confirmed that the evidence does not
            # support an implementable candidate. Stop before the costly
            # implementation/review pair and let the outer loop record a true
            # no-candidate outcome rather than an agent error or fake revert.
            agent_fn.reads_this_call = grounding_reads
            agent_fn.no_change_this_call = True
            agent_fn.no_candidate_status = "no_change"
            return f"[codex trio plan={design_verdict} no-change] {plan_change}"[:200]

        implementation_prompt = f"""\
You are the {fellow_name} Builder in the IMPLEMENT phase. Implement exactly the
single approved plan below in the target kernel. Do not change unrelated files,
commit, push, build, test, or benchmark; KernelForge performs those steps. End
with `IMPLEMENTED: <one-sentence rationale>`.

{common}
## Approved plan
{plan}
"""
        if config.codex_patch_only:
            from kernel_agents.orchestrator.patch_only import (
                make_codex_patch_only_agent_fn,
            )

            patch_agent = make_codex_patch_only_agent_fn(
                config,
                program_md=f"{program_md}\n\n## Approved trio plan\n{plan}",
                fellow_name=fellow_name,
                pre_task_context=pre_task_context,
                usage=usage,
                usage_label="trio_implementation",
            )
            patch_rationale = await patch_agent(kernel_path, history_for_prompt)
            rewrite_reason = str(
                getattr(patch_agent, "last_rewrite_reason", "") or ""
            ).strip()
            implementation_text = f"IMPLEMENTED: {patch_rationale}"
        else:
            implementation = await ask(
                implementation_prompt,
                cwd,
                writable=True,
                usage_label="trio_implementation",
            )
            implementation_text = bounded(implementation.final_text, "builder report")

        target_rel = str(Path(kernel_path).resolve().relative_to(Path(cwd).resolve()))
        review_rels = {target_rel}
        if config.codex_patch_only:
            from kernel_agents.orchestrator.patch_only import _extra_patch_paths

            review_rels.update(_extra_patch_paths(config, Path(cwd)))
        review_diff = bounded(
            _direct_dirty_diff(Path(cwd), review_rels),
            "host-captured kernel diff",
            config.codex_patch_only_max_kernel_chars,
        )
        if config.codex_patch_only and not review_diff.strip():
            raise RuntimeError(
                "Codex trio patch-only implementation produced no kernel diff"
            )

        impl_verdict = "APPROVE"
        critique = ""
        for revision in range(max_revision_rounds + 1):
            review = await ask(
                f"""\
You are KernelForge's implementation critic. Inspect the actual uncommitted git
diff and compare it with the approved plan. Do not edit files. Check numerical
correctness, scope, VGPR/LDS/occupancy risks, and backend pitfalls. End with
exactly `VERDICT: APPROVE` or `VERDICT: REVISE`.

The Builder is explicitly prohibited from building, testing, benchmarking, or
profiling during this phase. Do not issue `VERDICT: REVISE` solely because
compiled resources, lowered ISA, runtime correctness, or timing evidence is
not available yet. Identify those as mandatory post-trio validation gates for
the outer KernelForge loop. Use REVISE only for a blocker visible in the
source/diff or a mismatch with the approved plan.

{common}
## Approved plan
{plan}
## Builder report
{implementation_text}
## Host-captured kernel diff
```diff
{review_diff}
```
""",
                cwd,
                writable=False,
                usage_label=f"trio_impl_critic_{revision}",
            )
            critique = bounded(review.final_text, "implementation critique")
            impl_verdict = _verdict(critique)
            print(f"  [trio:impl-critic] {impl_verdict} (round {revision})", flush=True)
            if impl_verdict != "APPROVE":
                feedback = " ".join(critique.split())[:1200]
                print(f"  [trio:impl-critic] feedback: {feedback}", flush=True)
            if impl_verdict == "APPROVE" or revision == max_revision_rounds:
                break
            fix_prompt = f"""\
You are the {fellow_name} Builder. Fix the existing uncommitted edit to address
the critic's BLOCKER feedback while preserving the one approved logical change.
Do not commit, build, test, or benchmark. End with `IMPLEMENTED: ...`.

{common}
## Approved plan
{plan}
## Current report
{implementation_text}
## Critic feedback
{critique}
"""
            if config.codex_patch_only:
                # A patch-only revision is a replacement candidate, not a
                # patch stacked on the critic-rejected dirty worktree. Restore
                # the host-owned draft so the next response applies to the
                # same authoritative base excerpt.
                _restore_direct_patch_candidate(Path(cwd), review_rels)
                patch_agent = make_codex_patch_only_agent_fn(
                    config,
                    program_md=(
                        f"{program_md}\n\n## Approved trio plan\n{plan}"
                        f"\n\n## Implementation critic\n{critique}"
                        f"\n\n## Rejected candidate diff\n```diff\n"
                        f"{review_diff}\n```"
                    ),
                    fellow_name=fellow_name,
                    pre_task_context=pre_task_context,
                    usage=usage,
                    usage_label=f"trio_implementation_revision_{revision}",
                )
                patch_rationale = await patch_agent(kernel_path, history_for_prompt)
                rewrite_reason = str(
                    getattr(patch_agent, "last_rewrite_reason", "") or ""
                ).strip()
                implementation_text = f"IMPLEMENTED: {patch_rationale}"
            else:
                fixed = await ask(
                    fix_prompt,
                    cwd,
                    writable=True,
                    usage_label=f"trio_implementation_revision_{revision}",
                )
                implementation_text = bounded(
                    fixed.final_text, "revised builder report"
                )
            review_diff = bounded(
                _direct_dirty_diff(Path(cwd), review_rels),
                "host-captured kernel diff",
                config.codex_patch_only_max_kernel_chars,
            )

        if impl_verdict != "APPROVE":
            feedback = " ".join(critique.split())[:1200]
            raise RuntimeError(
                "Codex trio implementation critic rejected the edit after "
                f"{max_revision_rounds + 1} review round(s): {feedback}"
            )

        summary = next(
            (
                line.split(":", 1)[1].strip()
                for line in implementation_text.splitlines()
                if line.strip().upper().startswith("IMPLEMENTED:")
            ),
            implementation_text.strip().splitlines()[0]
            if implementation_text.strip()
            else "Codex trio edited the kernel",
        )
        # Expose normalized command-read evidence to the outer loop. This makes
        # --enforce-grounding authoritative for Codex trio as well as flat mode.
        agent_fn.reads_this_call = grounding_reads
        agent_fn.last_rewrite_reason = rewrite_reason
        return f"[codex trio plan={design_verdict} impl={impl_verdict}] {summary}"[:200]

    async def agent_fn(kernel_path: str, experiment_history: str) -> str:
        agent_fn.no_change_this_call = False
        agent_fn.no_candidate_status = ""
        agent_fn.last_rewrite_reason = ""
        extra_paths = (
            [
                item.strip()
                for item in config.codex_patch_only_extra_files.split(",")
                if item.strip()
            ]
            if config.codex_patch_only
            else []
        )
        snapshot = _snapshot_attempt(
            kernel_path,
            config.workspace,
            allowed_paths=extra_paths,
        )
        try:
            rationale = await _run_trio(kernel_path, experiment_history)
            if _index_changed(snapshot):
                raise RuntimeError("Codex changed the Git index; loop turns must not stage files")
            outside = _outside_attempt_changes(snapshot)
            if outside:
                raise RuntimeError(
                    "Codex edited files outside the target kernel: " + ", ".join(outside)
                )
            if not _target_changed(snapshot) and not agent_fn.no_change_this_call:
                raise RuntimeError("Codex completed without editing the target kernel")
            return rationale
        except BaseException:
            _rollback_attempt(snapshot)
            agent_fn.reads_this_call = []
            agent_fn.no_candidate_status = ""
            agent_fn.last_rewrite_reason = ""
            raise

    agent_fn.reads_this_call = []
    agent_fn.no_change_this_call = False
    agent_fn.no_candidate_status = ""
    agent_fn.last_rewrite_reason = ""
    return agent_fn


@dataclass(frozen=True)
class _CodexShapeGate:
    max_candidate_ms: float
    max_ratio: float


@dataclass(frozen=True)
class _CodexSelfAttestedTerminalEvidenceConfig:
    trust: str
    state_field: str
    shapes: dict[str, _CodexShapeGate]
    min_candidate_samples: int
    min_reference_samples: int
    require_pairwise_ratio: bool
    pairwise_ratio_waiver: str | None
    correctness_shapes: tuple[str, ...]
    resource_limits: dict[str, float]
    required_artifacts: tuple[str, ...]
    require_round_advance: bool
    require_experiment_ids: bool


@dataclass(frozen=True)
class _CodexKernelArtifactConfig:
    state_field: str
    bundle_root: Path
    bundle_device: int
    bundle_inode: int
    role: str
    workspace_path: Path
    workspace_mode: int
    workspace_parent_device: int
    workspace_parent_inode: int


@dataclass(frozen=True)
class _CodexEvidenceArtifact:
    role: str
    bundle_path: Path
    sha256: str
    cas_name: str | None = None


@dataclass(frozen=True)
class _CodexVerifiedArtifact:
    role: str
    bundle_path: Path
    sha256: str
    workspace_path: Path
    cas_name: str | None = None
    evidence_artifacts: tuple[_CodexEvidenceArtifact, ...] = ()


@dataclass(frozen=True)
class _CodexAcceptedState:
    verified: _CodexVerifiedArtifact
    state_sha256: str
    state_bytes_sha256: str
    state_cas_name: str
    status: str
    round: int
    active_review_id: str | None
    task_contract_sha256: str


@dataclass(frozen=True)
class _CodexRecoveryCandidate:
    verified: _CodexVerifiedArtifact
    campaign_root_device: int
    campaign_root_inode: int
    state_sha256: str
    state_bytes_sha256: str
    state_cas_name: str
    workspace_mode: int
    workspace_parent_device: int
    workspace_parent_inode: int
    payload: dict[str, Any]


@dataclass(frozen=True)
class _CodexCandidatePublication:
    verified: _CodexVerifiedArtifact
    recovery: _CodexRecoveryCandidate
    deferred_error: BaseException | None


@dataclass(frozen=True)
class _CodexCampaignConfig:
    root: Path
    root_device: int
    root_inode: int
    state_path: Path
    max_rounds: int
    max_seconds: float
    round_timeout_sec: int
    retry_max_attempts: int
    retry_backoff_sec: float
    retry_backoff_max_sec: float
    kernel_artifact: _CodexKernelArtifactConfig
    terminal_evidence: _CodexSelfAttestedTerminalEvidenceConfig | None


def _finite_config_number(value: Any, label: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool):
        raise _CodexConfigError(f"{label} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite number") from exc
    if not math.isfinite(number) or number < 0 or (number == 0 and not allow_zero):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{label} must be a finite {qualifier} number")
    return number


def _config_integer(
    value: Any,
    label: str,
    *,
    minimum: int,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _CodexConfigError(f"{label} must be an integer")
    if value < minimum or (maximum is not None and value > maximum):
        if maximum is None:
            qualifier = "positive" if minimum == 1 else f"at least {minimum}"
        else:
            qualifier = f"between {minimum} and {maximum}"
        raise ValueError(f"{label} must be {qualifier}")
    return value


def _codex_terminal_evidence_config(
    controller: dict[str, Any],
) -> _CodexSelfAttestedTerminalEvidenceConfig | None:
    """Parse machine-checked structure for self-attested terminal state data."""
    raw = controller.get("terminal_evidence")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise _CodexConfigError("campaign_controller.terminal_evidence must be a mapping")
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise _CodexConfigError("terminal_evidence.enabled must be a boolean")
    if not enabled:
        return None
    trust = raw.get("trust")
    if trust != "self_attested":
        raise ValueError(
            "terminal_evidence.trust must explicitly be 'self_attested'; "
            "the controller does not run an independent benchmark harness"
        )

    state_field = raw.get("state_field", "terminal_evidence")
    if not isinstance(state_field, str) or not state_field.strip():
        raise ValueError("terminal_evidence.state_field must be a non-empty string")

    raw_shapes = raw.get("shapes")
    if not isinstance(raw_shapes, dict) or not raw_shapes:
        raise ValueError("terminal_evidence.shapes must be a non-empty mapping")
    shapes: dict[str, _CodexShapeGate] = {}
    for raw_name, raw_gate in raw_shapes.items():
        name = str(raw_name).strip()
        if not name or not isinstance(raw_gate, dict):
            raise ValueError("each terminal_evidence.shapes entry must be a named mapping")
        max_ratio = _finite_config_number(
            raw_gate.get("max_ratio"),
            f"terminal_evidence.shapes.{name}.max_ratio",
        )
        if max_ratio >= 1.0:
            raise ValueError(
                f"terminal_evidence.shapes.{name}.max_ratio must be less than 1.0 to beat the baseline"
            )
        shapes[name] = _CodexShapeGate(
            max_candidate_ms=_finite_config_number(
                raw_gate.get("max_candidate_ms"),
                f"terminal_evidence.shapes.{name}.max_candidate_ms",
            ),
            max_ratio=max_ratio,
        )

    min_candidate_samples = _config_integer(
        raw.get("min_candidate_samples", 3),
        "terminal_evidence.min_candidate_samples",
        minimum=1,
    )
    min_reference_samples = _config_integer(
        raw.get("min_reference_samples", 3),
        "terminal_evidence.min_reference_samples",
        minimum=1,
    )

    raw_correctness = raw.get("correctness_shapes", list(shapes))
    if not isinstance(raw_correctness, list) or not raw_correctness:
        raise ValueError("terminal_evidence.correctness_shapes must be a non-empty list")
    correctness_shapes = tuple(str(shape).strip() for shape in raw_correctness)
    if any(not shape for shape in correctness_shapes):
        raise ValueError("terminal_evidence.correctness_shapes cannot contain blanks")

    raw_limits = raw.get("resource_limits")
    if not isinstance(raw_limits, dict) or not raw_limits:
        raise ValueError("terminal_evidence.resource_limits must be a non-empty mapping")
    resource_limits: dict[str, float] = {}
    for raw_name, raw_limit in raw_limits.items():
        name = str(raw_name).strip()
        if not name:
            raise ValueError("terminal_evidence.resource_limits cannot contain blank keys")
        resource_limits[name] = _finite_config_number(
            raw_limit,
            f"terminal_evidence.resource_limits.{name}",
            allow_zero=True,
        )

    raw_artifacts = raw.get("required_artifacts")
    if not isinstance(raw_artifacts, list) or not raw_artifacts:
        raise ValueError("terminal_evidence.required_artifacts must be a non-empty list")
    required_artifacts = tuple(str(role).strip() for role in raw_artifacts)
    if any(not role for role in required_artifacts):
        raise ValueError("terminal_evidence.required_artifacts cannot contain blanks")
    if len(set(required_artifacts)) != len(required_artifacts):
        raise ValueError("terminal_evidence.required_artifacts must be unique")

    boolean_defaults = {
        "require_round_advance": True,
        "require_experiment_ids": True,
        "require_pairwise_ratio": True,
    }
    for flag, default in boolean_defaults.items():
        if not isinstance(raw.get(flag, default), bool):
            raise _CodexConfigError(f"terminal_evidence.{flag} must be a boolean")
    if raw.get("require_round_advance", True) is not True:
        raise ValueError("terminal_evidence.require_round_advance cannot be disabled")
    pairwise_ratio_waiver = raw.get("pairwise_ratio_waiver")
    if raw.get("require_pairwise_ratio", True) is False and (
        not isinstance(pairwise_ratio_waiver, str) or not pairwise_ratio_waiver.strip()
    ):
        raise ValueError(
            "terminal_evidence.pairwise_ratio_waiver must explain why "
            "pairwise validation is disabled"
        )
    if pairwise_ratio_waiver is not None and not isinstance(
        pairwise_ratio_waiver,
        str,
    ):
        raise ValueError("terminal_evidence.pairwise_ratio_waiver must be a string")

    return _CodexSelfAttestedTerminalEvidenceConfig(
        trust=trust,
        state_field=state_field.strip(),
        shapes=shapes,
        min_candidate_samples=min_candidate_samples,
        min_reference_samples=min_reference_samples,
        require_pairwise_ratio=raw.get("require_pairwise_ratio", True),
        pairwise_ratio_waiver=(
            pairwise_ratio_waiver.strip() if isinstance(pairwise_ratio_waiver, str) else None
        ),
        correctness_shapes=correctness_shapes,
        resource_limits=resource_limits,
        required_artifacts=required_artifacts,
        require_round_advance=raw.get("require_round_advance", True),
        require_experiment_ids=raw.get("require_experiment_ids", True),
    )


def _path_is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _absolute_lexical_path(path: str | Path) -> Path:
    """Return an absolute normalized path without resolving symlinks."""
    return Path(os.path.abspath(os.fspath(Path(path).expanduser())))


def _open_directory_chain_no_symlinks(
    path: Path,
    *,
    create: bool = False,
    create_mode: int = 0o777,
) -> int:
    """Open an absolute directory by walking every component with openat()."""
    absolute = _absolute_lexical_path(path)
    if not absolute.is_absolute() or not absolute.anchor:
        raise OSError(f"directory path is not absolute: {absolute}")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    descriptor = os.open(absolute.anchor, flags)
    try:
        for part in absolute.parts[1:]:
            if part in {"", ".", ".."}:
                raise OSError(f"invalid directory component in {absolute}")
            try:
                next_descriptor = os.open(part, flags, dir_fd=descriptor)
            except FileNotFoundError:
                if not create:
                    raise
                try:
                    os.mkdir(part, create_mode, dir_fd=descriptor)
                except FileExistsError:
                    pass
                next_descriptor = os.open(part, flags, dir_fd=descriptor)
            child_stat = os.fstat(next_descriptor)
            if not stat.S_ISDIR(child_stat.st_mode):
                os.close(next_descriptor)
                raise OSError(f"directory component is not a directory: {part}")
            os.close(descriptor)
            descriptor = next_descriptor
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _open_pinned_directory(
    path: Path,
    *,
    expected_device: int,
    expected_inode: int,
    label: str,
) -> int:
    """Open a no-symlink directory chain and enforce its pinned identity."""
    try:
        descriptor = _open_directory_chain_no_symlinks(path)
        directory_stat = os.fstat(descriptor)
        if not stat.S_ISDIR(directory_stat.st_mode) or (
            directory_stat.st_dev,
            directory_stat.st_ino,
        ) != (expected_device, expected_inode):
            raise RuntimeError(f"{label} inode was replaced")
        return descriptor
    except RuntimeError:
        if "descriptor" in locals():
            os.close(descriptor)
        raise
    except OSError as exc:
        if "descriptor" in locals():
            os.close(descriptor)
        raise RuntimeError(f"cannot safely open {label} {path}: {exc}") from exc


def _verify_named_directory_identity(
    path: Path,
    *,
    expected_device: int,
    expected_inode: int,
    label: str,
) -> None:
    descriptor = _open_pinned_directory(
        path,
        expected_device=expected_device,
        expected_inode=expected_inode,
        label=label,
    )
    os.close(descriptor)


def _codex_kernel_artifact_config(
    controller: dict[str, Any],
    *,
    campaign_root: Path,
    campaign_root_device: int,
    campaign_root_inode: int,
    workspace: str,
) -> _CodexKernelArtifactConfig:
    raw = controller.get("kernel_artifact")
    if not isinstance(raw, dict):
        raise _CodexConfigError("campaign_controller.kernel_artifact must be a mapping")
    state_field = raw.get("state_field", "candidate_artifact")
    role = raw.get("role")
    bundle_value = raw.get("bundle_root")
    workspace_value = raw.get("workspace_path")
    workspace_mode = raw.get("workspace_mode")
    if not isinstance(state_field, str) or not state_field.strip():
        raise ValueError("kernel_artifact.state_field must be a non-empty string")
    if not isinstance(role, str) or not role.strip():
        raise ValueError("kernel_artifact.role must be a non-empty string")
    if not isinstance(bundle_value, str) or not bundle_value.strip():
        raise ValueError("kernel_artifact.bundle_root must be a relative path")
    bundle_relative = Path(bundle_value)
    if bundle_relative.is_absolute() or ".." in bundle_relative.parts:
        raise ValueError("kernel_artifact.bundle_root must be relative to campaign_state.root")
    bundle_root = campaign_root / bundle_relative
    if not _path_is_within(bundle_root, campaign_root):
        raise ValueError("kernel_artifact.bundle_root must stay inside campaign_state.root")
    try:
        current_fd = _open_pinned_directory(
            campaign_root,
            expected_device=campaign_root_device,
            expected_inode=campaign_root_inode,
            label="campaign root",
        )
        try:
            directory_flags = (
                os.O_RDONLY
                | getattr(os, "O_DIRECTORY", 0)
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_CLOEXEC", 0)
            )
            for part in bundle_relative.parts:
                try:
                    next_fd = os.open(part, directory_flags, dir_fd=current_fd)
                except FileNotFoundError:
                    try:
                        os.mkdir(part, 0o777, dir_fd=current_fd)
                    except FileExistsError:
                        pass
                    next_fd = os.open(part, directory_flags, dir_fd=current_fd)
                os.close(current_fd)
                current_fd = next_fd
            bundle_stat = os.fstat(current_fd)
            if not stat.S_ISDIR(bundle_stat.st_mode):
                raise ValueError("kernel_artifact.bundle_root must be a directory")
        finally:
            os.close(current_fd)
    except OSError as exc:
        raise ValueError(
            f"kernel_artifact.bundle_root cannot use symlinks or non-directories: {exc}"
        ) from exc
    if not isinstance(workspace_value, str) or not workspace_value.strip():
        raise ValueError("kernel_artifact.workspace_path must be a path")
    workspace_path = Path(workspace_value).expanduser()
    if not workspace_path.is_absolute():
        workspace_root = Path(workspace or Path.cwd()).expanduser().resolve()
        workspace_path = workspace_root / workspace_path
    workspace_path = workspace_path.resolve(strict=False)
    if (
        isinstance(workspace_mode, bool)
        or not isinstance(workspace_mode, int)
        or workspace_mode < 0
        or workspace_mode > 0o7777
    ):
        raise ValueError("kernel_artifact.workspace_mode must be an integer from 0 to 4095")
    try:
        workspace_parent_fd = _open_directory_chain_no_symlinks(workspace_path.parent)
    except OSError as exc:
        raise ValueError(
            "kernel_artifact.workspace_path parent must be an existing "
            f"non-symlink directory: {exc}"
        ) from exc
    try:
        workspace_parent_stat = os.fstat(workspace_parent_fd)
        workspace_flags = (
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        try:
            workspace_fd = os.open(
                workspace_path.name,
                workspace_flags,
                dir_fd=workspace_parent_fd,
            )
        except FileNotFoundError:
            workspace_fd = None
        except OSError as exc:
            raise ValueError(
                "kernel_artifact.workspace_path must name a regular, "
                f"non-symlink file when it exists: {exc}"
            ) from exc
        if workspace_fd is not None:
            try:
                if not stat.S_ISREG(os.fstat(workspace_fd).st_mode):
                    raise ValueError(
                        "kernel_artifact.workspace_path must name a regular file when it exists"
                    )
            finally:
                os.close(workspace_fd)
    finally:
        os.close(workspace_parent_fd)
    if _path_is_within(workspace_path, bundle_root):
        raise ValueError("kernel_artifact.workspace_path must be outside bundle_root")
    return _CodexKernelArtifactConfig(
        state_field=state_field.strip(),
        bundle_root=bundle_root,
        bundle_device=bundle_stat.st_dev,
        bundle_inode=bundle_stat.st_ino,
        role=role.strip(),
        workspace_path=workspace_path,
        workspace_mode=workspace_mode,
        workspace_parent_device=workspace_parent_stat.st_dev,
        workspace_parent_inode=workspace_parent_stat.st_ino,
    )


def _codex_campaign_root_hint(task: dict[str, Any]) -> Path | None:
    """Resolve a stable lexical identity used to find controller recovery state."""
    state = task.get("campaign_state")
    if not isinstance(state, dict):
        return None
    root_value = state.get("root")
    if not isinstance(root_value, str) or not root_value.strip():
        return None
    return _absolute_lexical_path(root_value)


def _codex_campaign_config(
    task: dict[str, Any],
    *,
    workspace: str = "",
) -> _CodexCampaignConfig | None:
    """Return machine-enforced direct-run campaign settings, when configured."""
    has_controller = "campaign_controller" in task
    has_state = "campaign_state" in task
    if not has_controller and not has_state:
        return None
    if not has_controller or not has_state:
        raise ValueError("campaign_controller and campaign_state must be configured together")
    controller = task.get("campaign_controller")
    state = task.get("campaign_state")
    if not isinstance(controller, dict):
        raise _CodexConfigError("campaign_controller must be a mapping")
    if not isinstance(state, dict):
        raise _CodexConfigError("campaign_state must be a mapping")
    root_value = state.get("root")
    if not isinstance(root_value, str) or not root_value.strip():
        raise ValueError("campaign_state.root is required when campaign_controller is configured")
    max_rounds = _config_integer(
        controller.get("max_rounds", 1),
        "campaign_controller.max_rounds",
        minimum=1,
    )
    round_timeout_sec = _config_integer(
        controller.get("round_timeout_sec", 0),
        "campaign_controller.round_timeout_sec",
        minimum=1,
    )
    retry_max_attempts = _config_integer(
        controller.get("retry_max_attempts", 2),
        "campaign_controller.retry_max_attempts",
        minimum=0,
        maximum=10,
    )
    max_hours = _finite_config_number(
        controller.get("max_hours", 0),
        "campaign_controller.max_hours",
    )
    retry_backoff_sec = _finite_config_number(
        controller.get("retry_backoff_sec", 1),
        "campaign_controller.retry_backoff_sec",
        allow_zero=True,
    )
    retry_backoff_max_sec = _finite_config_number(
        controller.get("retry_backoff_max_sec", 8),
        "campaign_controller.retry_backoff_max_sec",
        allow_zero=True,
    )
    if retry_backoff_max_sec < retry_backoff_sec:
        raise ValueError(
            "campaign_controller.retry_backoff_max_sec must be at least retry_backoff_sec"
        )
    root = _absolute_lexical_path(root_value)
    try:
        root_fd = _open_directory_chain_no_symlinks(root, create=True)
    except OSError as exc:
        raise ValueError(
            f"campaign_state.root cannot contain symlinks or non-directories: {exc}"
        ) from exc
    try:
        root_stat = os.fstat(root_fd)
    finally:
        os.close(root_fd)
    kernel_artifact = _codex_kernel_artifact_config(
        controller,
        campaign_root=root,
        campaign_root_device=root_stat.st_dev,
        campaign_root_inode=root_stat.st_ino,
        workspace=workspace,
    )
    _verify_named_directory_identity(
        root,
        expected_device=root_stat.st_dev,
        expected_inode=root_stat.st_ino,
        label="campaign root",
    )
    task_paths = task.get("paths")
    task_kernel_value = task_paths.get("kernel") if isinstance(task_paths, dict) else None
    if not isinstance(task_kernel_value, str) or not task_kernel_value.strip():
        raise ValueError("campaign tasks must configure the actual target as paths.kernel")
    task_kernel_path = Path(task_kernel_value).expanduser()
    if not task_kernel_path.is_absolute():
        task_kernel_path = Path(workspace or Path.cwd()) / task_kernel_path
    task_kernel_path = task_kernel_path.resolve(strict=False)
    if task_kernel_path != kernel_artifact.workspace_path:
        raise ValueError("kernel_artifact.workspace_path must exactly match paths.kernel")
    terminal_evidence = _codex_terminal_evidence_config(controller)
    if terminal_evidence is None:
        raise ValueError("campaign_controller.terminal_evidence must be enabled for campaign mode")
    if (
        terminal_evidence is not None
        and kernel_artifact.role not in terminal_evidence.required_artifacts
    ):
        raise ValueError("kernel_artifact.role must appear in terminal_evidence.required_artifacts")
    return _CodexCampaignConfig(
        root=root,
        root_device=root_stat.st_dev,
        root_inode=root_stat.st_ino,
        state_path=root / "state.yaml",
        max_rounds=max_rounds,
        max_seconds=max_hours * 3600.0,
        round_timeout_sec=round_timeout_sec,
        retry_max_attempts=retry_max_attempts,
        retry_backoff_sec=retry_backoff_sec,
        retry_backoff_max_sec=retry_backoff_max_sec,
        kernel_artifact=kernel_artifact,
        terminal_evidence=terminal_evidence,
    )


class _UniqueKeyLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects duplicate keys and expansion aliases."""

    def compose_node(self, parent, index):
        if self.check_event(yaml.AliasEvent):
            event = self.peek_event()
            raise yaml.constructor.ConstructorError(
                "while composing YAML",
                event.start_mark,
                "YAML aliases are not allowed",
                event.start_mark,
            )
        node_count = getattr(self, "_codex_node_count", 0) + 1
        if node_count > _CODEX_MAX_YAML_NODES:
            event = self.peek_event()
            raise yaml.constructor.ConstructorError(
                "while composing YAML",
                event.start_mark,
                f"YAML exceeds the {_CODEX_MAX_YAML_NODES}-node limit",
                event.start_mark,
            )
        self._codex_node_count = node_count
        depth = getattr(self, "_codex_compose_depth", 0) + 1
        if depth > _CODEX_MAX_YAML_DEPTH:
            event = self.peek_event()
            raise yaml.constructor.ConstructorError(
                "while composing YAML",
                event.start_mark,
                f"YAML exceeds the {_CODEX_MAX_YAML_DEPTH}-level depth limit",
                event.start_mark,
            )
        self._codex_compose_depth = depth
        try:
            return super().compose_node(parent, index)
        finally:
            self._codex_compose_depth -= 1

    def construct_mapping(self, node, deep=False):
        mapping = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in mapping:
                raise yaml.constructor.ConstructorError(
                    "while constructing a mapping",
                    node.start_mark,
                    f"found duplicate key {key!r}",
                    key_node.start_mark,
                )
            mapping[key] = self.construct_object(value_node, deep=deep)
        return mapping


def _load_unique_yaml(text: str | None) -> Any:
    return yaml.load(text, Loader=_UniqueKeyLoader)


def _read_bounded_regular_text(
    path: Path,
    *,
    label: str,
    max_bytes: int,
    missing_ok: bool = False,
    directory_fd: int | None = None,
) -> str | None:
    """Read stable UTF-8 text without following symlinks or blocking on FIFOs."""
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        descriptor = os.open(
            path.name if directory_fd is not None else path,
            flags,
            dir_fd=directory_fd,
        )
    except FileNotFoundError:
        if missing_ok:
            return None
        raise RuntimeError(f"{label} does not exist: {path}") from None
    except OSError as exc:
        raise RuntimeError(f"cannot safely open {label} at {path}: {exc}") from exc
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise RuntimeError(f"{label} at {path} is not a regular file")
        if before.st_size > max_bytes:
            raise RuntimeError(f"{label} at {path} exceeds the {max_bytes}-byte limit")
        chunks: list[bytes] = []
        total = 0
        while chunk := os.read(descriptor, min(64 * 1024, max_bytes + 1 - total)):
            total += len(chunk)
            if total > max_bytes:
                raise RuntimeError(f"{label} at {path} exceeds the {max_bytes}-byte limit")
            chunks.append(chunk)
        after = os.fstat(descriptor)
        if (
            before.st_dev,
            before.st_ino,
            before.st_size,
            before.st_mtime_ns,
            before.st_ctime_ns,
        ) != (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        ):
            raise RuntimeError(f"{label} at {path} changed while being read")
    finally:
        os.close(descriptor)
    try:
        return b"".join(chunks).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise RuntimeError(f"{label} at {path} is not valid UTF-8") from exc


def _read_codex_campaign_state(
    path: Path,
    *,
    campaign: _CodexCampaignConfig | None = None,
) -> dict[str, Any] | None:
    root_fd: int | None = None
    if campaign is not None:
        root_fd = _open_pinned_directory(
            campaign.root,
            expected_device=campaign.root_device,
            expected_inode=campaign.root_inode,
            label="campaign root",
        )
    try:
        text = _read_bounded_regular_text(
            path,
            label="campaign state",
            max_bytes=_CODEX_MAX_YAML_BYTES,
            missing_ok=True,
            directory_fd=root_fd,
        )
    finally:
        if root_fd is not None:
            os.close(root_fd)
    if campaign is not None:
        _verify_named_directory_identity(
            campaign.root,
            expected_device=campaign.root_device,
            expected_inode=campaign.root_inode,
            label="campaign root",
        )
    if text is None:
        return None
    try:
        value = _load_unique_yaml(text)
    except yaml.YAMLError as exc:
        raise RuntimeError(f"invalid campaign state at {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise _CodexStateError(f"campaign state at {path} must be a YAML mapping")
    return value


def _campaign_next_experiment(state: dict[str, Any] | None) -> str:
    if not state:
        return ""
    value = state.get("next_experiment")
    return value.strip() if isinstance(value, str) else ""


def _campaign_next_experiment_id(state: dict[str, Any] | None) -> str:
    if not state:
        return ""
    value = state.get("next_experiment_id")
    return value.strip() if isinstance(value, str) else ""


def _campaign_experiment_id(state: dict[str, Any]) -> str:
    value = state.get("experiment_id")
    return value.strip() if isinstance(value, str) else ""


def _campaign_attempted_ids(state: dict[str, Any]) -> set[str]:
    attempted = state.get("attempted_mechanisms")
    if not isinstance(attempted, list):
        return set()
    return {
        item["id"].strip()
        for item in attempted
        if (isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"].strip())
    }


def _campaign_round(state: dict[str, Any], *, context: str) -> int:
    value = state.get("round")
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RuntimeError(f"{context} round must be a non-negative integer")
    return value


def _terminal_number(
    value: Any,
    *,
    label: str,
    allow_zero: bool = False,
) -> float:
    if isinstance(value, bool):
        raise _CodexStateError(
            f"invalid BEAT_BASELINE terminal evidence: {label} must be numeric"
        )
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"invalid BEAT_BASELINE terminal evidence: {label} must be numeric"
        ) from exc
    if not math.isfinite(number) or number < 0 or (number == 0 and not allow_zero):
        qualifier = "non-negative" if allow_zero else "positive"
        raise RuntimeError(
            f"invalid BEAT_BASELINE terminal evidence: {label} must be finite and {qualifier}"
        )
    return number


def _terminal_samples(
    value: Any,
    *,
    label: str,
    minimum: int,
) -> list[float]:
    if not isinstance(value, list) or len(value) < minimum:
        raise RuntimeError(
            f"invalid BEAT_BASELINE terminal evidence: {label} requires at least {minimum} samples"
        )
    return [
        _terminal_number(sample, label=f"{label}[{index}]") for index, sample in enumerate(value)
    ]


def _same_measurement(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1e-6, abs_tol=1e-9)


def _sha256_file(path: Path) -> str:
    """Hash one regular file without following a final-component symlink."""
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    descriptor = os.open(path, flags)
    try:
        return _copy_regular_fd_and_hash(
            descriptor,
            source_label=str(path),
        )
    finally:
        os.close(descriptor)


def _copy_regular_fd_and_hash(
    source_fd: int,
    *,
    source_label: str,
    destination_fd: int | None = None,
    max_bytes: int = _CODEX_MAX_ARTIFACT_BYTES,
) -> str:
    """Hash one stable opened regular file, optionally copying those same bytes."""
    digest = hashlib.sha256()
    before = os.fstat(source_fd)
    if not stat.S_ISREG(before.st_mode):
        raise OSError(f"{source_label} is not a regular file")
    if before.st_size > max_bytes:
        raise OSError(f"{source_label} exceeds the {max_bytes}-byte limit")
    total = 0
    while chunk := os.read(source_fd, 1024 * 1024):
        total += len(chunk)
        if total > max_bytes:
            raise OSError(f"{source_label} exceeds the {max_bytes}-byte limit")
        digest.update(chunk)
        if destination_fd is not None:
            view = memoryview(chunk)
            while view:
                written = os.write(destination_fd, view)
                if written <= 0:
                    raise OSError(f"short write while copying {source_label}")
                view = view[written:]
    after = os.fstat(source_fd)
    if (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
        before.st_ctime_ns,
    ) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    ):
        raise OSError(f"{source_label} changed while it was being copied")
    return digest.hexdigest()


def _open_codex_bundle_file(
    campaign: _CodexCampaignConfig,
    relative: Path,
    *,
    context: str,
) -> int:
    """Open one bundle file through the pinned root without ancestor TOCTOU."""
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise RuntimeError(f"{context}: bundle path is invalid")
    kernel = campaign.kernel_artifact
    current_fd = _open_pinned_directory(
        kernel.bundle_root,
        expected_device=kernel.bundle_device,
        expected_inode=kernel.bundle_inode,
        label="immutable bundle root",
    )
    try:
        directory_flags = (
            os.O_RDONLY
            | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        for part in relative.parts[:-1]:
            next_fd = os.open(part, directory_flags, dir_fd=current_fd)
            child_stat = os.fstat(next_fd)
            if not stat.S_ISDIR(child_stat.st_mode):
                os.close(next_fd)
                raise OSError(f"bundle component {part!r} is not a directory")
            os.close(current_fd)
            current_fd = next_fd
        file_flags = (
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        descriptor = os.open(
            relative.parts[-1],
            file_flags,
            dir_fd=current_fd,
        )
        file_stat = os.fstat(descriptor)
        if not stat.S_ISREG(file_stat.st_mode):
            os.close(descriptor)
            raise OSError("bundle artifact is not a regular file")
        if file_stat.st_size > _CODEX_MAX_ARTIFACT_BYTES:
            os.close(descriptor)
            raise OSError(f"bundle artifact exceeds the {_CODEX_MAX_ARTIFACT_BYTES}-byte limit")
        return descriptor
    except RuntimeError:
        raise
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise RuntimeError(f"{context}: uses a symlink") from exc
        raise RuntimeError(f"{context}: cannot safely open bundle artifact: {exc}") from exc
    finally:
        os.close(current_fd)


def _open_codex_workspace_file(
    kernel: _CodexKernelArtifactConfig,
    *,
    label: str,
) -> int:
    """Open the workspace kernel relative to its pinned parent directory."""
    parent_fd = _open_pinned_directory(
        kernel.workspace_path.parent,
        expected_device=kernel.workspace_parent_device,
        expected_inode=kernel.workspace_parent_inode,
        label="workspace kernel parent",
    )
    try:
        flags = (
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        descriptor = os.open(kernel.workspace_path.name, flags, dir_fd=parent_fd)
        file_stat = os.fstat(descriptor)
        if not stat.S_ISREG(file_stat.st_mode):
            os.close(descriptor)
            raise OSError(f"{label} is not a regular file")
        if file_stat.st_size > _CODEX_MAX_ARTIFACT_BYTES:
            os.close(descriptor)
            raise OSError(f"{label} exceeds the {_CODEX_MAX_ARTIFACT_BYTES}-byte limit")
        return descriptor
    finally:
        os.close(parent_fd)


def _validated_bundle_artifact(
    campaign: _CodexCampaignConfig,
    artifact: Any,
    *,
    role: str,
    context: str,
    content_addressed: bool = False,
) -> tuple[Path, str, tuple[int, int]]:
    if not isinstance(artifact, dict):
        raise _CodexStateError(f"{context}: missing bundle artifact {role!r}")
    raw_path = artifact.get("path")
    reported_hash = artifact.get("sha256")
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise RuntimeError(f"{context}: bundle artifact {role!r} has no path")
    relative = Path(raw_path.strip())
    if relative.is_absolute() or ".." in relative.parts:
        raise RuntimeError(f"{context}: bundle artifact {role!r} path must be relative")
    if (
        not isinstance(reported_hash, str)
        or re.fullmatch(r"[0-9a-fA-F]{64}", reported_hash) is None
    ):
        raise RuntimeError(f"{context}: bundle artifact {role!r} has no valid sha256")
    reported_hash = reported_hash.lower()
    if content_addressed and (not relative.parts or relative.parts[0].lower() != reported_hash):
        raise RuntimeError(f"{context}: bundle artifact {role!r} path must begin with its sha256")

    bundle_root = campaign.kernel_artifact.bundle_root
    path = bundle_root / relative
    try:
        descriptor = _open_codex_bundle_file(
            campaign,
            relative,
            context=f"{context}: bundle artifact {role!r}",
        )
        try:
            artifact_stat = os.fstat(descriptor)
            actual_hash = _copy_regular_fd_and_hash(
                descriptor,
                source_label=str(path),
            )
        finally:
            os.close(descriptor)
    except (OSError, RuntimeError) as exc:
        raise RuntimeError(f"{context}: cannot read bundle artifact {role!r}: {exc}") from exc
    if actual_hash != reported_hash:
        raise RuntimeError(f"{context}: bundle artifact {role!r} sha256 does not match {path}")
    return path, actual_hash, (artifact_stat.st_dev, artifact_stat.st_ino)


def _bind_artifact_to_workspace_kernel(
    campaign: _CodexCampaignConfig,
    *,
    role: str,
    bundle_path: Path,
    bundle_hash: str,
    context: str,
) -> _CodexVerifiedArtifact:
    kernel = campaign.kernel_artifact
    if role != kernel.role:
        raise RuntimeError(
            f"{context}: source role {role!r} does not match configured kernel role {kernel.role!r}"
        )
    try:
        workspace_fd = _open_codex_workspace_file(
            kernel,
            label=f"workspace kernel {kernel.workspace_path}",
        )
        try:
            workspace_hash = _copy_regular_fd_and_hash(
                workspace_fd,
                source_label=f"workspace kernel {kernel.workspace_path}",
            )
        finally:
            os.close(workspace_fd)
    except (OSError, RuntimeError) as exc:
        raise RuntimeError(
            f"{context}: cannot hash workspace kernel {kernel.workspace_path}: {exc}"
        ) from exc
    if workspace_hash != bundle_hash:
        raise RuntimeError(
            f"{context}: bundle artifact {role!r} does not match active "
            f"workspace kernel {kernel.workspace_path}"
        )
    return _CodexVerifiedArtifact(
        role=role,
        bundle_path=bundle_path,
        sha256=bundle_hash,
        workspace_path=kernel.workspace_path,
    )


def _validate_codex_candidate_artifact(
    campaign: _CodexCampaignConfig,
    state: dict[str, Any],
) -> _CodexVerifiedArtifact:
    kernel = campaign.kernel_artifact
    artifact = state.get(kernel.state_field)
    if not isinstance(artifact, dict):
        raise _CodexStateError(
            "invalid CONTINUE_REQUIRED candidate evidence: state field "
            f"{kernel.state_field!r} must be a mapping"
        )
    if artifact.get("role") != kernel.role:
        raise RuntimeError(
            "invalid CONTINUE_REQUIRED candidate evidence: candidate role "
            "does not match configured kernel role"
        )
    path, digest, _ = _validated_bundle_artifact(
        campaign,
        artifact,
        role=kernel.role,
        context="invalid CONTINUE_REQUIRED candidate evidence",
        content_addressed=True,
    )
    return _CodexVerifiedArtifact(
        role=kernel.role,
        bundle_path=path,
        sha256=digest,
        workspace_path=kernel.workspace_path,
    )


def _restore_codex_workspace_candidate(
    lock: _CodexCampaignLock,
    campaign: _CodexCampaignConfig,
    verified: _CodexVerifiedArtifact,
) -> None:
    """Restore from controller CAS, verifying copied bytes before replacement."""
    kernel = campaign.kernel_artifact
    if (
        verified.role != kernel.role
        or verified.workspace_path != kernel.workspace_path
        or verified.cas_name != f"candidate-{verified.sha256}.blob"
    ):
        raise RuntimeError("verified candidate does not match controller CAS source contract")
    _restore_codex_recovery_candidate(
        lock,
        verified,
        workspace_mode=kernel.workspace_mode,
        workspace_parent_device=kernel.workspace_parent_device,
        workspace_parent_inode=kernel.workspace_parent_inode,
    )


def _restore_codex_recovery_candidate(
    lock: _CodexCampaignLock,
    verified: _CodexVerifiedArtifact,
    *,
    workspace_mode: int,
    workspace_parent_device: int,
    workspace_parent_inode: int,
) -> None:
    """Restore a controller-recorded source even if mutable task config is invalid."""
    if (
        verified.cas_name != f"candidate-{verified.sha256}.blob"
        or isinstance(workspace_mode, bool)
        or not isinstance(workspace_mode, int)
        or workspace_mode < 0
        or workspace_mode > 0o7777
        or isinstance(workspace_parent_device, bool)
        or not isinstance(workspace_parent_device, int)
        or workspace_parent_device < 0
        or isinstance(workspace_parent_inode, bool)
        or not isinstance(workspace_parent_inode, int)
        or workspace_parent_inode < 1
    ):
        raise RuntimeError("invalid controller recovery candidate")
    lock.verify()
    workspace_path = verified.workspace_path
    parent_fd = _open_pinned_directory(
        workspace_path.parent,
        expected_device=workspace_parent_device,
        expected_inode=workspace_parent_inode,
        label="workspace kernel parent",
    )
    try:
        _verify_named_directory_identity(
            workspace_path.parent,
            expected_device=workspace_parent_device,
            expected_inode=workspace_parent_inode,
            label="workspace kernel parent",
        )
    except BaseException:
        os.close(parent_fd)
        raise
    temporary = f".{workspace_path.name}.codex-restore-{os.getpid()}-{time.time_ns()}"
    source_flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    destination_flags = (
        os.O_RDWR
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        source_fd = os.open(
            verified.cas_name,
            source_flags,
            dir_fd=lock.directory_fd,
        )
    except OSError as exc:
        os.close(parent_fd)
        raise RuntimeError(
            f"cannot open controller CAS candidate {verified.cas_name}: {exc}"
        ) from exc
    try:
        destination_fd = os.open(
            temporary,
            destination_flags,
            workspace_mode,
            dir_fd=parent_fd,
        )
    except BaseException:
        os.close(source_fd)
        os.close(parent_fd)
        raise
    destination_identity = os.fstat(destination_fd)

    def remove_our_temporary() -> None:
        try:
            named = os.stat(
                temporary,
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            return
        if (
            named.st_dev,
            named.st_ino,
        ) == (
            destination_identity.st_dev,
            destination_identity.st_ino,
        ):
            os.unlink(temporary, dir_fd=parent_fd)

    try:
        copied_hash = _copy_regular_fd_and_hash(
            source_fd,
            source_label=f"controller CAS candidate {verified.cas_name}",
            destination_fd=destination_fd,
        )
        if copied_hash != verified.sha256:
            raise RuntimeError("controller CAS candidate digest changed before workspace restore")
        os.fchmod(destination_fd, workspace_mode)
        os.fsync(destination_fd)
        _verify_named_directory_identity(
            workspace_path.parent,
            expected_device=workspace_parent_device,
            expected_inode=workspace_parent_inode,
            label="workspace kernel parent",
        )
        named_temporary = os.stat(
            temporary,
            dir_fd=parent_fd,
            follow_symlinks=False,
        )
        if (
            named_temporary.st_dev,
            named_temporary.st_ino,
        ) != (
            destination_identity.st_dev,
            destination_identity.st_ino,
        ):
            raise RuntimeError("workspace restore temporary inode was replaced")
        os.replace(
            temporary,
            workspace_path.name,
            src_dir_fd=parent_fd,
            dst_dir_fd=parent_fd,
        )
        os.fsync(parent_fd)
        named_workspace = os.stat(
            workspace_path.name,
            dir_fd=parent_fd,
            follow_symlinks=False,
        )
        if (
            named_workspace.st_dev,
            named_workspace.st_ino,
        ) != (
            destination_identity.st_dev,
            destination_identity.st_ino,
        ):
            raise RuntimeError("restored workspace kernel inode was replaced")
        os.lseek(destination_fd, 0, os.SEEK_SET)
        restored_hash = _copy_regular_fd_and_hash(
            destination_fd,
            source_label=f"restored workspace kernel {workspace_path}",
        )
        if restored_hash != verified.sha256:
            raise RuntimeError("restored workspace kernel does not match candidate")
        final_named_workspace = os.stat(
            workspace_path.name,
            dir_fd=parent_fd,
            follow_symlinks=False,
        )
        if (
            final_named_workspace.st_dev,
            final_named_workspace.st_ino,
        ) != (
            destination_identity.st_dev,
            destination_identity.st_ino,
        ):
            raise RuntimeError("restored workspace kernel changed during verification")
        _verify_named_directory_identity(
            workspace_path.parent,
            expected_device=workspace_parent_device,
            expected_inode=workspace_parent_inode,
            label="workspace kernel parent",
        )
    except BaseException:
        remove_our_temporary()
        raise
    finally:
        os.close(source_fd)
        os.close(destination_fd)
        os.close(parent_fd)


def _restore_codex_recovery_state(
    lock: _CodexCampaignLock,
    campaign_root: Path,
    recovery: _CodexRecoveryCandidate,
) -> None:
    """Restore controller-accepted state bytes through the pinned campaign root."""
    lock.verify()
    root_fd = _open_pinned_directory(
        campaign_root,
        expected_device=recovery.campaign_root_device,
        expected_inode=recovery.campaign_root_inode,
        label="campaign root",
    )
    try:
        _verify_named_directory_identity(
            campaign_root,
            expected_device=recovery.campaign_root_device,
            expected_inode=recovery.campaign_root_inode,
            label="campaign root",
        )
        source_flags = (
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        source_fd = os.open(
            recovery.state_cas_name,
            source_flags,
            dir_fd=lock.directory_fd,
        )
    except BaseException:
        os.close(root_fd)
        raise
    temporary = f".state.yaml.codex-restore-{os.getpid()}-{time.time_ns()}"
    destination_flags = (
        os.O_RDWR
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        destination_fd = os.open(
            temporary,
            destination_flags,
            0o600,
            dir_fd=root_fd,
        )
    except BaseException:
        os.close(source_fd)
        os.close(root_fd)
        raise
    destination_identity = os.fstat(destination_fd)

    def remove_our_temporary() -> None:
        try:
            named = os.stat(
                temporary,
                dir_fd=root_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            return
        if (
            named.st_dev,
            named.st_ino,
        ) == (
            destination_identity.st_dev,
            destination_identity.st_ino,
        ):
            os.unlink(temporary, dir_fd=root_fd)

    try:
        copied_hash = _copy_regular_fd_and_hash(
            source_fd,
            source_label=f"controller accepted state {recovery.state_cas_name}",
            destination_fd=destination_fd,
            max_bytes=_CODEX_MAX_YAML_BYTES,
        )
        if copied_hash != recovery.state_bytes_sha256:
            raise RuntimeError("controller accepted state digest changed before restore")
        os.fchmod(destination_fd, 0o600)
        os.fsync(destination_fd)
        _verify_named_directory_identity(
            campaign_root,
            expected_device=recovery.campaign_root_device,
            expected_inode=recovery.campaign_root_inode,
            label="campaign root",
        )
        named_temporary = os.stat(
            temporary,
            dir_fd=root_fd,
            follow_symlinks=False,
        )
        if (
            named_temporary.st_dev,
            named_temporary.st_ino,
        ) != (
            destination_identity.st_dev,
            destination_identity.st_ino,
        ):
            raise RuntimeError("campaign state restore temporary inode was replaced")
        os.replace(
            temporary,
            "state.yaml",
            src_dir_fd=root_fd,
            dst_dir_fd=root_fd,
        )
        os.fsync(root_fd)
        named_state = os.stat(
            "state.yaml",
            dir_fd=root_fd,
            follow_symlinks=False,
        )
        if (
            named_state.st_dev,
            named_state.st_ino,
        ) != (
            destination_identity.st_dev,
            destination_identity.st_ino,
        ):
            raise RuntimeError("restored campaign state inode was replaced")
        os.lseek(destination_fd, 0, os.SEEK_SET)
        restored_hash = _copy_regular_fd_and_hash(
            destination_fd,
            source_label="restored campaign state",
            max_bytes=_CODEX_MAX_YAML_BYTES,
        )
        if restored_hash != recovery.state_bytes_sha256:
            raise RuntimeError("restored campaign state digest does not match")
        final_named_state = os.stat(
            "state.yaml",
            dir_fd=root_fd,
            follow_symlinks=False,
        )
        if (
            final_named_state.st_dev,
            final_named_state.st_ino,
        ) != (
            destination_identity.st_dev,
            destination_identity.st_ino,
        ):
            raise RuntimeError("restored campaign state changed during verification")
        _verify_named_directory_identity(
            campaign_root,
            expected_device=recovery.campaign_root_device,
            expected_inode=recovery.campaign_root_inode,
            label="campaign root",
        )
    except BaseException:
        remove_our_temporary()
        raise
    finally:
        os.close(source_fd)
        os.close(destination_fd)
        os.close(root_fd)
    verify_root_fd = _open_pinned_directory(
        campaign_root,
        expected_device=recovery.campaign_root_device,
        expected_inode=recovery.campaign_root_inode,
        label="campaign root",
    )
    try:
        restored_text = _read_bounded_regular_text(
            campaign_root / "state.yaml",
            label="restored campaign state",
            max_bytes=_CODEX_MAX_YAML_BYTES,
            directory_fd=verify_root_fd,
        )
    finally:
        os.close(verify_root_fd)
    try:
        restored_state = _load_unique_yaml(restored_text)
    except yaml.YAMLError as exc:
        raise RuntimeError("restored campaign state is invalid YAML") from exc
    if not isinstance(restored_state, dict) or (
        _codex_state_sha256(restored_state) != recovery.state_sha256
    ):
        raise RuntimeError("restored campaign state does not match the accepted state")


def _validate_codex_self_attested_terminal_evidence(
    campaign: _CodexCampaignConfig,
    state: dict[str, Any],
) -> _CodexVerifiedArtifact:
    """Validate the consistency of model-authored, self-attested terminal state."""
    contract = campaign.terminal_evidence
    if contract is None:
        raise RuntimeError("terminal evidence validation is not configured")

    evidence = state.get(contract.state_field)
    if not isinstance(evidence, dict):
        raise _CodexStateError(
            "invalid BEAT_BASELINE terminal evidence: state field "
            f"{contract.state_field!r} must be a mapping"
        )

    state_round = _campaign_round(state, context="campaign state")
    evidence_round = _campaign_round(evidence, context="terminal evidence")
    if evidence_round != state_round:
        raise RuntimeError(
            "invalid BEAT_BASELINE terminal evidence: evidence round must match "
            "the campaign state round"
        )
    if contract.require_experiment_ids:
        experiment_id = _campaign_experiment_id(state)
        if evidence.get("experiment_id") != experiment_id:
            raise RuntimeError(
                "invalid BEAT_BASELINE terminal evidence: evidence experiment_id "
                "must match campaign state experiment_id"
            )

    raw_shape_evidence = evidence.get("shapes")
    if not isinstance(raw_shape_evidence, dict):
        raise _CodexStateError(
            "invalid BEAT_BASELINE terminal evidence: shapes must be a mapping"
        )
    shape_evidence = {str(name).strip(): measured for name, measured in raw_shape_evidence.items()}
    for name, gate in contract.shapes.items():
        measured = shape_evidence.get(name)
        if not isinstance(measured, dict):
            raise _CodexStateError(
                f"invalid BEAT_BASELINE terminal evidence: missing shape {name!r}"
            )
        candidate_samples = _terminal_samples(
            measured.get("candidate_samples_ms"),
            label=f"shapes.{name}.candidate_samples_ms",
            minimum=contract.min_candidate_samples,
        )
        reference_samples = _terminal_samples(
            measured.get("reference_samples_ms"),
            label=f"shapes.{name}.reference_samples_ms",
            minimum=contract.min_reference_samples,
        )
        if contract.require_pairwise_ratio:
            if len(candidate_samples) != len(reference_samples):
                raise RuntimeError(
                    "invalid BEAT_BASELINE terminal evidence: "
                    f"shape {name!r} candidate/reference sample arrays must "
                    "have equal length for pairwise ratio validation"
                )
            for index, (candidate_sample, reference_sample) in enumerate(
                zip(candidate_samples, reference_samples)
            ):
                pair_ratio = candidate_sample / reference_sample
                if pair_ratio > gate.max_ratio:
                    raise RuntimeError(
                        "invalid BEAT_BASELINE terminal evidence: "
                        f"shape {name!r} paired sample {index} ratio "
                        f"{pair_ratio:g} exceeds ratio cap {gate.max_ratio:g}"
                    )
        candidate_median = _terminal_number(
            measured.get("candidate_median_ms"),
            label=f"shapes.{name}.candidate_median_ms",
        )
        reference_median = _terminal_number(
            measured.get("reference_median_ms"),
            label=f"shapes.{name}.reference_median_ms",
        )
        ratio = _terminal_number(
            measured.get("ratio"),
            label=f"shapes.{name}.ratio",
        )
        cap_ms = _terminal_number(
            measured.get("cap_ms"),
            label=f"shapes.{name}.cap_ms",
        )
        ratio_cap = _terminal_number(
            measured.get("ratio_cap"),
            label=f"shapes.{name}.ratio_cap",
        )

        computed_candidate_median = float(statistics.median(candidate_samples))
        computed_reference_median = float(statistics.median(reference_samples))
        computed_ratio = computed_candidate_median / computed_reference_median
        if not _same_measurement(candidate_median, computed_candidate_median):
            raise RuntimeError(
                "invalid BEAT_BASELINE terminal evidence: "
                f"shapes.{name}.candidate_median_ms does not match its samples"
            )
        if not _same_measurement(reference_median, computed_reference_median):
            raise RuntimeError(
                "invalid BEAT_BASELINE terminal evidence: "
                f"shapes.{name}.reference_median_ms does not match its samples"
            )
        if not _same_measurement(ratio, computed_ratio):
            raise RuntimeError(
                "invalid BEAT_BASELINE terminal evidence: "
                f"shapes.{name}.ratio does not match the sample medians"
            )
        if cap_ms != gate.max_candidate_ms:
            raise RuntimeError(
                "invalid BEAT_BASELINE terminal evidence: "
                f"shapes.{name}.cap_ms does not match the task contract"
            )
        if ratio_cap != gate.max_ratio:
            raise RuntimeError(
                "invalid BEAT_BASELINE terminal evidence: "
                f"shapes.{name}.ratio_cap does not match the task contract"
            )
        if computed_candidate_median > gate.max_candidate_ms:
            raise RuntimeError(
                "invalid BEAT_BASELINE terminal evidence: "
                f"shape {name!r} exceeds candidate cap "
                f"{gate.max_candidate_ms:g} ms"
            )
        if computed_ratio > gate.max_ratio:
            raise RuntimeError(
                "invalid BEAT_BASELINE terminal evidence: "
                f"shape {name!r} exceeds ratio cap {gate.max_ratio:g}"
            )

    correctness = evidence.get("correctness")
    if not isinstance(correctness, dict) or correctness.get("passed") is not True:
        raise RuntimeError("invalid BEAT_BASELINE terminal evidence: correctness.passed must be true")
    correctness_shapes = correctness.get("shapes")
    if not isinstance(correctness_shapes, list):
        raise _CodexStateError(
            "invalid BEAT_BASELINE terminal evidence: correctness.shapes must be a list"
        )
    passed_shapes = {str(shape).strip() for shape in correctness_shapes}
    missing_correctness = sorted(set(contract.correctness_shapes) - passed_shapes)
    if missing_correctness:
        raise RuntimeError(
            "invalid BEAT_BASELINE terminal evidence: missing correctness shapes "
            + ", ".join(missing_correctness)
        )

    resources = evidence.get("resources")
    if not isinstance(resources, dict) or resources.get("passed") is not True:
        raise RuntimeError("invalid BEAT_BASELINE terminal evidence: resources.passed must be true")
    for name, limit in contract.resource_limits.items():
        measured = _terminal_number(
            resources.get(name),
            label=f"resources.{name}",
            allow_zero=True,
        )
        if measured > limit:
            raise RuntimeError(
                "invalid BEAT_BASELINE terminal evidence: "
                f"resource {name!r} exceeds task limit {limit:g}"
            )

    bundle = evidence.get("bundle")
    artifacts = bundle.get("artifacts") if isinstance(bundle, dict) else None
    if not isinstance(artifacts, dict):
        raise _CodexStateError(
            "invalid BEAT_BASELINE terminal evidence: bundle.artifacts must be a mapping"
        )
    seen_paths: set[Path] = set()
    seen_identities: set[tuple[int, int]] = set()
    verified_source: _CodexVerifiedArtifact | None = None
    verified_evidence: list[_CodexEvidenceArtifact] = []
    for role in contract.required_artifacts:
        artifact = artifacts.get(role)
        path, digest, identity = _validated_bundle_artifact(
            campaign,
            artifact,
            role=role,
            context="invalid BEAT_BASELINE terminal evidence",
        )
        if path in seen_paths:
            raise RuntimeError(
                f"invalid BEAT_BASELINE terminal evidence: duplicate bundle artifact path {path}"
            )
        seen_paths.add(path)
        if identity in seen_identities:
            raise RuntimeError(
                "invalid BEAT_BASELINE terminal evidence: duplicate bundle "
                "artifact file identity (hardlink)"
            )
        seen_identities.add(identity)
        if role == campaign.kernel_artifact.role:
            verified_source = _bind_artifact_to_workspace_kernel(
                campaign,
                role=role,
                bundle_path=path,
                bundle_hash=digest,
                context="invalid BEAT_BASELINE terminal evidence",
            )
        else:
            verified_evidence.append(
                _CodexEvidenceArtifact(
                    role=role,
                    bundle_path=path,
                    sha256=digest,
                )
            )
    if verified_source is None:
        raise RuntimeError(
            "invalid BEAT_BASELINE terminal evidence: configured kernel source "
            "artifact was not verified"
        )
    return _CodexVerifiedArtifact(
        role=verified_source.role,
        bundle_path=verified_source.bundle_path,
        sha256=verified_source.sha256,
        workspace_path=verified_source.workspace_path,
        evidence_artifacts=tuple(verified_evidence),
    )


def _validate_codex_campaign_state_contract(
    campaign: _CodexCampaignConfig,
    state: dict[str, Any],
    *,
    previous_state: dict[str, Any] | None,
) -> _CodexVerifiedArtifact | None:
    """Apply transition, identity, candidate, and terminal-evidence invariants."""
    status = state.get("status")
    if status not in {"BEAT_BASELINE", "CONTINUE_REQUIRED"}:
        raise RuntimeError(
            f"Codex campaign state must have status BEAT_BASELINE or CONTINUE_REQUIRED, got {status!r}"
        )
    new_round = _campaign_round(state, context="published campaign state")
    if previous_state is not None:
        old_round = _campaign_round(previous_state, context="previous campaign state")
        if new_round <= old_round:
            raise RuntimeError(
                "invalid campaign transition: round must advance monotonically "
                f"(previous {old_round}, published {new_round})"
            )
    verified_candidate = (
        _validate_codex_candidate_artifact(campaign, state)
        if status == "CONTINUE_REQUIRED"
        else None
    )
    if status == "CONTINUE_REQUIRED" and not _campaign_next_experiment(state):
        raise RuntimeError("CONTINUE_REQUIRED campaign state is missing next_experiment")
    if verified_candidate is not None and previous_state is not None:
        verified_candidate = _bind_artifact_to_workspace_kernel(
            campaign,
            role=verified_candidate.role,
            bundle_path=verified_candidate.bundle_path,
            bundle_hash=verified_candidate.sha256,
            context="invalid CONTINUE_REQUIRED candidate evidence",
        )

    contract = campaign.terminal_evidence
    if contract is None:
        return verified_candidate

    if contract.require_experiment_ids:
        completed_id = _campaign_experiment_id(state)
        next_id = _campaign_next_experiment_id(state)
        attempted_ids = _campaign_attempted_ids(state)
        if previous_state is not None:
            active_id = _campaign_next_experiment_id(previous_state)
            if not active_id:
                raise RuntimeError(
                    "invalid campaign transition: previous state is missing next_experiment_id"
                )
            if completed_id != active_id:
                raise RuntimeError(
                    "invalid campaign transition: published experiment_id must "
                    f"equal active next_experiment_id {active_id!r}"
                )
            previous_attempted_ids = _campaign_attempted_ids(previous_state)
            dropped_ids = sorted(previous_attempted_ids - attempted_ids)
            if dropped_ids:
                raise RuntimeError(
                    "invalid campaign transition: attempted experiment IDs were "
                    "dropped: " + ", ".join(dropped_ids)
                )
            if active_id not in attempted_ids:
                raise RuntimeError(
                    "invalid campaign transition: completed experiment_id must "
                    "be persisted in attempted_mechanisms"
                )
        elif status == "BEAT_BASELINE":
            if not completed_id:
                raise RuntimeError("invalid campaign state: BEAT_BASELINE is missing experiment_id")
            if completed_id not in attempted_ids:
                raise RuntimeError(
                    "invalid campaign state: terminal experiment_id must be "
                    "persisted in attempted_mechanisms"
                )
        elif completed_id and completed_id not in attempted_ids:
            raise RuntimeError(
                "invalid campaign state: experiment_id must be persisted in attempted_mechanisms"
            )

        if status == "CONTINUE_REQUIRED":
            if not next_id:
                raise RuntimeError(
                    "invalid campaign transition: CONTINUE_REQUIRED is missing next_experiment_id"
                )
            if completed_id and next_id == completed_id:
                raise RuntimeError(
                    "invalid campaign transition: next_experiment_id must differ "
                    "from completed experiment_id"
                )
            if next_id in attempted_ids:
                raise RuntimeError(
                    "invalid campaign transition: next_experiment_id was already attempted"
                )

    if status == "BEAT_BASELINE":
        return _validate_codex_self_attested_terminal_evidence(campaign, state)
    return verified_candidate


def _task_active_review_id(task: dict[str, Any]) -> str | None:
    """Return the task's opaque active-review identifier, when configured."""
    review = task.get("active_subagent_review")
    if not isinstance(review, dict) or "review_id" not in review:
        return None
    review_id = review["review_id"]
    if not isinstance(review_id, str) or not review_id.strip():
        raise ValueError("active_subagent_review.review_id must be a non-empty string")
    return review_id


def _validate_codex_campaign_review(
    state: dict[str, Any] | None,
    *,
    required_review_id: str | None,
) -> None:
    """Reject a persisted plan that was selected under different review input."""
    if state is None or required_review_id is None:
        return
    active_review_id = state.get("active_review_id")
    if active_review_id != required_review_id:
        rendered_active = repr(active_review_id) if "active_review_id" in state else "<missing>"
        raise RuntimeError(
            "stale campaign plan: task active_subagent_review.review_id "
            f"{required_review_id!r} does not match campaign state "
            f"active_review_id {rendered_active}; publish a next_experiment "
            "for the active review before launching"
        )


def _read_validated_codex_campaign_transition(
    campaign: _CodexCampaignConfig,
    *,
    previous_state: dict[str, Any] | None,
    active_plan: str,
    seen_plans: set[str],
    required_review_id: str | None = None,
    require_advanced_plan: bool = False,
) -> tuple[dict[str, Any], bool, _CodexVerifiedArtifact | None]:
    """Load and validate the state published by one campaign round.

    ``require_advanced_plan`` is used only to recover a retryable Codex process
    failure. That path deliberately requires a pre-existing active plan and a
    valid ``CONTINUE_REQUIRED`` transition to a different, unseen plan. A
    terminal process error therefore cannot be hidden by a stale state file or
    by an unverified ``BEAT_BASELINE`` claim.
    """
    new_state = _read_codex_campaign_state(
        campaign.state_path,
        campaign=campaign,
    )
    if new_state is None:
        raise RuntimeError(f"Codex campaign round did not create {campaign.state_path}")
    _validate_codex_campaign_review(
        new_state,
        required_review_id=required_review_id,
    )
    status = new_state.get("status")
    if status not in {"BEAT_BASELINE", "CONTINUE_REQUIRED"}:
        raise RuntimeError(
            "Codex campaign must end each round with status "
            f"BEAT_BASELINE or CONTINUE_REQUIRED, got {status!r}"
        )
    if status == "BEAT_BASELINE":
        if require_advanced_plan:
            raise RuntimeError(
                "retryable Codex failure recovery requires status "
                "CONTINUE_REQUIRED with a different next_experiment"
            )
        verified = _validate_codex_campaign_state_contract(
            campaign,
            new_state,
            previous_state=previous_state,
        )
        return new_state, True, verified
    verified = _validate_codex_campaign_state_contract(
        campaign,
        new_state,
        previous_state=previous_state,
    )
    next_plan = _campaign_next_experiment(new_state)
    if not next_plan:
        raise RuntimeError("CONTINUE_REQUIRED campaign state is missing next_experiment")
    if require_advanced_plan and not active_plan:
        raise RuntimeError(
            "retryable Codex failure recovery requires a pre-existing next_experiment"
        )
    if active_plan and next_plan == active_plan:
        raise RuntimeError(
            "Codex campaign round did not publish a different "
            "next_experiment; refusing a guaranteed repeat"
        )
    if next_plan in seen_plans:
        raise RuntimeError("Codex campaign selected a previously attempted next_experiment")
    return new_state, False, verified


def _campaign_prompt_context(
    campaign: _CodexCampaignConfig,
    state: dict[str, Any] | None,
    invocation_round: int,
    *,
    required_review_id: str | None = None,
) -> str:
    if state is None:
        state_summary = "No state.yaml exists yet; initialize it before editing."
    else:
        attempted = state.get("attempted_mechanisms")
        attempted_ids: list[str] = []
        if isinstance(attempted, list):
            for item in attempted[-8:]:
                if isinstance(item, dict) and isinstance(item.get("id"), str):
                    attempted_ids.append(item["id"])
        next_experiment = _campaign_next_experiment(state)
        next_experiment_id = _campaign_next_experiment_id(state)
        state_summary = (
            f"Persisted status: {state.get('status', '<missing>')}\n"
            f"Persisted round: {state.get('round', '<missing>')}\n"
            f"Recent attempted mechanism IDs: "
            f"{', '.join(attempted_ids) if attempted_ids else '<none>'}\n"
            f"Active next_experiment_id: {next_experiment_id or '<missing>'}\n"
            f"Active next_experiment:\n{next_experiment or '<missing>'}"
        )
    review_summary = (
        f"Required active review ID: {required_review_id}\n"
        if required_review_id is not None
        else ""
    )
    review_transition = (
        "Every campaign state transition must retain `active_review_id` exactly "
        f"as `{required_review_id}`.\n"
        if required_review_id is not None
        else ""
    )
    terminal_transition = ""
    if campaign.terminal_evidence is not None:
        contract = campaign.terminal_evidence
        pairwise_requirement = (
            " Every aligned candidate/reference process pair must also satisfy "
            "the configured ratio cap."
            if contract.require_pairwise_ratio
            else (
                " Pairwise validation is explicitly waived only because: "
                f"{contract.pairwise_ratio_waiver}."
            )
        )
        terminal_transition = (
            "Machine-checked, self-attested terminal state evidence is enabled. "
            "The controller does not run the benchmark or correctness harness. "
            "Advance `round`; publish "
            "`experiment_id` equal to the active `next_experiment_id`; retain "
            "all attempted IDs and record the completed ID in "
            "`attempted_mechanisms`; on continuation publish a distinct, "
            "unattempted `next_experiment_id`. `BEAT_BASELINE` will be rejected "
            f"unless `{contract.state_field}` contains self-consistent samples, "
            "medians, ratios, task caps, correctness/resources, and readable "
            "SHA-256-verified bundle artifacts for every configured gate."
            f"{pairwise_requirement}\n"
        )
    kernel = campaign.kernel_artifact
    candidate_transition = (
        "Every `CONTINUE_REQUIRED` state must include "
        f"`{kernel.state_field}` with role `{kernel.role}`, a lowercase SHA-256, "
        "and a path relative to the immutable bundle root "
        f"`{kernel.bundle_root}`. The first path component must be that SHA-256, "
        "and the bundled bytes must exactly match the promoted workspace kernel "
        f"`{kernel.workspace_path}`. The controller records byte identity in a "
        "non-agent-writable manifest; this does not independently attest the "
        "model-authored performance claims.\n"
    )
    return f"""\
## Machine-enforced campaign round
Controller invocation round: {invocation_round}/{campaign.max_rounds}
State path: {campaign.state_path}
{review_summary}\
{state_summary}

For this round, execute the persisted `next_experiment` as the single active
plan. Treat older `immediate_*`, round-specific, and alternative plans in the
task as history unless the active plan explicitly selects them. Do not repeat a
mechanism already recorded as rejected. Before returning, atomically restore or
promote a validated source bundle and write either `BEAT_BASELINE` or
`CONTINUE_REQUIRED` plus a concrete, different, unattempted next experiment.
{review_transition}\
{candidate_transition}\
{terminal_transition}\
The controller will independently reload state and relaunch on
`CONTINUE_REQUIRED`; prose claiming completion cannot stop it.
"""


class _CodexCampaignLock:
    """Controller-owned lock plus an unlinked-name-resistant abstract socket."""

    def __init__(
        self,
        *,
        runtime_dir: Path,
        directory_fd: int,
        path: Path,
        descriptor: int,
        guard_socket: socket.socket | None,
    ):
        self.runtime_dir = runtime_dir
        self.directory_fd = directory_fd
        self.path = path
        self.descriptor = descriptor
        self.guard_socket = guard_socket
        directory_stat = os.fstat(directory_fd)
        lock_stat = os.fstat(descriptor)
        self._directory_identity = (directory_stat.st_dev, directory_stat.st_ino)
        self._lock_identity = (lock_stat.st_dev, lock_stat.st_ino)

    def fileno(self) -> int:
        return self.descriptor

    def verify(self) -> None:
        try:
            runtime_stat = os.stat(self.runtime_dir, follow_symlinks=False)
            named_stat = os.stat(
                self.path.name,
                dir_fd=self.directory_fd,
                follow_symlinks=False,
            )
            open_stat = os.fstat(self.descriptor)
        except OSError as exc:
            raise RuntimeError("Codex campaign controller lock path was replaced") from exc
        if (
            (
                runtime_stat.st_dev,
                runtime_stat.st_ino,
            )
            != self._directory_identity
            or (
                named_stat.st_dev,
                named_stat.st_ino,
            )
            != self._lock_identity
            or (
                open_stat.st_dev,
                open_stat.st_ino,
            )
            != self._lock_identity
        ):
            raise RuntimeError("Codex campaign controller lock inode was replaced")
        if not stat.S_ISREG(named_stat.st_mode):
            raise RuntimeError("Codex campaign controller lock is not a regular file")

    def write_manifest(self, name: str, payload: dict[str, Any]) -> Path:
        self.verify()
        encoded = (
            json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
        ).encode()
        if len(encoded) > _CODEX_MAX_CONTROLLER_JSON_BYTES:
            raise RuntimeError(
                f"controller manifest {name!r} exceeds the "
                f"{_CODEX_MAX_CONTROLLER_JSON_BYTES}-byte limit"
            )
        temporary = f".{name}.{os.getpid()}.{time.time_ns()}.tmp"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(
            temporary,
            flags,
            0o600,
            dir_fd=self.directory_fd,
        )
        try:
            view = memoryview(encoded)
            while view:
                written = os.write(descriptor, view)
                if written <= 0:
                    raise OSError(f"short write for controller manifest {name!r}")
                view = view[written:]
            os.fsync(descriptor)
        except BaseException:
            try:
                os.unlink(temporary, dir_fd=self.directory_fd)
            except FileNotFoundError:
                pass
            raise
        finally:
            os.close(descriptor)
        try:
            os.replace(
                temporary,
                name,
                src_dir_fd=self.directory_fd,
                dst_dir_fd=self.directory_fd,
            )
        except BaseException:
            try:
                os.unlink(temporary, dir_fd=self.directory_fd)
            except FileNotFoundError:
                pass
            raise
        os.fsync(self.directory_fd)
        return self.runtime_dir / name

    def read_json(self, name: str) -> dict[str, Any] | None:
        self.verify()
        flags = (
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        try:
            descriptor = os.open(name, flags, dir_fd=self.directory_fd)
        except FileNotFoundError:
            return None
        try:
            before = os.fstat(descriptor)
            if not stat.S_ISREG(before.st_mode):
                raise RuntimeError(f"controller runtime entry {name!r} is not a file")
            if before.st_size > _CODEX_MAX_CONTROLLER_JSON_BYTES:
                raise RuntimeError(
                    f"controller runtime entry {name!r} exceeds the "
                    f"{_CODEX_MAX_CONTROLLER_JSON_BYTES}-byte limit"
                )
            chunks = []
            total = 0
            while chunk := os.read(descriptor, 64 * 1024):
                total += len(chunk)
                if total > _CODEX_MAX_CONTROLLER_JSON_BYTES:
                    raise RuntimeError(
                        f"controller runtime entry {name!r} exceeds the "
                        f"{_CODEX_MAX_CONTROLLER_JSON_BYTES}-byte limit"
                    )
                chunks.append(chunk)
            after = os.fstat(descriptor)
            if (
                before.st_dev,
                before.st_ino,
                before.st_size,
                before.st_mtime_ns,
                before.st_ctime_ns,
            ) != (
                after.st_dev,
                after.st_ino,
                after.st_size,
                after.st_mtime_ns,
                after.st_ctime_ns,
            ):
                raise RuntimeError(f"controller runtime entry {name!r} changed while being read")
        finally:
            os.close(descriptor)
        try:
            value = json.loads(b"".join(chunks))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"invalid controller runtime JSON in {name!r}") from exc
        if not isinstance(value, dict):
            raise _CodexStateError(
                f"controller runtime JSON {name!r} must be an object"
            )
        return value

    def close(self) -> None:
        try:
            fcntl.flock(self.descriptor, fcntl.LOCK_UN)
        finally:
            os.close(self.descriptor)
            if self.guard_socket is not None:
                self.guard_socket.close()
            os.close(self.directory_fd)


def _codex_state_sha256(state: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(state, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _codex_task_contract_sha256(task: dict[str, Any], rendered_yaml: str) -> str:
    """Bind normalized task semantics and the exact YAML shown to Codex."""
    canonical = yaml.safe_dump(
        task,
        sort_keys=True,
        allow_unicode=True,
    ).encode()
    rendered = rendered_yaml.encode()
    digest = hashlib.sha256()
    for label, payload in ((b"canonical", canonical), (b"rendered", rendered)):
        digest.update(label)
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def _codex_cas_name(digest: str, *, kind: str) -> str:
    if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise RuntimeError("controller artifact has an invalid SHA-256 digest")
    if kind not in {"candidate", "evidence", "state"}:
        raise RuntimeError("controller artifact has an invalid CAS kind")
    return f"{kind}-{digest}.blob"


def _codex_candidate_cas_name(digest: str) -> str:
    return _codex_cas_name(digest, kind="candidate")


def _verify_codex_controller_cas(
    lock: _CodexCampaignLock,
    *,
    name: str,
    expected_sha256: str,
    kind: str = "candidate",
) -> None:
    expected_name = _codex_cas_name(expected_sha256, kind=kind)
    if name != expected_name:
        raise RuntimeError("controller CAS name does not match artifact digest")
    lock.verify()
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(name, flags, dir_fd=lock.directory_fd)
    except OSError as exc:
        raise RuntimeError(f"cannot open controller CAS artifact {name}: {exc}") from exc
    try:
        actual = _copy_regular_fd_and_hash(
            descriptor,
            source_label=f"controller CAS artifact {name}",
            max_bytes=(_CODEX_MAX_YAML_BYTES if kind == "state" else _CODEX_MAX_ARTIFACT_BYTES),
        )
    except OSError as exc:
        raise RuntimeError(f"cannot verify controller CAS artifact {name}: {exc}") from exc
    finally:
        os.close(descriptor)
    if actual != expected_sha256:
        raise RuntimeError(f"controller CAS artifact {name} does not match its pinned digest")


def _promote_codex_path_to_cas(
    lock: _CodexCampaignLock,
    campaign: _CodexCampaignConfig,
    *,
    source_path: Path,
    expected_sha256: str,
    kind: str,
    label: str,
) -> str:
    """Copy one accepted bundle file into controller CAS from one opened FD."""
    name = _codex_cas_name(expected_sha256, kind=kind)
    lock.verify()
    try:
        os.stat(name, dir_fd=lock.directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        pass
    else:
        _verify_codex_controller_cas(
            lock,
            name=name,
            expected_sha256=expected_sha256,
            kind=kind,
        )
        return name

    destination_flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    temporary = f".{name}.{os.getpid()}.{time.time_ns()}.tmp"
    try:
        relative = source_path.relative_to(campaign.kernel_artifact.bundle_root)
        source_fd = _open_codex_bundle_file(
            campaign,
            relative,
            context=f"accepted bundle {label}",
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise RuntimeError(f"cannot open accepted bundle {label} for CAS promotion: {exc}") from exc
    try:
        destination_fd = os.open(
            temporary,
            destination_flags,
            0o600,
            dir_fd=lock.directory_fd,
        )
    except BaseException:
        os.close(source_fd)
        raise
    try:
        copied_hash = _copy_regular_fd_and_hash(
            source_fd,
            source_label=f"accepted bundle {label} {source_path}",
            destination_fd=destination_fd,
        )
        if copied_hash != expected_sha256:
            raise RuntimeError(f"accepted bundle {label} changed before CAS promotion")
        os.fchmod(destination_fd, 0o600)
        os.fsync(destination_fd)
    except BaseException:
        try:
            os.unlink(temporary, dir_fd=lock.directory_fd)
        except FileNotFoundError:
            pass
        raise
    finally:
        os.close(source_fd)
        os.close(destination_fd)
    try:
        os.replace(
            temporary,
            name,
            src_dir_fd=lock.directory_fd,
            dst_dir_fd=lock.directory_fd,
        )
        os.fsync(lock.directory_fd)
    except BaseException:
        try:
            os.unlink(temporary, dir_fd=lock.directory_fd)
        except FileNotFoundError:
            pass
        raise
    _verify_codex_controller_cas(
        lock,
        name=name,
        expected_sha256=expected_sha256,
        kind=kind,
    )
    return name


def _promote_codex_state_to_cas(
    lock: _CodexCampaignLock,
    state: dict[str, Any],
) -> tuple[str, str]:
    """Persist canonical accepted state bytes in controller-owned CAS."""
    encoded = yaml.safe_dump(
        state,
        sort_keys=True,
        allow_unicode=True,
    ).encode("utf-8")
    if len(encoded) > _CODEX_MAX_YAML_BYTES:
        raise RuntimeError(
            f"accepted campaign state exceeds the {_CODEX_MAX_YAML_BYTES}-byte limit"
        )
    digest = hashlib.sha256(encoded).hexdigest()
    name = _codex_cas_name(digest, kind="state")
    lock.verify()
    try:
        os.stat(name, dir_fd=lock.directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        pass
    else:
        _verify_codex_controller_cas(
            lock,
            name=name,
            expected_sha256=digest,
            kind="state",
        )
        return digest, name

    temporary = f".{name}.{os.getpid()}.{time.time_ns()}.tmp"
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    descriptor = os.open(
        temporary,
        flags,
        0o600,
        dir_fd=lock.directory_fd,
    )
    try:
        view = memoryview(encoded)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise OSError("short write while persisting accepted state")
            view = view[written:]
        os.fchmod(descriptor, 0o600)
        os.fsync(descriptor)
    except BaseException:
        try:
            os.unlink(temporary, dir_fd=lock.directory_fd)
        except FileNotFoundError:
            pass
        raise
    finally:
        os.close(descriptor)
    try:
        os.replace(
            temporary,
            name,
            src_dir_fd=lock.directory_fd,
            dst_dir_fd=lock.directory_fd,
        )
        os.fsync(lock.directory_fd)
    except BaseException:
        try:
            os.unlink(temporary, dir_fd=lock.directory_fd)
        except FileNotFoundError:
            pass
        raise
    _verify_codex_controller_cas(
        lock,
        name=name,
        expected_sha256=digest,
        kind="state",
    )
    return digest, name


def _promote_codex_candidate_to_cas(
    lock: _CodexCampaignLock,
    campaign: _CodexCampaignConfig,
    verified: _CodexVerifiedArtifact,
) -> _CodexVerifiedArtifact:
    """Promote the source and every terminal artifact into controller CAS."""
    kernel = campaign.kernel_artifact
    if (
        verified.role != kernel.role
        or verified.workspace_path != kernel.workspace_path
        or not _path_is_within(verified.bundle_path, kernel.bundle_root)
    ):
        raise RuntimeError("candidate does not match campaign source contract")
    candidate_name = _promote_codex_path_to_cas(
        lock,
        campaign,
        source_path=verified.bundle_path,
        expected_sha256=verified.sha256,
        kind="candidate",
        label="candidate",
    )
    promoted_evidence: list[_CodexEvidenceArtifact] = []
    for artifact in verified.evidence_artifacts:
        if artifact.role == kernel.role or not _path_is_within(
            artifact.bundle_path, kernel.bundle_root
        ):
            raise RuntimeError("terminal evidence artifact does not match campaign contract")
        evidence_name = _promote_codex_path_to_cas(
            lock,
            campaign,
            source_path=artifact.bundle_path,
            expected_sha256=artifact.sha256,
            kind="evidence",
            label=f"terminal evidence role {artifact.role!r}",
        )
        promoted_evidence.append(
            _CodexEvidenceArtifact(
                role=artifact.role,
                bundle_path=artifact.bundle_path,
                sha256=artifact.sha256,
                cas_name=evidence_name,
            )
        )
    return _CodexVerifiedArtifact(
        role=verified.role,
        bundle_path=verified.bundle_path,
        sha256=verified.sha256,
        workspace_path=verified.workspace_path,
        cas_name=candidate_name,
        evidence_artifacts=tuple(promoted_evidence),
    )


def _load_codex_recovery_candidate(
    lock: _CodexCampaignLock,
    campaign_root: Path,
) -> _CodexRecoveryCandidate | None:
    payload = lock.read_json("active-candidate.json")
    if payload is None:
        return None
    return _codex_recovery_candidate_from_payload(lock, campaign_root, payload)


def _codex_recovery_candidate_from_payload(
    lock: _CodexCampaignLock,
    campaign_root: Path,
    payload: dict[str, Any],
) -> _CodexRecoveryCandidate:
    """Validate controller-owned fields needed to recover the accepted source."""
    if (
        payload.get("schema") != 3
        or payload.get("campaign_root") != str(campaign_root)
        or payload.get("evidence_trust") != "self_attested"
    ):
        raise RuntimeError("persisted active candidate recovery identity is invalid")
    role = payload.get("source_role")
    campaign_root_device = payload.get("campaign_root_device")
    campaign_root_inode = payload.get("campaign_root_inode")
    state_sha256 = payload.get("state_sha256")
    state_bytes_sha256 = payload.get("state_bytes_sha256")
    state_cas_name = payload.get("state_cas_name")
    raw_workspace_path = payload.get("workspace_path")
    workspace_mode = payload.get("workspace_mode")
    workspace_parent_device = payload.get("workspace_parent_device")
    workspace_parent_inode = payload.get("workspace_parent_inode")
    digest = payload.get("sha256")
    cas_name = payload.get("cas_name")
    raw_relative = payload.get("bundle_relative_path")
    if not isinstance(role, str) or not role.strip():
        raise RuntimeError("persisted recovery candidate has an invalid source role")
    if (
        isinstance(campaign_root_device, bool)
        or not isinstance(campaign_root_device, int)
        or campaign_root_device < 0
        or isinstance(campaign_root_inode, bool)
        or not isinstance(campaign_root_inode, int)
        or campaign_root_inode < 1
    ):
        raise RuntimeError("persisted recovery candidate has an invalid campaign root identity")
    if (
        not isinstance(state_sha256, str)
        or re.fullmatch(r"[0-9a-f]{64}", state_sha256) is None
        or not isinstance(state_bytes_sha256, str)
        or re.fullmatch(r"[0-9a-f]{64}", state_bytes_sha256) is None
        or not isinstance(state_cas_name, str)
    ):
        raise RuntimeError("persisted recovery candidate has invalid state CAS metadata")
    if not isinstance(raw_workspace_path, str) or not raw_workspace_path:
        raise RuntimeError("persisted recovery candidate has no workspace path")
    workspace_path = Path(raw_workspace_path).expanduser()
    if not workspace_path.is_absolute() or workspace_path.resolve(strict=False) != workspace_path:
        raise RuntimeError("persisted recovery candidate workspace path is not canonical")
    if (
        isinstance(workspace_mode, bool)
        or not isinstance(workspace_mode, int)
        or workspace_mode < 0
        or workspace_mode > 0o7777
    ):
        raise RuntimeError("persisted recovery candidate has an invalid mode")
    if (
        isinstance(workspace_parent_device, bool)
        or not isinstance(workspace_parent_device, int)
        or workspace_parent_device < 0
        or isinstance(workspace_parent_inode, bool)
        or not isinstance(workspace_parent_inode, int)
        or workspace_parent_inode < 1
    ):
        raise RuntimeError("persisted recovery candidate has an invalid workspace parent identity")
    if (
        not isinstance(digest, str)
        or re.fullmatch(r"[0-9a-f]{64}", digest) is None
        or not isinstance(cas_name, str)
    ):
        raise RuntimeError("persisted recovery candidate has invalid CAS metadata")
    if not isinstance(raw_relative, str) or not raw_relative:
        raise RuntimeError("persisted recovery candidate has no bundle path")
    relative = Path(raw_relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise RuntimeError("persisted recovery candidate bundle path is invalid")
    _verify_codex_controller_cas(
        lock,
        name=cas_name,
        expected_sha256=digest,
    )
    _verify_codex_controller_cas(
        lock,
        name=state_cas_name,
        expected_sha256=state_bytes_sha256,
        kind="state",
    )
    return _CodexRecoveryCandidate(
        verified=_CodexVerifiedArtifact(
            role=role.strip(),
            bundle_path=relative,
            sha256=digest,
            workspace_path=workspace_path,
            cas_name=cas_name,
        ),
        campaign_root_device=campaign_root_device,
        campaign_root_inode=campaign_root_inode,
        state_sha256=state_sha256,
        state_bytes_sha256=state_bytes_sha256,
        state_cas_name=state_cas_name,
        workspace_mode=workspace_mode,
        workspace_parent_device=workspace_parent_device,
        workspace_parent_inode=workspace_parent_inode,
        payload=payload,
    )


def _write_codex_active_candidate(
    lock: _CodexCampaignLock,
    campaign: _CodexCampaignConfig,
    state: dict[str, Any],
    verified: _CodexVerifiedArtifact,
    *,
    active_review_id: str | None,
    task_contract_sha256: str,
) -> _CodexRecoveryCandidate:
    if verified.cas_name is None:
        raise RuntimeError("accepted candidate was not promoted to controller CAS")
    state_bytes_sha256, state_cas_name = _promote_codex_state_to_cas(lock, state)
    relative = verified.bundle_path.relative_to(campaign.kernel_artifact.bundle_root)
    terminal_artifacts = []
    for artifact in verified.evidence_artifacts:
        if artifact.cas_name is None:
            raise RuntimeError("terminal evidence artifact was not promoted to controller CAS")
        terminal_artifacts.append(
            {
                "role": artifact.role,
                "bundle_relative_path": str(
                    artifact.bundle_path.relative_to(campaign.kernel_artifact.bundle_root)
                ),
                "sha256": artifact.sha256,
                "cas_name": artifact.cas_name,
            }
        )
    payload = {
        "schema": 3,
        "campaign_root": str(campaign.root),
        "campaign_root_device": campaign.root_device,
        "campaign_root_inode": campaign.root_inode,
        "state_sha256": _codex_state_sha256(state),
        "state_bytes_sha256": state_bytes_sha256,
        "state_cas_name": state_cas_name,
        "status": state.get("status"),
        "round": _campaign_round(state, context="accepted campaign state"),
        "active_review_id": active_review_id,
        "task_contract_sha256": task_contract_sha256,
        "source_role": verified.role,
        "bundle_relative_path": str(relative),
        "workspace_path": str(verified.workspace_path),
        "workspace_mode": campaign.kernel_artifact.workspace_mode,
        "workspace_parent_device": (campaign.kernel_artifact.workspace_parent_device),
        "workspace_parent_inode": (campaign.kernel_artifact.workspace_parent_inode),
        "sha256": verified.sha256,
        "cas_name": verified.cas_name,
        "terminal_artifacts": terminal_artifacts,
        "evidence_trust": "self_attested",
    }
    lock.write_manifest("active-candidate.json", payload)
    return _codex_recovery_candidate_from_payload(lock, campaign.root, payload)


def _persist_codex_active_candidate(
    lock: _CodexCampaignLock,
    campaign: _CodexCampaignConfig,
    state: dict[str, Any],
    verified: _CodexVerifiedArtifact,
    *,
    active_review_id: str | None,
    task_contract_sha256: str,
) -> tuple[_CodexRecoveryCandidate, BaseException | None]:
    """Persist acceptance, detecting an error reported after durable publication."""
    try:
        recovery = _write_codex_active_candidate(
            lock,
            campaign,
            state,
            verified,
            active_review_id=active_review_id,
            task_contract_sha256=task_contract_sha256,
        )
        return recovery, None
    except BaseException as write_error:
        loaded = _load_codex_active_candidate(lock, campaign)
        if loaded is None:
            raise
        accepted, payload = loaded
        expected = (
            _codex_state_sha256(state),
            state.get("status"),
            _campaign_round(state, context="accepted campaign state"),
            active_review_id,
            task_contract_sha256,
            verified.sha256,
            verified.cas_name,
        )
        observed = (
            accepted.state_sha256,
            accepted.status,
            accepted.round,
            accepted.active_review_id,
            accepted.task_contract_sha256,
            accepted.verified.sha256,
            accepted.verified.cas_name,
        )
        if observed != expected:
            raise
        _validate_codex_active_terminal_cas(
            lock,
            campaign,
            accepted,
            payload,
        )
        recovery = _codex_recovery_candidate_from_payload(
            lock,
            campaign.root,
            payload,
        )
        return recovery, write_error


def _publish_codex_candidate_acceptance(
    lock: _CodexCampaignLock,
    campaign: _CodexCampaignConfig,
    state: dict[str, Any],
    verified: _CodexVerifiedArtifact,
    *,
    active_review_id: str | None,
    task_contract_sha256: str,
) -> _CodexCandidatePublication:
    promoted = _promote_codex_candidate_to_cas(
        lock,
        campaign,
        verified,
    )
    recovery, deferred_error = _persist_codex_active_candidate(
        lock,
        campaign,
        state,
        promoted,
        active_review_id=active_review_id,
        task_contract_sha256=task_contract_sha256,
    )
    return _CodexCandidatePublication(
        verified=promoted,
        recovery=recovery,
        deferred_error=deferred_error,
    )


def _load_codex_active_candidate(
    lock: _CodexCampaignLock,
    campaign: _CodexCampaignConfig,
) -> tuple[_CodexAcceptedState, dict[str, Any]] | None:
    payload = lock.read_json("active-candidate.json")
    if payload is None:
        return None
    kernel = campaign.kernel_artifact
    expected_exact = {
        "schema": 3,
        "campaign_root": str(campaign.root),
        "campaign_root_device": campaign.root_device,
        "campaign_root_inode": campaign.root_inode,
        "source_role": kernel.role,
        "workspace_path": str(kernel.workspace_path),
        "workspace_mode": kernel.workspace_mode,
        "workspace_parent_device": kernel.workspace_parent_device,
        "workspace_parent_inode": kernel.workspace_parent_inode,
        "evidence_trust": "self_attested",
    }
    for key, value in expected_exact.items():
        if key not in payload or payload[key] != value:
            raise RuntimeError(
                f"persisted active candidate does not match the controller contract for {key}"
            )
    status = payload.get("status")
    round_number = payload.get("round")
    state_sha256 = payload.get("state_sha256")
    state_bytes_sha256 = payload.get("state_bytes_sha256")
    state_cas_name = payload.get("state_cas_name")
    recorded_review_id = payload.get("active_review_id")
    task_contract_sha256 = payload.get("task_contract_sha256")
    digest = payload.get("sha256")
    cas_name = payload.get("cas_name")
    raw_relative = payload.get("bundle_relative_path")
    if status not in {"CONTINUE_REQUIRED", "BEAT_BASELINE"}:
        raise RuntimeError("persisted active candidate has an invalid status")
    if "active_review_id" not in payload or (
        recorded_review_id is not None
        and (not isinstance(recorded_review_id, str) or not recorded_review_id.strip())
    ):
        raise RuntimeError("persisted active candidate has an invalid active review ID")
    if (
        not isinstance(task_contract_sha256, str)
        or re.fullmatch(r"[0-9a-f]{64}", task_contract_sha256) is None
    ):
        raise RuntimeError("persisted active candidate has an invalid task contract digest")
    if isinstance(round_number, bool) or not isinstance(round_number, int) or round_number < 0:
        raise RuntimeError("persisted active candidate has an invalid round")
    if not isinstance(state_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", state_sha256) is None:
        raise RuntimeError("persisted active candidate has an invalid state digest")
    if (
        not isinstance(state_bytes_sha256, str)
        or re.fullmatch(r"[0-9a-f]{64}", state_bytes_sha256) is None
        or not isinstance(state_cas_name, str)
    ):
        raise RuntimeError("persisted active candidate has invalid state CAS metadata")
    if (
        not isinstance(digest, str)
        or re.fullmatch(r"[0-9a-f]{64}", digest) is None
        or not isinstance(cas_name, str)
    ):
        raise RuntimeError("persisted active candidate has invalid CAS metadata")
    if not isinstance(raw_relative, str) or not raw_relative:
        raise RuntimeError("persisted active candidate has no bundle source path")
    relative = Path(raw_relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise RuntimeError("persisted active candidate bundle path is invalid")
    _verify_codex_controller_cas(
        lock,
        name=cas_name,
        expected_sha256=digest,
    )
    _verify_codex_controller_cas(
        lock,
        name=state_cas_name,
        expected_sha256=state_bytes_sha256,
        kind="state",
    )
    verified = _CodexVerifiedArtifact(
        role=kernel.role,
        bundle_path=kernel.bundle_root / relative,
        sha256=digest,
        workspace_path=kernel.workspace_path,
        cas_name=cas_name,
    )
    accepted = _CodexAcceptedState(
        verified=verified,
        state_sha256=state_sha256,
        state_bytes_sha256=state_bytes_sha256,
        state_cas_name=state_cas_name,
        status=status,
        round=round_number,
        active_review_id=recorded_review_id,
        task_contract_sha256=task_contract_sha256,
    )
    return accepted, payload


def _validate_codex_active_terminal_cas(
    lock: _CodexCampaignLock,
    campaign: _CodexCampaignConfig,
    accepted: _CodexAcceptedState,
    payload: dict[str, Any],
) -> None:
    """Validate auxiliary evidence only after the source recovery CAS is armed."""
    kernel = campaign.kernel_artifact
    raw_terminal_artifacts = payload.get("terminal_artifacts")
    if not isinstance(raw_terminal_artifacts, list):
        raise _CodexStateError(
            "persisted active candidate has invalid terminal artifact metadata"
        )
    expected_terminal_roles = (
        set(campaign.terminal_evidence.required_artifacts) - {kernel.role}
        if (accepted.status == "BEAT_BASELINE" and campaign.terminal_evidence is not None)
        else set()
    )
    terminal_roles: set[str] = set()
    for item in raw_terminal_artifacts:
        if not isinstance(item, dict):
            raise _CodexStateError(
                "persisted active candidate terminal artifact must be an object"
            )
        role = item.get("role")
        artifact_digest = item.get("sha256")
        artifact_cas_name = item.get("cas_name")
        artifact_relative_value = item.get("bundle_relative_path")
        if (
            not isinstance(role, str)
            or not role
            or role in terminal_roles
            or not isinstance(artifact_digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", artifact_digest) is None
            or not isinstance(artifact_cas_name, str)
            or not isinstance(artifact_relative_value, str)
            or not artifact_relative_value
        ):
            raise RuntimeError("persisted active candidate has invalid terminal artifact metadata")
        artifact_relative = Path(artifact_relative_value)
        if artifact_relative.is_absolute() or ".." in artifact_relative.parts:
            raise RuntimeError("persisted active candidate terminal artifact path is invalid")
        _verify_codex_controller_cas(
            lock,
            name=artifact_cas_name,
            expected_sha256=artifact_digest,
            kind="evidence",
        )
        terminal_roles.add(role)
    if terminal_roles != expected_terminal_roles:
        raise RuntimeError(
            "persisted active candidate does not contain every required terminal evidence artifact"
        )


def _ensure_private_owned_directory(path: Path) -> Path:
    """Create or validate one caller-private 0700 directory without chmoding peers."""
    absolute = _absolute_lexical_path(path)
    if absolute.parent == absolute or not absolute.name:
        parent_fd = None
        descriptor = _open_directory_chain_no_symlinks(absolute)
        created = False
    else:
        parent_fd = _open_directory_chain_no_symlinks(
            absolute.parent,
            create=True,
            create_mode=0o700,
        )
        created = False
        try:
            try:
                os.mkdir(absolute.name, 0o700, dir_fd=parent_fd)
                created = True
            except FileExistsError:
                pass
            flags = (
                os.O_RDONLY
                | getattr(os, "O_DIRECTORY", 0)
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_CLOEXEC", 0)
            )
            descriptor = os.open(absolute.name, flags, dir_fd=parent_fd)
        finally:
            os.close(parent_fd)
    try:
        if created:
            os.fchmod(descriptor, 0o700)
        directory_stat = os.fstat(descriptor)
        if not stat.S_ISDIR(directory_stat.st_mode):
            raise RuntimeError(f"private runtime path is not a directory: {absolute}")
        if directory_stat.st_uid != os.getuid():
            raise RuntimeError(
                f"private runtime directory is not owned by uid {os.getuid()}: {absolute}"
            )
        if stat.S_IMODE(directory_stat.st_mode) != 0o700:
            raise RuntimeError(
                f"existing private runtime directory must already have mode 0700: {absolute}"
            )
    finally:
        os.close(descriptor)
    _verify_named_directory_identity(
        absolute,
        expected_device=directory_stat.st_dev,
        expected_inode=directory_stat.st_ino,
        label="private runtime directory",
    )
    return absolute


def _controller_runtime_dir() -> Path:
    configured = os.getenv("KERNEL_AGENTS_CODEX_CONTROLLER_RUNTIME_DIR", "").strip()
    if configured:
        candidates = [Path(configured).expanduser()]
    else:
        xdg_runtime = os.getenv("XDG_RUNTIME_DIR", "").strip()
        candidates = []
        if xdg_runtime:
            candidates.append(Path(xdg_runtime) / "kernelforge/codex-controller")
        candidates.append(Path.home() / ".local/state/kernelforge/codex-controller")
    last_error: BaseException | None = None
    for path in candidates:
        try:
            return _ensure_private_owned_directory(path)
        except (OSError, RuntimeError) as exc:
            last_error = exc
            if configured:
                raise RuntimeError(
                    f"cannot use Codex controller runtime directory {path}: {exc}"
                ) from exc
    raise RuntimeError("cannot create a Codex controller runtime directory") from (last_error)


def _acquire_codex_campaign_lock(
    root: Path,
    *,
    agent_writable_roots: tuple[Path, ...] = (),
) -> _CodexCampaignLock:
    lexical_root = _absolute_lexical_path(root)
    runtime_base = _controller_runtime_dir()
    key = hashlib.sha256(str(lexical_root).encode()).hexdigest()
    runtime_dir = _ensure_private_owned_directory(runtime_base / key)
    if not _path_is_within(runtime_dir, runtime_base):
        raise RuntimeError("Codex campaign runtime directory escaped the controller runtime root")
    for writable_root in agent_writable_roots:
        canonical_writable = writable_root.resolve(strict=False)
        if _path_is_within(runtime_dir, canonical_writable):
            raise RuntimeError(
                "Codex controller runtime directory must be outside every "
                f"agent-writable root: {runtime_dir}"
            )
    name = "controller.lock"
    directory_fd = os.open(
        runtime_dir,
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0),
    )
    guard = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        guard.bind(f"\0kernelforge-codex-{os.getuid()}-{key}")
    except PermissionError:
        # Some outer sandboxes forbid abstract AF_UNIX addresses. The lock
        # remains protected by its controller-only directory, flock, and inode
        # verification in that environment.
        guard.close()
        guard = None
    except OSError as exc:
        guard.close()
        os.close(directory_fd)
        raise RuntimeError(f"another Codex campaign controller holds {runtime_dir / name}") from exc
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    descriptor: int | None = None
    try:
        try:
            descriptor = os.open(name, flags, 0o600, dir_fd=directory_fd)
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (OSError, BlockingIOError) as exc:
            raise RuntimeError(
                f"another Codex campaign controller holds {runtime_dir / name}"
            ) from exc
        metadata = (
            f"pid: {os.getpid()}\nstarted_unix: {time.time():.6f}\ncampaign_root: {lexical_root}\n"
        ).encode()
        os.ftruncate(descriptor, 0)
        view = memoryview(metadata)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise OSError("short write while initializing Codex campaign lock")
            view = view[written:]
        os.fsync(descriptor)
        return _CodexCampaignLock(
            runtime_dir=runtime_dir,
            directory_fd=directory_fd,
            path=runtime_dir / name,
            descriptor=descriptor,
            guard_socket=guard,
        )
    except BaseException:
        if descriptor is not None:
            with contextlib.suppress(OSError):
                os.close(descriptor)
        if guard is not None:
            with contextlib.suppress(OSError):
                guard.close()
        with contextlib.suppress(OSError):
            os.close(directory_fd)
        raise


def _write_codex_controller_manifest(
    lock: _CodexCampaignLock,
    campaign: _CodexCampaignConfig,
    state: dict[str, Any],
    verified: _CodexVerifiedArtifact,
    *,
    task_contract_sha256: str,
) -> Path:
    round_number = _campaign_round(state, context="campaign state")
    status = str(state.get("status"))
    payload = {
        "schema": 1,
        "campaign_root": str(campaign.root),
        "campaign_root_device": campaign.root_device,
        "campaign_root_inode": campaign.root_inode,
        "status": status,
        "round": round_number,
        "experiment_id": _campaign_experiment_id(state),
        "next_experiment_id": _campaign_next_experiment_id(state),
        "source_role": verified.role,
        "bundle_path": str(verified.bundle_path),
        "controller_cas_name": verified.cas_name,
        "workspace_path": str(verified.workspace_path),
        "workspace_mode": campaign.kernel_artifact.workspace_mode,
        "workspace_parent_device": (campaign.kernel_artifact.workspace_parent_device),
        "workspace_parent_inode": (campaign.kernel_artifact.workspace_parent_inode),
        "sha256": verified.sha256,
        "terminal_artifacts": [
            {
                "role": artifact.role,
                "bundle_path": str(artifact.bundle_path),
                "sha256": artifact.sha256,
                "controller_cas_name": artifact.cas_name,
            }
            for artifact in verified.evidence_artifacts
        ],
        "state_sha256": _codex_state_sha256(state),
        "task_contract_sha256": task_contract_sha256,
        "evidence_trust": "self_attested",
        "trust_scope": (
            "Controller observed byte identity only. It did not run a benchmark "
            "or correctness harness and does not independently prove the "
            "self-attested performance/correctness claims."
        ),
    }
    return lock.write_manifest(
        f"round-{round_number:06d}-{status.lower()}.json",
        payload,
    )


def _load_codex_campaign_budget(
    lock: _CodexCampaignLock,
    campaign: _CodexCampaignConfig,
    *,
    active_review_id: str | None = None,
    task_contract_sha256: str,
) -> dict[str, Any]:
    terminal = campaign.terminal_evidence
    assert terminal is not None
    if re.fullmatch(r"[0-9a-f]{64}", task_contract_sha256) is None:
        raise RuntimeError("invalid canonical Codex task contract digest")
    contract_payload = {
        "root": str(campaign.root),
        "task_contract_sha256": task_contract_sha256,
        "state_path": str(campaign.state_path),
        "round_timeout_sec": campaign.round_timeout_sec,
        "retry_max_attempts": campaign.retry_max_attempts,
        "retry_backoff_sec": campaign.retry_backoff_sec,
        "retry_backoff_max_sec": campaign.retry_backoff_max_sec,
        "kernel_artifact": {
            "state_field": campaign.kernel_artifact.state_field,
            "bundle_root": str(campaign.kernel_artifact.bundle_root),
            "role": campaign.kernel_artifact.role,
            "workspace_path": str(campaign.kernel_artifact.workspace_path),
            "workspace_mode": campaign.kernel_artifact.workspace_mode,
            "workspace_parent_device": (campaign.kernel_artifact.workspace_parent_device),
            "workspace_parent_inode": (campaign.kernel_artifact.workspace_parent_inode),
        },
        "terminal_evidence": {
            "trust": terminal.trust,
            "state_field": terminal.state_field,
            "shapes": {
                name: {
                    "max_candidate_ms": gate.max_candidate_ms,
                    "max_ratio": gate.max_ratio,
                }
                for name, gate in sorted(terminal.shapes.items())
            },
            "min_candidate_samples": terminal.min_candidate_samples,
            "min_reference_samples": terminal.min_reference_samples,
            "require_pairwise_ratio": terminal.require_pairwise_ratio,
            "pairwise_ratio_waiver": terminal.pairwise_ratio_waiver,
            "correctness_shapes": terminal.correctness_shapes,
            "resource_limits": terminal.resource_limits,
            "required_artifacts": terminal.required_artifacts,
            "require_round_advance": terminal.require_round_advance,
            "require_experiment_ids": terminal.require_experiment_ids,
        },
    }
    contract_sha256 = hashlib.sha256(
        json.dumps(
            contract_payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    budget = lock.read_json("budget.json")
    if budget is None:
        started_unix = time.time()
        budget = {
            "schema": 1,
            "campaign_root": str(campaign.root),
            "campaign_root_device": campaign.root_device,
            "campaign_root_inode": campaign.root_inode,
            "max_rounds": campaign.max_rounds,
            "max_seconds": campaign.max_seconds,
            "contract_sha256": contract_sha256,
            "bundle_device": campaign.kernel_artifact.bundle_device,
            "bundle_inode": campaign.kernel_artifact.bundle_inode,
            "active_review_id": active_review_id,
            "task_contract_sha256": task_contract_sha256,
            "started_unix": started_unix,
            "deadline_unix": started_unix + campaign.max_seconds,
            "rounds_used": 0,
        }
        lock.write_manifest("budget.json", budget)
        return budget
    expected = {
        "campaign_root": str(campaign.root),
        "campaign_root_device": campaign.root_device,
        "campaign_root_inode": campaign.root_inode,
        "max_rounds": campaign.max_rounds,
        "max_seconds": campaign.max_seconds,
        "contract_sha256": contract_sha256,
        "bundle_device": campaign.kernel_artifact.bundle_device,
        "bundle_inode": campaign.kernel_artifact.bundle_inode,
        "active_review_id": active_review_id,
        "task_contract_sha256": task_contract_sha256,
    }
    for key, value in expected.items():
        if key not in budget or budget[key] != value:
            if key == "task_contract_sha256":
                raise RuntimeError("full Codex campaign task contract changed since initial entry")
            raise RuntimeError(
                "persisted Codex campaign budget does not match the active "
                f"controller contract for {key}"
            )
    deadline = budget.get("deadline_unix")
    rounds_used = budget.get("rounds_used")
    if (
        isinstance(deadline, bool)
        or not isinstance(deadline, (int, float))
        or not math.isfinite(float(deadline))
        or isinstance(rounds_used, bool)
        or not isinstance(rounds_used, int)
        or rounds_used < 0
        or rounds_used > campaign.max_rounds
    ):
        raise RuntimeError("persisted Codex campaign budget is invalid")
    return budget


def _consume_codex_campaign_round(
    lock: _CodexCampaignLock,
    budget: dict[str, Any],
) -> int:
    rounds_used = int(budget["rounds_used"]) + 1
    budget["rounds_used"] = rounds_used
    lock.write_manifest("budget.json", budget)
    return rounds_used


def _direct_team_review_requests_revision(text: str) -> bool:
    """Return whether an implementation reviewer requested another builder turn."""
    verdict = (text or "").upper()
    return "VERDICT: REVISE" in verdict or "VERDICT: REJECT" in verdict


def _direct_team_specialist_context(prompt: str) -> str:
    """Keep specialists on the task card, excluding builder-only context."""
    start = prompt.find("## GPU target")
    if start < 0:
        return limit_text(
            prompt,
            label="specialist task context",
            max_chars=16_000,
        )
    stops = [
        prompt.find(marker, start)
        for marker in (
            "\n## Backend expertise",
            "\n## Resumed experiment history",
            "\nRuntime contract:",
        )
    ]
    end = min((offset for offset in stops if offset >= 0), default=len(prompt))
    return limit_text(
        prompt[start:end].strip(),
        label="specialist task context",
        max_chars=16_000,
    )


async def _run_codex_direct_edit_team(
    prompt: str,
    *,
    cwd: str,
    config: Config,
    timeout_sec: int,
    sandbox: str,
    additional_dirs: list[str] | None = None,
) -> CodexExecResult:
    """Run independent specialists around the sole writable Codex builder."""
    from kernel_agents.monitor.agent_status import AgentLog, AgentStatus

    status = AgentStatus(cwd)
    team_names = {
        "orchestrator",
        "architect",
        "verification-fellow",
        "builder",
        "reviewer",
    }
    for name, entry in status.get_all().get("agents", {}).items():
        if name not in team_names and entry.get("state") in {
            "running",
            "working",
            "waiting",
        }:
            status.update_agent(name, "stopped", "superseded by Codex direct-edit team")
    status.update_agent(
        "orchestrator",
        "running",
        "coordinating Codex direct-edit team",
        extra={"stage": "team-plan"},
    )
    status.update_agent("architect", "working", "analyzing architecture and roofline")
    status.update_agent(
        "verification-fellow",
        "working",
        "analyzing correctness, graph, and TP risks",
    )

    # Advisory agents must not block the sole writable Builder for most of a
    # run. A timeout fails open and Builder proceeds with the available report.
    specialist_timeout = max(60, min(timeout_sec, 600))
    # Codex's Linux read-only sandbox configures a private loopback device.
    # Some GPU containers deny that RTM_NEWADDR operation before the first
    # repository command.  When the operator has already explicitly selected
    # danger-full-access for container-level GPU isolation, keep that sandbox
    # for specialist processes and enforce their read-only role in the prompt.
    specialist_sandbox = (
        sandbox if sandbox == "danger-full-access" else "read-only"
    )
    specialist_context = _direct_team_specialist_context(prompt)
    common = f"""\
You are a read-only specialist in a KernelForge multi-agent team. Inspect the
repository and the task below using read-only commands. Do not edit files, run
GPU workloads, create commits, or launch another agent. Your report will be
given to the independent Reviewer, so cite concrete files/symbols and finish
with prioritized, testable recommendations. Return at most five findings and
900 words. Stop once you can name the highest-value next change and its cheapest
falsification test; do not reconstruct the entire project.
Keep repository discovery scoped to the current workspace. Use bounded `rg`
and narrow file reads; never run `find ..`, scan parent mounts, or dump raw logs.
Treat provider-handoff checkpoints and rejected logs in the task as history.
Prefer the current source, PROGRESS/ROOFLINE steering, and newest
machine-readable result for the active candidate.

{specialist_context}
"""
    architect_prompt = f"""\
{common}

Role: Architect. Reconstruct the end-to-end dataflow and ownership boundaries.
Check the implementation against the precedents, measured roofline,
launch/residency constraints, and the user's definition of done. Identify the
highest-value next change and the cheapest falsification test.
"""
    verification_prompt = f"""\
{common}

Role: Verification Fellow. Independently audit numerical equivalence, buffer
bounds, epochs/fail-stop, graph replay, TP peer-memory synchronization, and the
validation funnel. Focus on ways a fast-looking candidate could be invalid.
Name the minimum CPU/one-GPU/two-GPU gates required before TP8.
"""

    async def specialist(
        name: str,
        role_prompt: str,
    ) -> CodexExecResult | Exception:
        try:
            return await run_codex_exec(
                role_prompt,
                cwd=cwd,
                model=config.codex_model,
                reasoning_effort=config.lean_effort,
                cli_path=config.codex_cli,
                timeout_sec=specialist_timeout,
                sandbox=specialist_sandbox,
                runtime=config.codex_runtime,
                compact_token_limit=config.codex_compact_token_limit,
                usage_label=name,
            )
        except Exception as exc:  # noqa: BLE001 - advisory specialist fails open
            return exc

    def finish_specialist(name: str, result: CodexExecResult | Exception) -> str:
        if isinstance(result, Exception):
            detail = f"{type(result).__name__}: {result}"
            status.update_agent(name, "error", detail[:180])
            return f"{name} unavailable: {detail}"
        report = limit_text(
            result.final_text,
            label=f"{name} report",
            max_chars=6_000,
        )
        status.update_agent(name, "stopped", "report delivered to reviewer")
        AgentLog(cwd, name).append(report[:4000] or "(empty report)")
        return report or f"{name} returned no report"

    builder_prompt = f"""\
{prompt}

You are the sole writable Builder in this team. Parallel read-only specialists
are auditing architecture and correctness for the later Reviewer; do not wait
for them. Reconcile historical task notes against the current source and newest
machine-readable evidence, make focused multi-file changes, run the cheapest
applicable validation gates first, preserve verified wins, and report exact
evidence. Keep discovery inside the current workspace and task-declared scratch
directory. Never run broad `find` commands over parent or shared mounts; use
bounded `rg --files`, exact known paths, and narrow reads.
"""
    status.update_agent(
        "builder", "working", "implementing in parallel with specialists"
    )
    status.update_agent(
        "orchestrator", "waiting", "Builder owns the writable worktree",
        extra={"stage": "build"},
    )
    try:
        architect_result, verification_result, builder_result = await asyncio.gather(
            specialist("architect", architect_prompt),
            specialist("verification", verification_prompt),
            run_codex_exec(
                builder_prompt,
                cwd=cwd,
                model=config.codex_model,
                cli_path=config.codex_cli,
                timeout_sec=timeout_sec,
                sandbox=sandbox,
                additional_dirs=additional_dirs,
                runtime=config.codex_runtime,
                compact_token_limit=config.codex_compact_token_limit,
                usage_label="builder",
            ),
        )
    except BaseException as exc:
        status.update_agent("builder", "error", f"{type(exc).__name__}: {exc}"[:180])
        status.update_agent("orchestrator", "error", "Builder failed")
        raise
    architect_report = finish_specialist("architect", architect_result)
    verification_report = finish_specialist(
        "verification-fellow", verification_result
    )
    team_context = f"""\
## Independent Architect report
{architect_report}

## Independent Verification Fellow report
{verification_report}
"""
    status.update_agent("builder", "waiting", "implementation ready for review")

    builder_report = limit_text(
        builder_result.final_text,
        label="builder report",
        max_chars=8_000,
    )
    reviewer_team_context = limit_text(
        team_context,
        label="specialist review context",
        max_chars=4_000,
    )
    reviewer_prompt = f"""\
You are the independent implementation Reviewer in a KernelForge multi-agent
team. Inspect the current repository and git diff read-only. Do not edit files,
run GPU workloads, create commits, or launch another agent. Review the actual
changes, not just the Builder's claims, against the full task and both
specialist reports. Check numerical gates, bounds/synchronization, fallback,
graph safety, performance evidence, and whether this is a decoder-layer
MonoKernel rather than an MoE-only kernel.

{prompt}

{reviewer_team_context}

## Builder report
{builder_report}

End with exactly one line: `VERDICT: APPROVE` or `VERDICT: REVISE`.
Use REVISE only for a concrete correctness, safety, integration, or evidence
defect that the Builder can act on now, and list the required fixes first.
"""
    status.update_agent("reviewer", "working", "reviewing implementation and evidence")
    status.update_agent(
        "orchestrator", "waiting", "independent implementation review",
        extra={"stage": "review"},
    )
    reviewer_result = await run_codex_exec(
        reviewer_prompt,
        cwd=cwd,
        model=config.codex_model,
        reasoning_effort=config.lean_effort,
        cli_path=config.codex_cli,
        timeout_sec=specialist_timeout,
        sandbox=specialist_sandbox,
        runtime=config.codex_runtime,
        compact_token_limit=config.codex_compact_token_limit,
        usage_label="reviewer",
    )
    reviewer_report = limit_text(
        reviewer_result.final_text,
        label="reviewer report",
        max_chars=6_000,
    )
    AgentLog(cwd, "reviewer").append(reviewer_report[:4000] or "(empty report)")

    if not _direct_team_review_requests_revision(reviewer_report):
        status.update_agent("reviewer", "stopped", "VERDICT: APPROVE")
        status.update_agent("builder", "stopped", "implementation approved")
        status.update_agent(
            "orchestrator", "stopped", "Codex team completed",
            extra={"stage": "done"},
        )
        return builder_result

    status.update_agent("reviewer", "stopped", "VERDICT: REVISE")
    status.update_agent("builder", "working", "applying reviewer-required fixes")
    status.update_agent(
        "orchestrator", "waiting", "review feedback returned to Builder",
        extra={"stage": "revision"},
    )
    revision_prompt = f"""\
{prompt}

## Your previous implementation report
{builder_report}

## Independent implementation review
{limit_text(reviewer_report, label="reviewer feedback", max_chars=6_000)}

This is the bounded revision turn. Inspect the current worktree, apply only the
reviewer-required fixes that repository evidence supports, and rerun the
cheapest relevant validation. Do not discard unrelated pre-existing work. Do
not push or create commits. Report the exact fixes and measured evidence.
"""
    try:
        revised_result = await run_codex_exec(
            revision_prompt,
            cwd=cwd,
            model=config.codex_model,
            cli_path=config.codex_cli,
            timeout_sec=timeout_sec,
            sandbox=sandbox,
            additional_dirs=additional_dirs,
            runtime=config.codex_runtime,
            compact_token_limit=config.codex_compact_token_limit,
            usage_label="builder-revision",
        )
    except BaseException as exc:
        status.update_agent("builder", "error", f"revision failed: {exc}"[:180])
        status.update_agent("orchestrator", "error", "Builder revision failed")
        raise
    status.update_agent("builder", "stopped", "review fixes implemented")
    status.update_agent(
        "orchestrator", "stopped", "Codex team completed after revision",
        extra={"stage": "done"},
    )
    return revised_result


async def run_codex_orchestrator(
    *,
    task_path: str | Path | None = None,
    task_yaml: str | None = None,
    config: Config,
    experiment_id: str | None = None,
    trio: bool = False,
) -> str | None:
    """Execute a direct ``kernel-agents run`` task with Codex.

    Flat mode gives one repository-level Codex agent the task. ``trio=True``
    provides a direct-edit team: parallel read-only Architect and Verification
    Fellow, one writable Builder, and a read-only implementation Reviewer with
    one bounded feedback turn. Optimization loops retain the stronger
    deterministic build/test/bench gates.
    """
    task_file = Path(task_path) if task_path is not None else None
    if task_file is not None and not task_file.exists():
        raise SystemExit(f"Error: Task file not found: {task_file}")
    if task_file is None and task_yaml is None:
        raise SystemExit("Error: Provide either task_path or task_yaml")

    def load_task() -> tuple[dict[str, Any], str]:
        rendered = (
            _read_bounded_regular_text(
                task_file,
                label="Codex task YAML",
                max_bytes=_CODEX_MAX_YAML_BYTES,
            )
            if task_file is not None
            else task_yaml
        )
        assert rendered is not None
        try:
            value = _load_unique_yaml(rendered) or {}
        except yaml.YAMLError as exc:
            raise ValueError(f"Codex task YAML is invalid: {exc}") from exc
        if not isinstance(value, dict):
            raise _CodexConfigError("Codex task YAML must contain a mapping")
        if value.get("gpu_target") != config.gpu_target:
            value["gpu_target"] = config.gpu_target
            rendered = yaml.safe_dump(value, sort_keys=False)
        return value, rendered

    task, pinned_task_yaml = load_task()
    cwd = str(Path(config.workspace or Path.cwd()).expanduser().resolve())
    campaign_root_hint = _codex_campaign_root_hint(task)
    campaign: _CodexCampaignConfig | None = None
    agent_writable_roots = [Path(cwd)]
    if campaign_root_hint is not None:
        agent_writable_roots.append(campaign_root_hint)
    agent_writable_roots.append(Path("/tmp"))
    temporary_root = os.getenv("TMPDIR", "").strip()
    if temporary_root:
        agent_writable_roots.append(Path(temporary_root))
    lock_handle = (
        _acquire_codex_campaign_lock(
            campaign_root_hint,
            agent_writable_roots=tuple(agent_writable_roots),
        )
        if campaign_root_hint is not None
        else None
    )
    seen_plans: set[str] = set()
    active_recovery: _CodexRecoveryCandidate | None = None
    terminal_reached = False
    pinned_review_id: str | None = None
    pinned_task_contract_sha256 = ""
    try:
        recovery = (
            _load_codex_recovery_candidate(
                lock_handle,
                campaign_root_hint,
            )
            if lock_handle is not None and campaign_root_hint is not None
            else None
        )
        if recovery is not None:
            active_recovery = recovery
            _restore_codex_recovery_candidate(
                lock_handle,
                recovery.verified,
                workspace_mode=recovery.workspace_mode,
                workspace_parent_device=recovery.workspace_parent_device,
                workspace_parent_inode=recovery.workspace_parent_inode,
            )
            _restore_codex_recovery_state(
                lock_handle,
                campaign_root_hint,
                recovery,
            )
        campaign = _codex_campaign_config(task, workspace=cwd)
        if campaign is not None and campaign.root != campaign_root_hint:
            raise RuntimeError("campaign root changed while arming controller recovery")
        loaded_active = (
            _load_codex_active_candidate(
                lock_handle,
                campaign,
            )
            if campaign and lock_handle is not None
            else None
        )
        accepted_state = loaded_active[0] if loaded_active is not None else None
        if accepted_state is not None:
            if active_recovery is None:
                raise RuntimeError("active Codex candidate lacks a durable recovery record")
            assert lock_handle is not None
            _validate_codex_active_terminal_cas(
                lock_handle,
                campaign,
                accepted_state,
                loaded_active[1],
            )
        elif campaign is not None and campaign.kernel_artifact.workspace_path.exists():
            initial_mode = stat.S_IMODE(campaign.kernel_artifact.workspace_path.stat().st_mode)
            if initial_mode != campaign.kernel_artifact.workspace_mode:
                raise RuntimeError(
                    "kernel_artifact.workspace_mode does not match the "
                    "pre-campaign workspace kernel mode"
                )
        pinned_review_id = _task_active_review_id(task) if campaign else None
        pinned_task_contract_sha256 = (
            _codex_task_contract_sha256(task, pinned_task_yaml) if campaign else ""
        )
        if accepted_state is not None:
            if accepted_state.active_review_id != pinned_review_id:
                raise RuntimeError(
                    "active_subagent_review.review_id changed or was removed "
                    "since the last controller-accepted campaign state"
                )
            if accepted_state.task_contract_sha256 != pinned_task_contract_sha256:
                raise RuntimeError("full Codex campaign task contract changed since initial entry")
        budget = (
            _load_codex_campaign_budget(
                lock_handle,
                campaign,
                active_review_id=pinned_review_id,
                task_contract_sha256=pinned_task_contract_sha256,
            )
            if campaign and lock_handle is not None
            else None
        )
        state = (
            _read_codex_campaign_state(
                campaign.state_path,
                campaign=campaign,
            )
            if campaign
            else None
        )
        if campaign and state is None:
            raise RuntimeError(
                "Codex campaign requires a seeded state.yaml with a "
                "controller-selected CONTINUE_REQUIRED next_experiment and "
                "verified candidate before launch"
            )
        if campaign:
            assert lock_handle is not None
            lock_handle.verify()
            _validate_codex_campaign_review(
                state,
                required_review_id=pinned_review_id,
            )
            if state is not None:
                if accepted_state is not None:
                    if (
                        accepted_state.state_sha256 != _codex_state_sha256(state)
                        or accepted_state.status != state.get("status")
                        or accepted_state.round != _campaign_round(state, context="campaign state")
                    ):
                        raise RuntimeError(
                            "campaign state does not match the last controller-accepted candidate"
                        )
                    verified = accepted_state.verified
                else:
                    verified = _validate_codex_campaign_state_contract(
                        campaign,
                        state,
                        previous_state=None,
                    )
                    if verified is None:
                        raise RuntimeError("campaign state lacks a verified kernel candidate")
                    publication = _publish_codex_candidate_acceptance(
                        lock_handle,
                        campaign,
                        state,
                        verified,
                        active_review_id=pinned_review_id,
                        task_contract_sha256=pinned_task_contract_sha256,
                    )
                    verified = publication.verified
                    active_recovery = publication.recovery
                    if publication.deferred_error is not None:
                        raise publication.deferred_error
                    _write_codex_controller_manifest(
                        lock_handle,
                        campaign,
                        state,
                        verified,
                        task_contract_sha256=pinned_task_contract_sha256,
                    )
                _restore_codex_workspace_candidate(
                    lock_handle,
                    campaign,
                    verified,
                )
        if campaign and state and state.get("status") == "BEAT_BASELINE":
            terminal_reached = True
            print("Campaign state is already BEAT_BASELINE; no Codex round needed")
            return

        backend = str((task.get("backends") or [""])[0])
        fellow_name = f"{backend}-fellow" if backend else "kernel fellow"
        expertise = _single_fellow_context(config, fellow_name)
        precedent_context = ""
        try:
            from kernel_agents.orchestrator.precedents import (
                research_precedents,
                task_kernel_path,
            )

            precedent_context = await research_precedents(
                config,
                program_md=pinned_task_yaml,
                workspace=cwd,
                kernel_path=task_kernel_path(task, cwd),
            )
        except Exception as exc:  # noqa: BLE001 - advisory research must fail open
            print(f"Warning: precedent scout skipped ({exc})", file=sys.stderr)
        resume_context = ""
        if experiment_id:
            try:
                from kernel_agents.tracker import ExperimentTracker

                resume_context = (
                    ExperimentTracker(config.experiments_dir).get(experiment_id).summary_table()
                )
            except FileNotFoundError:
                print(
                    f"Warning: Experiment {experiment_id} not found, starting fresh",
                    file=sys.stderr,
                )

        if campaign is None and getattr(config, "codex_patch_only", False):
            print("Starting kernel development with Codex patch-only host validation")
            print(f"  GPU target: {config.gpu_target}")
            print(f"  Model: {config.effective_model}")
            print(f"  Workspace: {cwd}")
            await _run_codex_patch_only_direct(
                task,
                pinned_task_yaml,
                config=config,
                cwd=cwd,
                fellow_name=fellow_name,
                expertise=expertise,
                resume_context=resume_context,
                precedent_context=precedent_context,
                trio=trio,
            )
            return

        sandbox = _direct_run_sandbox()
        print("Starting kernel development with Codex")
        print(f"  GPU target: {config.gpu_target}")
        print(f"  Model: {config.effective_model}")
        print(f"  Workspace: {cwd}")
        print(f"  Sandbox: {sandbox}")
        print(f"  Runtime: {config.codex_runtime}")
        if config.codex_runtime == "sdk":
            print(
                "  Context compaction: automatic at "
                f"{config.codex_compact_token_limit} tokens"
            )
        if campaign:
            print(
                f"  Campaign: up to {campaign.max_rounds} rounds / "
                f"{campaign.max_seconds / 3600.0:g} hours"
            )

        def validate_pinned_task(current_task: dict[str, Any], current_task_yaml: str) -> None:
            if campaign is None:
                return
            assert lock_handle is not None
            lock_handle.verify()
            current_review_id = _task_active_review_id(current_task)
            if current_review_id != pinned_review_id:
                raise RuntimeError(
                    "active_subagent_review.review_id changed or was removed "
                    "during an active Codex campaign"
                )
            if (
                _codex_task_contract_sha256(current_task, current_task_yaml)
                != pinned_task_contract_sha256
            ):
                raise RuntimeError("full Codex campaign task contract changed during an active run")
            current_campaign = _codex_campaign_config(
                current_task,
                workspace=cwd,
            )
            if current_campaign != campaign:
                raise RuntimeError("campaign controller contract changed during an active run")

        round_limit = (
            campaign.max_rounds - int(budget["rounds_used"])
            if campaign and budget is not None
            else 1
        )
        for local_round in range(1, round_limit + 1):
            if campaign:
                assert lock_handle is not None
                assert budget is not None
                remaining = float(budget["deadline_unix"]) - time.time()
                if remaining <= 0:
                    print("Codex campaign time budget exhausted")
                    return
                invocation_round = _consume_codex_campaign_round(
                    lock_handle,
                    budget,
                )
            else:
                invocation_round = local_round
            current_task, current_task_yaml = load_task()
            if campaign:
                assert lock_handle is not None
                validate_pinned_task(current_task, current_task_yaml)
                _validate_codex_campaign_review(
                    state,
                    required_review_id=pinned_review_id,
                )
                active_plan = _campaign_next_experiment(state)
                if active_plan:
                    if active_plan in seen_plans:
                        raise RuntimeError(
                            "campaign attempted to relaunch a previously used next_experiment"
                        )
                    seen_plans.add(active_plan)
                controller_context = _campaign_prompt_context(
                    campaign,
                    state,
                    invocation_round,
                    required_review_id=pinned_review_id,
                )
                assert budget is not None
                remaining = float(budget["deadline_unix"]) - time.time()
                if remaining <= 0:
                    print("Codex campaign time budget exhausted")
                    return
                timeout_sec = max(
                    1,
                    min(
                        config.codex_timeout_sec,
                        campaign.round_timeout_sec,
                        int(remaining),
                    ),
                )
                print(f"  Campaign round {invocation_round}/{campaign.max_rounds}")
            else:
                active_plan = ""
                controller_context = ""
                timeout_sec = config.codex_timeout_sec

            prompt = f"""\
You are KernelForge's repository-level GPU kernel development agent. Execute the
task below end to end in {cwd}. Inspect the repository first, then make focused
changes. Use the task's own build/test/benchmark commands (or the closest
documented repository commands) through the shell. Preserve the fastest
correctness-verified candidate, respect the SNR/numerical gates, and report
measured evidence. Do not push or create git commits.

Do not invoke Claude-specific `Agent` or `mcp__gpu__*` tool names. You have
Codex's native repository and shell tools instead.

## GPU target
{config.gpu_target}

## Task
```yaml
{current_task_yaml}
```

{controller_context}

{f"## Backend expertise ({fellow_name}){chr(10)}{expertise}" if expertise else ""}

{precedent_context}

{f"## Resumed experiment history{chr(10)}{resume_context}" if resume_context else ""}

Runtime contract: use Codex's native repository and shell tools. Any
Claude-specific `Agent` or `mcp__gpu__*` workflow in the reference text is not
available. Do not push or create commits.
"""
            ordinary_retries = 0
            advanced_after_failure = False
            while True:
                if campaign:
                    assert lock_handle is not None
                    lock_handle.verify()
                    assert budget is not None
                    remaining = float(budget["deadline_unix"]) - time.time()
                    if remaining <= 0:
                        print("Codex campaign time budget exhausted")
                        return
                    timeout_sec = max(
                        1,
                        min(
                            config.codex_timeout_sec,
                            campaign.round_timeout_sec,
                            int(remaining),
                        ),
                    )
                try:
                    if campaign and active_recovery is not None:
                        _verify_named_directory_identity(
                            campaign.root,
                            expected_device=campaign.root_device,
                            expected_inode=campaign.root_inode,
                            label="campaign root",
                        )
                        _restore_codex_workspace_candidate(
                            lock_handle,
                            campaign,
                            active_recovery.verified,
                        )
                    additional_dirs = (
                        [str(campaign.root)]
                        if campaign and sandbox == "workspace-write"
                        else None
                    )
                    if trio:
                        result = await _run_codex_direct_edit_team(
                            prompt,
                            cwd=cwd,
                            config=config,
                            timeout_sec=timeout_sec,
                            sandbox=sandbox,
                            additional_dirs=additional_dirs,
                        )
                    else:
                        result = await run_codex_exec(
                            prompt,
                            cwd=cwd,
                            model=config.codex_model,
                            cli_path=config.codex_cli,
                            timeout_sec=timeout_sec,
                            sandbox=sandbox,
                            additional_dirs=additional_dirs,
                            runtime=config.codex_runtime,
                            compact_token_limit=config.codex_compact_token_limit,
                        )
                    break
                except SDKResultError as exc:
                    if not campaign or not exc.retryable:
                        raise
                    assert lock_handle is not None
                    post_task, post_task_yaml = load_task()
                    validate_pinned_task(post_task, post_task_yaml)
                    observed_state = _read_codex_campaign_state(
                        campaign.state_path,
                        campaign=campaign,
                    )
                    if observed_state != state:
                        new_state, _, verified = _read_validated_codex_campaign_transition(
                            campaign,
                            previous_state=state,
                            active_plan=active_plan,
                            seen_plans=seen_plans,
                            required_review_id=pinned_review_id,
                            require_advanced_plan=True,
                        )
                        if verified is None:
                            raise RuntimeError(
                                "advanced CONTINUE_REQUIRED state lacks a "
                                "verified workspace candidate"
                            )
                        publication = _publish_codex_candidate_acceptance(
                            lock_handle,
                            campaign,
                            new_state,
                            verified,
                            active_review_id=pinned_review_id,
                            task_contract_sha256=pinned_task_contract_sha256,
                        )
                        verified = publication.verified
                        active_recovery = publication.recovery
                        if publication.deferred_error is not None:
                            raise publication.deferred_error
                        _write_codex_controller_manifest(
                            lock_handle,
                            campaign,
                            new_state,
                            verified,
                            task_contract_sha256=pinned_task_contract_sha256,
                        )
                        _restore_codex_workspace_candidate(
                            lock_handle,
                            campaign,
                            verified,
                        )
                        print(
                            "Codex campaign round ended with a retryable "
                            f"{exc.kind.value} failure after publishing a valid "
                            "next_experiment; continuing from persisted state"
                        )
                        state = new_state
                        advanced_after_failure = True
                        break
                    if ordinary_retries >= campaign.retry_max_attempts:
                        raise
                    delay = min(
                        campaign.retry_backoff_sec * (2**ordinary_retries),
                        campaign.retry_backoff_max_sec,
                    )
                    remaining = float(budget["deadline_unix"]) - time.time()
                    if delay >= remaining:
                        raise
                    ordinary_retries += 1
                    print(
                        "Codex campaign retryable "
                        f"{exc.kind.value} failure with unchanged state; "
                        f"retry {ordinary_retries}/"
                        f"{campaign.retry_max_attempts} in {delay:g}s"
                    )
                    await asyncio.sleep(delay)
            if campaign:
                post_task, post_task_yaml = load_task()
                validate_pinned_task(post_task, post_task_yaml)
            if advanced_after_failure:
                continue
            if result.final_text:
                print(result.final_text)
            if not campaign:
                return result.final_text if not trio else None

            assert lock_handle is not None
            lock_handle.verify()
            new_state, reached_target, verified = _read_validated_codex_campaign_transition(
                campaign,
                previous_state=state,
                active_plan=active_plan,
                seen_plans=seen_plans,
                required_review_id=pinned_review_id,
            )
            if verified is not None:
                publication = _publish_codex_candidate_acceptance(
                    lock_handle,
                    campaign,
                    new_state,
                    verified,
                    active_review_id=pinned_review_id,
                    task_contract_sha256=pinned_task_contract_sha256,
                )
                verified = publication.verified
                active_recovery = publication.recovery
                if publication.deferred_error is not None:
                    raise publication.deferred_error
                _write_codex_controller_manifest(
                    lock_handle,
                    campaign,
                    new_state,
                    verified,
                    task_contract_sha256=pinned_task_contract_sha256,
                )
            if reached_target:
                if verified is None:
                    raise RuntimeError("BEAT_BASELINE state lacks a verified workspace candidate")
                _restore_codex_workspace_candidate(
                    lock_handle,
                    campaign,
                    verified,
                )
                terminal_reached = True
                print("Codex campaign reached BEAT_BASELINE")
                return
            state = new_state
            if verified is None:
                raise RuntimeError("CONTINUE_REQUIRED state lacks a verified workspace candidate")
            _restore_codex_workspace_candidate(
                lock_handle,
                campaign,
                verified,
            )

        print(
            "Codex campaign round budget exhausted with "
            f"status {state.get('status') if state else '<missing>'}"
        )
    finally:
        active_exception = sys.exc_info()[0] is not None
        cleanup_error: BaseException | None = None
        if lock_handle is not None and active_recovery is not None and not terminal_reached:
            try:
                _restore_codex_recovery_candidate(
                    lock_handle,
                    active_recovery.verified,
                    workspace_mode=active_recovery.workspace_mode,
                    workspace_parent_device=active_recovery.workspace_parent_device,
                    workspace_parent_inode=active_recovery.workspace_parent_inode,
                )
                _restore_codex_recovery_state(
                    lock_handle,
                    Path(active_recovery.payload["campaign_root"]),
                    active_recovery,
                )
            except BaseException as exc:  # noqa: BLE001 - recovery boundary
                if active_exception:
                    print(
                        "Warning: failed to restore the last controller-accepted "
                        f"kernel while handling another error: {exc}",
                        file=sys.stderr,
                    )
                else:
                    cleanup_error = exc
        if lock_handle is not None:
            try:
                lock_handle.close()
            except BaseException as exc:  # noqa: BLE001 - lock cleanup boundary
                if active_exception or cleanup_error is not None:
                    print(
                        f"Warning: failed to close Codex campaign lock: {exc}",
                        file=sys.stderr,
                    )
                else:
                    cleanup_error = exc
        if cleanup_error is not None:
            raise cleanup_error


__all__ = [
    "CodexExecResult",
    "build_codex_command",
    "make_codex_agent_fn",
    "make_codex_trio_agent_fn",
    "parse_codex_jsonl",
    "run_codex_exec",
    "run_codex_orchestrator",
]
