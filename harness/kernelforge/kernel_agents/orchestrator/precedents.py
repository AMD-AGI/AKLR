# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""One-shot, cached precedent research for kernel campaigns.

The scout is deliberately separate from the kernel editor: it may inspect local
source and authoritative upstream material, but it cannot edit, build, benchmark,
or profile. Its compact card is injected into later design/edit turns and cached
across restarts so research does not become a per-iteration token tax.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import sys
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kernel_agents.orchestrator.prompt_budget import limit_text

if TYPE_CHECKING:
    from kernel_agents.config import Config
    from kernel_agents.tracker.usage import UsageAccumulator


_CACHE_VERSION = 1
_JSON_BLOCK = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_HTTP_SOURCE = re.compile(r"^https://", re.IGNORECASE)
_MATURITY = {
    "production-default",
    "production-optional",
    "experimental",
    "paper-only",
    "local-prototype",
}
_VERDICT = re.compile(r"^(?:adapt|probe|reject)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Precedent:
    """One implementation whose mechanism may transfer to the target kernel."""

    name: str
    source: str
    maturity: str
    mechanism: str
    transferable: str
    mismatch: str
    verdict: str


@dataclass(frozen=True)
class PrecedentCard:
    """Bounded design evidence consumed by the architect and patch author."""

    precedents: tuple[Precedent, ...] = field(default_factory=tuple)
    recommended_pattern: str = ""
    admission_probe: str = ""
    reject_if: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": _CACHE_VERSION,
            "precedents": [asdict(item) for item in self.precedents],
            "recommended_pattern": self.recommended_pattern,
            "admission_probe": self.admission_probe,
            "reject_if": self.reject_if,
        }


def _one_line(value: Any, limit: int) -> str:
    text = " ".join(str(value or "").split())
    return text[:limit]


def parse_precedent_card(text: str, *, max_sources: int = 3) -> PrecedentCard:
    """Parse the last valid JSON card, accepting a bare JSON response too."""
    candidates = [match.group(1) for match in _JSON_BLOCK.finditer(text or "")]
    stripped = (text or "").strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        candidates.append(stripped)

    payload: dict[str, Any] | None = None
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except (TypeError, ValueError):
            continue
        if isinstance(parsed, dict) and isinstance(parsed.get("precedents"), list):
            payload = parsed
    if payload is None:
        raise ValueError("precedent scout did not return a valid JSON card")

    items: list[Precedent] = []
    for raw in payload["precedents"][: max(0, max_sources)]:
        if not isinstance(raw, dict):
            continue
        name = _one_line(raw.get("name"), 120)
        source = _one_line(raw.get("source"), 300)
        mechanism = _one_line(raw.get("mechanism"), 320)
        transferable = _one_line(raw.get("transferable"), 320)
        mismatch = _one_line(raw.get("mismatch"), 320)
        maturity = _one_line(raw.get("maturity"), 80).lower()
        verdict = _one_line(raw.get("verdict"), 160)
        if (
            not name
            or not source
            or not mechanism
            or not transferable
            or not mismatch
            or maturity not in _MATURITY
            or not _VERDICT.match(verdict)
        ):
            continue
        # Internet citations must be secure direct links. Repo-relative paths
        # are allowed for local precedents found in the checked-out workspace.
        if ("://" in source and not _HTTP_SOURCE.match(source)) or (
            "://" not in source and "/" not in source
        ):
            continue
        items.append(
            Precedent(
                name,
                source,
                maturity,
                mechanism,
                transferable,
                mismatch,
                verdict,
            )
        )

    card = PrecedentCard(
        precedents=tuple(items),
        recommended_pattern=_one_line(payload.get("recommended_pattern"), 500),
        admission_probe=_one_line(payload.get("admission_probe"), 500),
        reject_if=_one_line(payload.get("reject_if"), 320),
    )
    if card.precedents and (
        not card.recommended_pattern or not card.admission_probe or not card.reject_if
    ):
        raise ValueError("precedent card is missing synthesized decision fields")
    return card


def format_precedent_card(card: PrecedentCard, *, max_chars: int = 2400) -> str:
    """Render a compact prompt section without raw search transcripts."""
    if not card.precedents and not card.recommended_pattern:
        return ""
    lines = ["## Precedent card (one-shot research; treat as design evidence)"]
    for index, item in enumerate(card.precedents, 1):
        lines.append(
            f"{index}. {item.name} [{item.maturity}] — {item.source}\n"
            f"   mechanism: {item.mechanism}\n"
            f"   transfer: {item.transferable or 'none identified'}\n"
            f"   mismatch: {item.mismatch or 'none identified'}\n"
            f"   verdict: {item.verdict}"
        )
    if card.recommended_pattern:
        lines.append(f"Recommended pattern: {card.recommended_pattern}")
    if card.admission_probe:
        lines.append(f"Admission probe: {card.admission_probe}")
    if card.reject_if:
        lines.append(f"Reject if: {card.reject_if}")
    return limit_text("\n".join(lines), label="precedent card", max_chars=max_chars)


def build_precedent_prompt(
    *,
    program_md: str,
    gpu_target: str,
    workspace: str,
    kernel_path: str = "",
    max_sources: int = 3,
    web_search: bool = True,
) -> str:
    """Create the bounded, read-only scout task."""
    program = limit_text(program_md, label="program", max_chars=6000)
    target = str(Path(kernel_path).resolve()) if kernel_path else "(repository-level task)"
    source_policy = (
        "After local search, use live web search for authoritative upstream source, "
        "official documentation, or the original paper."
        if web_search
        else "Use only checked-out source and the local knowledge base; web search is disabled."
    )
    return f"""\
You are KernelForge's read-only precedent scout for {gpu_target}.

Before implementation, find prior kernels or scheduling mechanisms that solve
the same structural bottleneck. Search the local workspace first (including
reference implementations and experiment retrospectives). {source_policy}

Rules:
- Do not edit files, build, test, benchmark, profile, run Docker, or launch jobs.
- Prefer primary evidence: upstream source, official docs, and original papers.
- Find at most {max(0, max_sources)} high-signal precedents; omit generic analogies
  and unverified search-result snippets.
- Classify maturity as production-default, production-optional, experimental,
  paper-only, or local-prototype. A link list without this analysis is invalid.
- Explain what transfers, what is hardware-specific, give an explicit
  adapt/probe/reject verdict, and name the cheapest admission
  probe that can reject the idea before a full rewrite.
- Keep every field concise. Return exactly one fenced JSON block and no prose:

```json
{{"precedents":[{{"name":"...","source":"https://... or repo/path",\
"maturity":"production-default|production-optional|experimental|paper-only|local-prototype",\
"mechanism":"...","transferable":"...","mismatch":"...",\
"verdict":"adapt|probe|reject: ..."}}],\
"recommended_pattern":"...","admission_probe":"...","reject_if":"..."}}
```

Workspace: {workspace}
Target kernel: {target}

## Task contract and current evidence
{program}
"""


def _cache_key(program_md: str, gpu_target: str, kernel_path: str) -> str:
    identity = json.dumps(
        {
            "version": _CACHE_VERSION,
            "gpu": gpu_target,
            "kernel": str(Path(kernel_path).resolve()) if kernel_path else "",
            "program": program_md,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(identity.encode()).hexdigest()[:24]


def task_kernel_path(task: dict[str, Any], workspace: str) -> str:
    """Best-effort extraction of the primary kernel path from a task mapping."""
    paths = task.get("paths") if isinstance(task.get("paths"), dict) else {}
    candidates = (
        paths.get("kernel"),
        task.get("kernel_file"),
        task.get("kernel_path"),
        task.get("target_file"),
    )
    for candidate in candidates:
        if not isinstance(candidate, str) or not candidate.strip():
            continue
        expanded = os.path.expandvars(os.path.expanduser(candidate.strip()))
        path = Path(expanded)
        if not path.is_absolute():
            path = Path(workspace) / path
        return str(path)
    return ""


def _cache_path(config: Config, program_md: str, kernel_path: str) -> Path:
    key = _cache_key(program_md, config.gpu_target, kernel_path)
    return Path(config.experiments_dir) / "precedents" / f"{key}.json"


def _load_cached(path: Path, ttl_hours: int, max_sources: int) -> PrecedentCard | None:
    try:
        if ttl_hours > 0 and time.time() - path.stat().st_mtime > ttl_hours * 3600:
            return None
        payload = json.loads(path.read_text())
        return parse_precedent_card(json.dumps(payload), max_sources=max_sources)
    except (OSError, TypeError, ValueError):
        return None


def _save_cached(path: Path, card: PrecedentCard) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(card.to_dict(), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


async def _run_codex_scout(
    config: Config,
    prompt: str,
    workspace: str,
    usage: UsageAccumulator | None,
) -> str:
    from kernel_agents.orchestrator.codex import run_codex_exec

    result = await run_codex_exec(
        prompt,
        cwd=workspace,
        model=config.codex_model,
        cli_path=config.codex_cli,
        timeout_sec=config.precedent_timeout_sec,
        sandbox="read-only",
        restrict_tmp=True,
        web_search=config.precedent_web_search,
        usage=usage,
        usage_label="precedent_scout",
    )
    return result.final_text


async def _run_claude_scout(
    config: Config,
    prompt: str,
    workspace: str,
    usage: UsageAccumulator | None,
) -> str:
    from claude_agent_sdk import ClaudeAgentOptions, query

    from kernel_agents.orchestrator.agent import _resolve_claude_cli
    from kernel_agents.orchestrator.errors import error_for

    fields = getattr(ClaudeAgentOptions, "__dataclass_fields__", None)
    extras: dict[str, Any] = {}
    if fields is None or "effort" in fields:
        extras["effort"] = "low" if config.lean_mode else "medium"
    else:
        extras["thinking"] = {"type": "enabled", "budget_tokens": 1000}
    if (
        config.lean_mode
        and config.lean_isolate_settings
        and (fields is None or "setting_sources" in fields)
    ):
        extras["setting_sources"] = []

    tools = ["Read", "Grep", "Glob"]
    if config.precedent_web_search:
        tools.extend(["WebSearch", "WebFetch"])
    options = ClaudeAgentOptions(
        model=config.model,
        cwd=workspace,
        allowed_tools=tools,
        max_turns=12,
        permission_mode="default",
        cli_path=_resolve_claude_cli(),
        **extras,
    )

    async def collect() -> str:
        output = ""
        async for message in query(prompt=prompt, options=options):
            if usage is not None:
                usage.add_from_message(message)
            if getattr(message, "is_error", False):
                error = error_for(
                    True,
                    getattr(message, "subtype", None),
                    getattr(message, "result", None),
                )
                if error is not None:
                    raise error
            if hasattr(message, "content"):
                for block in message.content:
                    if hasattr(block, "text"):
                        output += block.text
        return output

    return await asyncio.wait_for(collect(), timeout=config.precedent_timeout_sec)


async def research_precedents(
    config: Config,
    *,
    program_md: str,
    workspace: str,
    kernel_path: str = "",
    usage: UsageAccumulator | None = None,
    runner: Callable[[str], Awaitable[str]] | None = None,
) -> str:
    """Return cached or freshly researched precedent context.

    Failures are intentionally non-fatal: a network/provider outage must not
    prevent deterministic kernel validation from proceeding.
    """
    if not config.precedent_search or not program_md.strip():
        return ""

    max_sources = max(0, min(config.precedent_max_sources, 5))
    path = _cache_path(config, program_md, kernel_path)
    cached = _load_cached(path, config.precedent_cache_ttl_hours, max_sources)
    if cached is not None:
        print(f"  [precedents] cache hit: {path.name}")
        return format_precedent_card(cached, max_chars=max(256, config.precedent_max_chars))

    if not config.precedent_refresh and runner is None:
        print(f"  [precedents] cache miss: {path.name}; refresh not requested")
        return ""

    prompt = build_precedent_prompt(
        program_md=program_md,
        gpu_target=config.gpu_target,
        workspace=workspace,
        kernel_path=kernel_path,
        max_sources=max_sources,
        web_search=config.precedent_web_search,
    )
    print("  [precedents] local/upstream scout started")
    try:
        if runner is not None:
            output = await runner(prompt)
        elif config.provider == "codex":
            output = await _run_codex_scout(config, prompt, workspace, usage)
        else:
            output = await _run_claude_scout(config, prompt, workspace, usage)
        card = parse_precedent_card(output, max_sources=max_sources)
        _save_cached(path, card)
        print(f"  [precedents] cached {len(card.precedents)} source(s): {path.name}")
        return format_precedent_card(card, max_chars=max(256, config.precedent_max_chars))
    except Exception as exc:  # noqa: BLE001 - research is advisory, validation is not
        print(
            f"  [precedents] scout skipped after {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return ""


__all__ = [
    "Precedent",
    "PrecedentCard",
    "build_precedent_prompt",
    "format_precedent_card",
    "parse_precedent_card",
    "research_precedents",
    "task_kernel_path",
]
