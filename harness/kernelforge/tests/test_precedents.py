# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for one-shot precedent research and compact prompt injection."""

from __future__ import annotations

import asyncio
import json

from kernel_agents.config import Config
from kernel_agents.orchestrator.precedents import (
    build_precedent_prompt,
    format_precedent_card,
    parse_precedent_card,
    research_precedents,
    task_kernel_path,
)


def _response(name: str = "Stream-K") -> str:
    return (
        "```json\n"
        + json.dumps(
            {
                "precedents": [
                    {
                        "name": name,
                        "source": "https://github.com/NVIDIA/cutlass/blob/main/scheduler.hpp",
                        "maturity": "production-optional",
                        "mechanism": "Persistent producers and deterministic reduction units share one grid.",
                        "transferable": "Keep producer coverage while distributing the reducer.",
                        "mismatch": "CUDA semaphore semantics do not transfer directly to AMD GWS.",
                        "verdict": "probe: measure release plus rendezvous before porting",
                    }
                ],
                "recommended_pattern": "Combine the existing producer with a distributed reducer.",
                "admission_probe": "Use changing payloads and graph replay, then measure synchronization cost.",
                "reject_if": "Synchronization exceeds the remaining roofline budget.",
            }
        )
        + "\n```"
    )


def test_parse_requires_analysis_not_a_link_list():
    raw = (
        "```json\n"
        + json.dumps(
            {
                "precedents": [
                    {
                        "name": "A link",
                        "source": "https://example.com/source",
                        "mechanism": "split-k",
                    }
                ],
                "recommended_pattern": "",
                "admission_probe": "",
                "reject_if": "",
            }
        )
        + "\n```"
    )

    card = parse_precedent_card(raw)

    assert card.precedents == ()
    assert format_precedent_card(card) == ""


def test_parse_rejects_card_without_synthesized_decision():
    payload = json.loads(_response().removeprefix("```json\n").removesuffix("\n```"))
    payload["admission_probe"] = ""

    try:
        parse_precedent_card(json.dumps(payload))
    except ValueError as exc:
        assert "synthesized decision fields" in str(exc)
    else:
        raise AssertionError("incomplete synthesis must not reach the main prompt")


def test_parse_and_format_compact_analysis():
    card = parse_precedent_card(_response())
    rendered = format_precedent_card(card)

    assert len(card.precedents) == 1
    assert "production-optional" in rendered
    assert "mechanism:" in rendered
    assert "mismatch:" in rendered
    assert "verdict: probe:" in rendered
    assert "Admission probe:" in rendered
    assert "raw search" not in rendered.lower()


def test_scout_is_cached_across_restarts(tmp_path):
    calls = []

    async def runner(prompt: str) -> str:
        calls.append(prompt)
        return _response()

    config = Config(
        provider="codex",
        precedent_search=True,
        experiments_dir=tmp_path,
        gpu_target="gfx950",
    )
    kwargs = {
        "program_md": "Operation: sparse decode\nRoofline gap: 1.2 us",
        "workspace": str(tmp_path),
        "kernel_path": str(tmp_path / "decode.py"),
        "runner": runner,
    }

    first = asyncio.run(research_precedents(config, **kwargs))
    second = asyncio.run(research_precedents(config, **kwargs))

    assert first == second
    assert len(calls) == 1
    assert list((tmp_path / "precedents").glob("*.json"))


def test_raw_research_transcript_is_not_injected_or_cached(tmp_path):
    secret_raw_text = "RAW_SEARCH_SNIPPET_MUST_NOT_ENTER_PROMPT"

    async def runner(_prompt: str) -> str:
        return f"{secret_raw_text}\n{_response()}\n{secret_raw_text}"

    config = Config(
        provider="codex",
        precedent_search=True,
        experiments_dir=tmp_path,
        gpu_target="gfx950",
    )
    rendered = asyncio.run(
        research_precedents(
            config,
            program_md="sparse decode",
            workspace=str(tmp_path),
            runner=runner,
        )
    )

    assert secret_raw_text not in rendered
    cached = next((tmp_path / "precedents").glob("*.json")).read_text()
    assert secret_raw_text not in cached
    assert "recommended_pattern" in cached


def test_prompt_makes_synthesis_and_source_policy_explicit(tmp_path):
    prompt = build_precedent_prompt(
        program_md="decode task",
        gpu_target="gfx950",
        workspace=str(tmp_path),
        max_sources=3,
        web_search=True,
    )

    assert "Search the local workspace first" in prompt
    assert "authoritative upstream source" in prompt
    assert "unverified search-result snippets" in prompt
    assert "adapt/probe/reject verdict" in prompt
    assert "Return exactly one fenced JSON block" in prompt


def test_task_kernel_path_prefers_explicit_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("REFERENCE_ROOT", str(tmp_path / "source"))
    task = {
        "paths": {"kernel": "$REFERENCE_ROOT/kernels/decode.py"},
        "kernel_file": "ignored.py",
    }

    assert task_kernel_path(task, str(tmp_path)) == str(
        tmp_path / "source" / "kernels" / "decode.py"
    )


def test_runtime_config_enables_precedent_search_by_default(monkeypatch):
    monkeypatch.delenv("KERNEL_AGENTS_PRECEDENT_SEARCH", raising=False)
    config = Config.from_env(precedent_web_search=False)
    assert config.precedent_search is True
    assert config.precedent_refresh is False
