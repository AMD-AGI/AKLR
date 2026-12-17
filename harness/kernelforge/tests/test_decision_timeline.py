# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for the compact decision timeline."""

from __future__ import annotations

import json

from click.testing import CliRunner

from kernel_agents.cli import main
from kernel_agents.monitor.agent_status import AgentLog, AgentStatus
from kernel_agents.monitor.decision_timeline import DecisionTimeline


def test_records_metadata_without_agent_content_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv("KERNEL_AGENTS_DECISION_CONTENT", raising=False)
    timeline = DecisionTimeline(tmp_path)

    event = timeline.record(
        "iteration",
        actor="codex",
        decision="KEEP",
        reason="更快 with api_key=secret-value",
        evidence={"wall_ms": 1.2},
        content={"response": "private source"},
    )

    assert event is not None
    assert event["content"] == {}
    events, offset = timeline.read()
    assert offset == timeline.path.stat().st_size
    assert events[0]["decision"] == "KEEP"
    assert events[0]["reason"].startswith("更快")
    assert "secret-value" not in events[0]["reason"]
    assert not timeline.content_dir.exists()


def test_content_capture_is_explicit_redacted_and_loadable(tmp_path):
    timeline = DecisionTimeline(tmp_path, capture_content=True)
    event = timeline.record(
        "agent_call",
        actor="codex",
        decision="RETURN",
        content={"response": "Authorization: Bearer top-secret\nanswer"},
    )

    assert event is not None
    assert event["content"]["response"]["sha256"]
    body = timeline.load_content(event)["response"]
    assert "top-secret" not in body
    assert "answer" in body


def test_incremental_read_skips_complete_corruption_and_recovers_partial_tail(tmp_path):
    timeline = DecisionTimeline(tmp_path)
    first = timeline.record("stage", actor="campaign", decision="START")
    events, offset = timeline.read()
    assert [event["id"] for event in events] == [first["id"]]

    with timeline.path.open("a") as stream:
        stream.write('{"partial":')
    events, unchanged = timeline.read(offset)
    assert events == [] and unchanged == offset

    second = timeline.record("stage", actor="campaign", decision="COMPLETE")
    events, final_offset = timeline.read(offset)
    assert [event["id"] for event in events] == [second["id"]]
    assert final_offset == timeline.path.stat().st_size


def test_decisions_cli_reads_reason_evidence_and_opt_in_content(tmp_path):
    timeline = DecisionTimeline(tmp_path, capture_content=True)
    timeline.record(
        "iteration",
        actor="optimizer",
        decision="REVERT",
        reason="no speedup",
        evidence={"wall_ms": 3.4},
        content={"agent_rationale": "try another tile"},
    )

    runner = CliRunner()
    result = runner.invoke(main, ["decisions", str(tmp_path)])
    assert result.exit_code == 0
    assert "REVERT — no speedup" in result.output
    assert '"wall_ms": 3.4' in result.output
    assert "try another tile" not in result.output

    expanded = runner.invoke(main, ["decisions", str(tmp_path), "--include-content"])
    assert expanded.exit_code == 0
    assert "try another tile" in expanded.output


def test_timeline_is_jsonl(tmp_path):
    timeline = DecisionTimeline(tmp_path)
    timeline.record("stage", actor="campaign", decision="START")
    raw = timeline.path.read_text().splitlines()
    assert len(raw) == 1
    assert json.loads(raw[0])["kind"] == "stage"


def test_run_mode_status_and_reports_feed_timeline(tmp_path):
    status = AgentStatus(tmp_path)
    status.update_agent(
        "architect", "working", "checking the roofline", extra={"stage": "team-plan"}
    )
    AgentLog(tmp_path, "architect").append("Use a narrower tile because occupancy is low")

    events, _ = DecisionTimeline(tmp_path).read()
    assert [(event["kind"], event["decision"]) for event in events] == [
        ("agent_status", "WORKING"),
        ("agent_output", "REPORT"),
    ]
    assert events[0]["reason"] == "checking the roofline"
