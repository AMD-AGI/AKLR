# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Agent status tracking — shows what each agent is doing in real-time.

Each agent writes its status to a shared JSON file. The dashboard reads it.

Status file format (workspace/agent_status.json):
{
  "agents": {
    "orchestrator": {"state": "running", "stage": "sweep", "started": "...", "last_action": "..."},
    "triton-fellow": {"state": "working", "iteration": 3, "last_action": "benchmarking PRE_LOAD_V=true"},
    "reviewer": {"state": "idle"},
    "architect": {"state": "idle"}
  }
}
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from kernel_agents.monitor.decision_timeline import DecisionTimeline


def _events_to_stdout() -> bool:
    return os.environ.get("KA_EVENTS_STDOUT", "1") != "0"


class AgentLog:
    """Per-agent log file for detailed work history."""

    def __init__(self, workspace: str | Path, agent_name: str):
        self.workspace = Path(workspace)
        self.log_dir = self.workspace / "agent_logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.log_dir / f"{agent_name}.log"
        self.agent_name = agent_name

    def append(self, message: str, *, record_decision: bool = True) -> None:
        ts = datetime.now(timezone.utc).astimezone().strftime("%H:%M:%S")
        with open(self.log_path, "a") as f:
            f.write(f"[{ts}] {message}\n")
        if _events_to_stdout():
            sys.stdout.write(f"[KA {ts}][{self.agent_name}] {message}\n")
            sys.stdout.flush()
        if record_decision:
            DecisionTimeline(self.workspace).record(
                "agent_output", actor=self.agent_name, decision="REPORT",
                reason=(message.strip().splitlines() or ["agent output"])[0][:280],
                content={"output": message},
            )

    def read(self, tail: int = 100) -> str:
        if not self.log_path.exists():
            return ""
        lines = self.log_path.read_text().splitlines()
        return "\n".join(lines[-tail:])


class AgentStatus:
    """Track and display agent status for the dashboard."""

    def __init__(self, workspace: str | Path):
        self.workspace = Path(workspace)
        self.status_file = self.workspace / "agent_status.json"
        self.decisions = DecisionTimeline(self.workspace)

    def _load(self) -> dict:
        if self.status_file.exists():
            try:
                return json.loads(self.status_file.read_text())
            except (OSError, json.JSONDecodeError, TypeError):
                return {"agents": {}}
        return {"agents": {}}

    def _save(self, data: dict) -> None:
        self.status_file.write_text(json.dumps(data, indent=2, default=str))

    def update_agent(
        self,
        agent_name: str,
        state: str,
        last_action: str = "",
        iteration: int | None = None,
        extra: dict | None = None,
    ) -> None:
        """Update an agent's status and append to per-agent log."""
        data = self._load()
        entry = {
            "state": state,
            "last_action": last_action,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        if iteration is not None:
            entry["iteration"] = iteration
        if extra:
            entry.update(extra)
        data.setdefault("agents", {})[agent_name] = entry
        self._save(data)

        self.decisions.record(
            "agent_status", actor=agent_name, decision=state.upper(),
            reason=last_action, stage=str((extra or {}).get("stage") or ""),
            status=state,
            evidence={"iteration": iteration, **(extra or {})},
        )

        # Write to per-agent log
        log = AgentLog(self.workspace, agent_name)
        iter_str = f" [iter {iteration}]" if iteration is not None else ""
        log.append(f"[{state.upper()}]{iter_str} {last_action}", record_decision=False)

    def stop_agent(self, agent_name: str) -> None:
        """Mark an agent as stopped."""
        self.update_agent(agent_name, state="stopped", last_action="finished")

    def get_all(self) -> dict:
        """Get full status for dashboard rendering."""
        return self._load()

    def render_html(self) -> str:
        """Render agent status as HTML for the web dashboard."""
        data = self._load()
        agents = data.get("agents", {})

        if not agents:
            return "<p>No agents active. Run: <code>kernel-agents run &lt;task.yaml&gt;</code></p>"

        # Agent status table
        html = '<table><tr><th>Agent</th><th>State</th><th>Action</th><th>Updated</th></tr>'
        state_colors = {
            "running": "#00b894",
            "working": "#0984e3",
            "waiting": "#fdcb6e",
            "idle": "#636e72",
            "stopped": "#d63031",
            "error": "#e17055",
        }
        for name, info in sorted(agents.items()):
            state = info.get("state", "?")
            color = state_colors.get(state, "#636e72")
            action = info.get("last_action", "—")[:60]
            updated = info.get("updated_at", "?")
            if updated and len(updated) > 19:
                updated = updated[11:19]  # just HH:MM:SS
            iteration = info.get("iteration")
            iter_badge = f' <span style="background:#0f3460;padding:2px 6px;border-radius:3px;font-size:11px;">iter {iteration}</span>' if iteration is not None else ""
            # Check if agent has a log file
            log_exists = (self.workspace / "agent_logs" / f"{name}.log").exists()
            log_btn = (
                f'<a href="/agent/{name}" style="background:#0f3460;color:#74b9ff;'
                f'padding:3px 8px;border-radius:4px;text-decoration:none;font-size:11px"'
                f'>View Log</a>'
            ) if log_exists else ''

            # Progress bar (if progress field exists)
            progress = info.get("progress")
            progress_html = ""
            if progress is not None:
                pct = min(100, max(0, int(progress)))
                bar_color = "#00b894" if pct >= 100 else "#0984e3"
                progress_html = (
                    f'<div style="background:#0f3460;border-radius:3px;height:14px;width:120px;display:inline-block;vertical-align:middle;margin-left:8px">'
                    f'<div style="background:{bar_color};height:100%;width:{pct}%;border-radius:3px"></div>'
                    f'</div>'
                    f'<span style="font-size:11px;margin-left:4px">{pct}%</span>'
                )

            html += (
                f'<tr>'
                f'<td><strong>{name}</strong>{iter_badge} {log_btn}</td>'
                f'<td><span style="color:{color};font-weight:bold">{state.upper()}</span>{progress_html}</td>'
                f'<td>{action}</td>'
                f'<td class="timestamp">{updated}</td>'
                f'</tr>'
            )
        html += '</table>'
        return html
