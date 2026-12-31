# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Dashboard — live monitoring of kernel-agents operations.

Displays a continuously-updating status view of:
  1. Latest benchmark results (from result files)
  2. Experiment progress (phases, iterations, gates)
  3. Agent coordination (messages, artifacts, locks)
  4. Tuning DB stats (entries, golden configs, rules)
  5. Recent log tail (last N lines from active jobs)

Usage:
    kernel-agents monitor --workspace /path/to/workspace
    kernel-agents monitor --workspace /path/to/workspace --watch  # auto-refresh
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path


class Dashboard:
    """Real-time monitoring dashboard for kernel-agents."""

    def __init__(self, workspace: str | Path, kernel_agents_dir: str | Path | None = None):
        self.workspace = Path(workspace)
        self.results_dir = self.workspace / "results"
        self.jobs_dir = self.workspace / "jobs"
        self.ka_dir = Path(kernel_agents_dir) if kernel_agents_dir else None

    def render(self) -> str:
        """Render the full dashboard as a string."""
        sections = []
        sections.append(self._header())
        sections.append(self._budget_status())
        sections.append(self._latest_results())
        sections.append(self._active_job_tail())
        sections.append(self._tuning_db_stats())
        sections.append(self._coordination_status())
        sections.append(self._footer())
        return "\n".join(sections)

    def _header(self) -> str:
        now = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")
        return (
            f"{'=' * 72}\n"
            f"  KERNEL-AGENTS MONITOR  |  {now}\n"
            f"  Workspace: {self.workspace}\n"
            f"{'=' * 72}"
        )

    def _budget_status(self) -> str:
        """Show token consumption and time budget."""
        lines = ["\n## Budget"]
        budget_file = self.workspace / "budget.json"
        if not budget_file.exists():
            lines.append("  No budget tracking active")
            return "\n".join(lines)

        try:
            b = json.loads(budget_file.read_text())
            tokens_used = b.get("tokens_used", 0)
            max_tokens = b.get("max_tokens", 500000)
            start_time = b.get("start_time", 0)
            max_hours = b.get("max_hours", 8)
            retries = b.get("retries_total", 0)
            max_retries = b.get("max_retries_total", 10)

            # Calculate elapsed
            elapsed_h = (time.time() - start_time) / 3600 if start_time > 0 else 0
            remaining_h = max(0, max_hours - elapsed_h)

            # Token bar
            token_pct = min(100, int(tokens_used / max(max_tokens, 1) * 100))
            token_bar = "#" * (token_pct // 5) + "." * (20 - token_pct // 5)

            # Time bar
            time_pct = min(100, int(elapsed_h / max(max_hours, 0.01) * 100))
            time_bar = "#" * (time_pct // 5) + "." * (20 - time_pct // 5)

            lines.append(f"  Tokens:  [{token_bar}] {tokens_used:>8,} / {max_tokens:,}")
            lines.append(f"  Time:    [{time_bar}] {elapsed_h:>5.1f}h / {max_hours}h  (remaining: {remaining_h:.1f}h)")
            lines.append(f"  Retries: {retries} / {max_retries}")

            # Force stop check
            stop_file = self.workspace / ".stop"
            if stop_file.exists():
                lines.append(f"  *** FORCE STOP ACTIVE *** (rm {stop_file} to resume)")
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as e:
            lines.append(f"  (parse error: {e})")

        return "\n".join(lines)

    def _latest_results(self) -> str:
        """Show latest benchmark results from CSV files."""
        lines = ["\n## Latest Results"]

        if not self.results_dir.exists():
            lines.append("  No results directory")
            return "\n".join(lines)

        csv_files = sorted(self.results_dir.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not csv_files:
            lines.append("  No CSV results yet")
            return "\n".join(lines)

        lines.append(f"  {'File':<45} {'TFLOPS':>10} {'wall_ms':>10}")
        lines.append(f"  {'-'*45} {'-'*10} {'-'*10}")

        for csv_file in csv_files[:10]:
            try:
                import csv
                with open(csv_file) as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        tflops = "—"
                        wall_ms = "—"
                        for key, val in row.items():
                            if "throughput" in key.lower() and "sparse" not in key.lower():
                                try:
                                    tflops = f"{float(val):.1f}"
                                except ValueError:
                                    pass
                            if "time" in key.lower():
                                try:
                                    wall_ms = f"{float(val):.3f}"
                                except ValueError:
                                    pass
                        lines.append(f"  {csv_file.name:<45} {tflops:>10} {wall_ms:>10}")
            except (OSError, csv.Error, UnicodeError):
                lines.append(f"  {csv_file.name:<45} (parse error)")

        return "\n".join(lines)

    def _active_job_tail(self) -> str:
        """Show last lines from the most recent job output."""
        lines = ["\n## Active Job Output (last 15 lines)"]

        if not self.results_dir.exists():
            lines.append("  No results directory")
            return "\n".join(lines)

        out_files = sorted(self.results_dir.glob("*.out"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not out_files:
            lines.append("  No job output files")
            return "\n".join(lines)

        latest = out_files[0]
        lines.append(f"  File: {latest.name}")
        lines.append(f"  Size: {latest.stat().st_size} bytes")
        modified = datetime.fromtimestamp(
            latest.stat().st_mtime,
            timezone.utc,
        ).astimezone()
        lines.append(f"  Modified: {modified.strftime('%H:%M:%S')}")
        lines.append("")

        try:
            content = latest.read_text()
            tail = content.strip().splitlines()[-15:]
            for line in tail:
                lines.append(f"  | {line[:100]}")
        except OSError as e:
            lines.append(f"  (read error: {e})")

        return "\n".join(lines)

    def _tuning_db_stats(self) -> str:
        """Show tuning database statistics."""
        lines = ["\n## Tuning DB"]

        if self.ka_dir is None:
            lines.append("  (kernel-agents dir not set)")
            return "\n".join(lines)

        db_dir = self.ka_dir / "knowledge_base" / "tuning_db"
        if not db_dir.exists():
            lines.append("  No tuning data yet")
            return "\n".join(lines)

        # Count entries
        entries_file = db_dir / "tuning_entries.jsonl"
        n_entries = 0
        if entries_file.exists():
            with entries_file.open() as entries:
                n_entries = sum(1 for _ in entries)

        golden_file = db_dir / "golden_configs.json"
        n_golden = 0
        if golden_file.exists():
            try:
                n_golden = len(json.loads(golden_file.read_text()))
            except (OSError, json.JSONDecodeError, TypeError):
                n_golden = 0

        rules_file = db_dir / "transfer_rules.json"
        n_rules = 0
        if rules_file.exists():
            try:
                n_rules = len(json.loads(rules_file.read_text()))
            except (OSError, json.JSONDecodeError, TypeError):
                n_rules = 0

        lines.append(f"  Entries: {n_entries}  |  Golden configs: {n_golden}  |  Transfer rules: {n_rules}")
        return "\n".join(lines)

    def _coordination_status(self) -> str:
        """Show inter-agent coordination state."""
        lines = ["\n## Agent Coordination"]

        # Must match orchestrator/agent.py's FellowCoordinator path so the
        # dashboard reads the same files the orchestrator writes.
        coord_dir = self.workspace / ".kernel-agents" / "coordination"
        if not coord_dir.exists():
            lines.append("  No coordination data")
            return "\n".join(lines)

        board = coord_dir / "message_board.json"
        if board.exists():
            try:
                msgs = json.loads(board.read_text())
                lines.append(f"  Messages: {len(msgs)}")
                for msg in msgs[-3:]:
                    lines.append(f"    [{msg.get('type', '?')}] {msg.get('sender', '?')}: {str(msg.get('data', {}))[:60]}")
            except (OSError, json.JSONDecodeError, TypeError):
                lines.append("  Messages: unavailable")

        artifacts = coord_dir / "artifacts.json"
        if artifacts.exists():
            try:
                arts = json.loads(artifacts.read_text())
                lines.append(f"  Artifacts: {len(arts)}")
            except (OSError, json.JSONDecodeError, TypeError):
                lines.append("  Artifacts: unavailable")

        locks = coord_dir / "file_locks.json"
        if locks.exists():
            try:
                lks = json.loads(locks.read_text())
                active = {f: l for f, l in lks.items() if time.time() - l.get("timestamp", 0) < 3600}
                if active:
                    lines.append(f"  Active locks: {len(active)}")
                    for f, l in active.items():
                        lines.append(f"    {f} — locked by {l.get('fellow', '?')}")
            except (OSError, json.JSONDecodeError, TypeError):
                lines.append("  Active locks: unavailable")

        if len(lines) == 1:
            lines.append("  No active coordination")

        return "\n".join(lines)

    def _footer(self) -> str:
        return (
            f"\n{'=' * 72}\n"
            f"  Refresh: kernel-agents monitor --workspace {self.workspace}\n"
            f"  Watch:   kernel-agents monitor --workspace {self.workspace} --watch\n"
            f"{'=' * 72}"
        )
