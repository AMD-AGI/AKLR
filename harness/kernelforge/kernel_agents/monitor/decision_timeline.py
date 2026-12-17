# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Small, durable ledger for observable KernelForge decisions."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TIMELINE_FILE = "decision_timeline.jsonl"
CONTENT_DIR = "decision_content"
CONTENT_ENV = "KERNEL_AGENTS_DECISION_CONTENT"

_SECRETS = (
    (re.compile(r"(?i)(authorization\s*:\s*bearer\s+)[^\s]+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)\b(sk-[A-Za-z0-9_-]{12,})\b"), "[REDACTED_API_KEY]"),
    (
        re.compile(r"(?i)\b(api[_-]?key|access[_-]?token|password)(\s*[:=]\s*)[^\s,;]+"),
        r"\1\2[REDACTED]",
    ),
)


def _redact(value: Any) -> Any:
    if isinstance(value, str):
        for pattern, replacement in _SECRETS:
            value = pattern.sub(replacement, value)
        return value
    if isinstance(value, dict):
        return {str(key): _redact(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_redact(item) for item in value]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return _redact(str(value))


def _enabled(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


class DecisionTimeline:
    """Append decisions safely; large agent content is opt-in and stored separately."""

    def __init__(self, workspace: str | Path, *, capture_content: bool | None = None):
        self.workspace = Path(workspace).expanduser().resolve()
        self.path = self.workspace / TIMELINE_FILE
        self.content_dir = self.workspace / CONTENT_DIR
        self.capture_content = (
            _enabled(os.getenv(CONTENT_ENV)) if capture_content is None else capture_content
        )

    def record(
        self,
        kind: str,
        *,
        actor: str,
        decision: str,
        reason: str = "",
        stage: str = "",
        task: str = "",
        status: str = "",
        evidence: Any = None,
        content: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Append one event. Observability failures never stop optimization."""
        try:
            event_id = f"{time.time_ns()}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
            content_refs = self._store_content(event_id, content or {})
            event = {
                "id": event_id,
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "timestamp_ns": time.time_ns(),
                "kind": kind,
                "actor": actor,
                "stage": stage,
                "task": task,
                "decision": decision,
                "reason": _redact(reason),
                "status": status,
                "evidence": _redact(evidence or {}),
                "content": content_refs,
            }
            self.workspace.mkdir(parents=True, exist_ok=True)
            line = (json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
            with self.path.open("a+b") as stream:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
                stream.seek(0, os.SEEK_END)
                if stream.tell():
                    stream.seek(-1, os.SEEK_END)
                    if stream.read(1) != b"\n":
                        stream.write(b"\n")
                stream.seek(0, os.SEEK_END)
                stream.write(line)
                stream.flush()
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
            return event
        except (OSError, TypeError, ValueError):
            return None

    def _store_content(self, event_id: str, content: dict[str, Any]) -> dict[str, Any]:
        if not self.capture_content:
            return {}
        refs = {}
        for label, value in content.items():
            if value in (None, ""):
                continue
            body = _redact(value if isinstance(value, str) else json.dumps(value, default=str))
            digest = hashlib.sha256(body.encode()).hexdigest()
            safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", label).strip("._") or "content"
            self.content_dir.mkdir(parents=True, exist_ok=True)
            path = self.content_dir / f"{event_id}.{safe_label}.txt"
            path.write_text(body)
            refs[label] = {
                "path": str(path.relative_to(self.workspace)),
                "sha256": digest,
                "bytes": len(body.encode()),
            }
        return refs

    def read(self, offset: int = 0) -> tuple[list[dict[str, Any]], int]:
        """Read complete records after a byte offset, suitable for efficient follow."""
        if not self.path.exists():
            return [], 0
        events = []
        with self.path.open("rb") as stream:
            stream.seek(offset)
            while line := stream.readline():
                next_offset = stream.tell()
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    if not line.endswith(b"\n"):
                        break  # Leave a partial tail for the next poll.
                    offset = next_offset
                    continue
                if isinstance(event, dict):
                    events.append(event)
                offset = next_offset
        return events, offset

    def load_content(self, event: dict[str, Any]) -> dict[str, str]:
        loaded = {}
        for label, ref in (event.get("content") or {}).items():
            try:
                path = (self.workspace / ref["path"]).resolve()
                path.relative_to(self.workspace)
                loaded[label] = path.read_text(errors="replace")
            except (KeyError, OSError, ValueError):
                loaded[label] = "[content unavailable]"
        return loaded


__all__ = ["CONTENT_ENV", "TIMELINE_FILE", "DecisionTimeline"]
