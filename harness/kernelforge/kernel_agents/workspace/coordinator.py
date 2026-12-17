# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Inter-agent coordination — fellows communicate via shared state.

When HIP Fellow improves a kernel, the other fellows need to know.
When Triton Fellow creates a reference implementation, FlyDSL Fellow
can validate against it. This module provides the coordination layer.

Architecture:
  - Shared message board (JSON file) for async fellow-to-fellow communication
  - Artifact registry tracks compiled .so files and benchmark results
  - Dependency notifications alert downstream fellows of upstream changes
  - Conflict detection prevents two fellows from editing the same file
"""

from __future__ import annotations

import fcntl
import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class MessageType(str, Enum):
    """Types of inter-fellow messages."""

    # Artifacts
    ARTIFACT_READY = "artifact_ready"       # "I compiled a .so, here it is"
    BENCHMARK_RESULT = "benchmark_result"   # "I measured X ms on config Y"
    REFERENCE_READY = "reference_ready"     # "I have a reference impl for validation"

    # Coordination
    CHANGE_NOTIFY = "change_notify"         # "I changed files in backend X"
    GATE_MET = "gate_met"                   # "I hit the performance target"
    PLATEAUED = "plateaued"                 # "I'm stuck, try another approach"
    HANDOFF = "handoff"                     # "Passing this to another fellow"

    # Dependencies
    UPSTREAM_CHANGED = "upstream_changed"   # "Upstream backend changed, re-test"
    REBASE_NEEDED = "rebase_needed"         # "Base branch moved, rebase your worktree"

    # Conflict
    FILE_LOCK = "file_lock"                 # "I'm editing this file, don't touch"
    FILE_UNLOCK = "file_unlock"             # "Done editing, file is free"


@dataclass
class Message:
    """A message between fellow agents."""

    id: str
    type: MessageType
    sender: str                     # Fellow name (e.g., "triton-fellow")
    timestamp: float = field(default_factory=time.time)
    data: dict[str, Any] = field(default_factory=dict)
    recipients: list[str] = field(default_factory=list)  # Empty = broadcast
    read_by: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        d["type"] = self.type.value
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Message:
        d["type"] = MessageType(d["type"])
        return cls(**d)


@dataclass
class Artifact:
    """A build artifact shared between fellows."""

    path: str                       # Path to the artifact
    backend: str                    # Which backend produced it
    fellow: str                     # Which fellow built it
    artifact_type: str              # "so", "co", "benchmark", "reference"
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)  # SNR, wall_ms, config, etc.


class FellowCoordinator:
    """Coordinates communication between fellow agents.

    Each fellow checks for messages at the start of each iteration.
    Messages are persisted to a JSON file in the shared workspace.
    """

    def __init__(self, shared_dir: str | Path):
        self.shared_dir = Path(shared_dir)
        self.shared_dir.mkdir(parents=True, exist_ok=True)
        self._board_path = self.shared_dir / "message_board.json"
        self._artifacts_path = self.shared_dir / "artifacts.json"
        self._locks_path = self.shared_dir / "file_locks.json"
        # One flock-able sentinel that serializes all RMW ops across processes.
        # The JSON files themselves are written via atomic rename, so even
        # without this lock readers never see partial JSON; the lock prevents
        # lost updates from interleaved load-mutate-save.
        self._lockfile = self.shared_dir / ".coord.lock"
        self._lockfile.touch(exist_ok=True)

    @contextmanager
    def _locked(self) -> Iterator[None]:
        """Serialize coordinator RMW across processes via fcntl.flock.

        Single coarse lock — coord ops are low-throughput and the existing
        per-method critical sections all touch overlapping files (post()
        bumps the message board, register_artifact() touches both
        artifacts and board, lock_file() touches both locks and board).
        Per-file locks would just add deadlock risk for no measurable win.
        """
        with open(self._lockfile, "r+") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def _atomic_write_json(path: Path, data: Any) -> None:
        """Write JSON atomically: tmp file -> fsync -> rename.

        POSIX rename is atomic so concurrent readers see either the old
        complete file or the new complete file, never a partial write.
        """
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=2))
        tmp.replace(path)

    # ─── Message Board ───

    def _load_board(self) -> list[dict]:
        if self._board_path.exists():
            return json.loads(self._board_path.read_text())
        return []

    def _save_board(self, messages: list[dict]) -> None:
        self._atomic_write_json(self._board_path, messages)

    def _post_unlocked(
        self,
        msg_type: MessageType,
        sender: str,
        data: dict | None = None,
        recipients: list[str] | None = None,
    ) -> Message:
        """post() implementation assuming caller already holds the flock.

        Exists so the other RMW methods (register_artifact, lock_file,
        unlock_file) can post a notification while inside their own
        critical section — fcntl.flock is not reentrant across opens,
        so a public post() inside another locked block would deadlock.
        """
        msg = Message(
            id=f"{sender}-{int(time.time()*1000)}",
            type=msg_type,
            sender=sender,
            data=data or {},
            recipients=recipients or [],
        )
        board = self._load_board()
        board.append(msg.to_dict())
        if len(board) > 200:
            board = board[-200:]
        self._save_board(board)
        return msg

    def post(
        self,
        msg_type: MessageType,
        sender: str,
        data: dict | None = None,
        recipients: list[str] | None = None,
    ) -> Message:
        """Post a message to the board."""
        with self._locked():
            return self._post_unlocked(msg_type, sender, data, recipients)

    def get_messages(
        self,
        for_fellow: str,
        unread_only: bool = True,
        msg_types: list[MessageType] | None = None,
    ) -> list[Message]:
        """Get messages relevant to a fellow.

        Returns messages that are:
          - Broadcast (no specific recipients), OR
          - Addressed to this fellow
          - Optionally filtered by type and read status
        """
        with self._locked():
            board = self._load_board()
            result = []
            updated = False

            for d in board:
                msg = Message.from_dict(d)
                # Skip if not relevant to this fellow
                if msg.recipients and for_fellow not in msg.recipients:
                    continue
                # Skip self-messages
                if msg.sender == for_fellow:
                    continue
                # Filter by type
                if msg_types and msg.type not in msg_types:
                    continue
                # Filter by read status
                if unread_only and for_fellow in msg.read_by:
                    continue

                result.append(msg)

                # Mark as read
                if for_fellow not in msg.read_by:
                    d["read_by"] = d.get("read_by", []) + [for_fellow]
                    updated = True

            if updated:
                self._save_board(board)

        return result

    def notify_change(
        self,
        sender: str,
        changed_files: list[str],
        backend: str,
        description: str = "",
    ) -> None:
        """Notify downstream fellows that upstream files changed."""
        self.post(
            MessageType.CHANGE_NOTIFY,
            sender=sender,
            data={
                "backend": backend,
                "changed_files": changed_files,
                "description": description,
            },
        )

    def notify_upstream_changed(
        self,
        sender: str,
        upstream_backend: str,
        downstream_backends: list[str],
        description: str = "",
    ) -> None:
        """Alert downstream backends that an upstream dependency changed."""
        for downstream in downstream_backends:
            fellow_name = f"{downstream}-fellow"
            self.post(
                MessageType.UPSTREAM_CHANGED,
                sender=sender,
                recipients=[fellow_name],
                data={
                    "upstream_backend": upstream_backend,
                    "description": description,
                },
            )

    # ─── Artifact Registry ───

    def _load_artifacts(self) -> list[dict]:
        if self._artifacts_path.exists():
            return json.loads(self._artifacts_path.read_text())
        return []

    def _save_artifacts(self, artifacts: list[dict]) -> None:
        self._atomic_write_json(self._artifacts_path, artifacts)

    def register_artifact(
        self,
        path: str,
        backend: str,
        fellow: str,
        artifact_type: str,
        metadata: dict | None = None,
    ) -> Artifact:
        """Register a build artifact for other fellows to use."""
        artifact = Artifact(
            path=path,
            backend=backend,
            fellow=fellow,
            artifact_type=artifact_type,
            metadata=metadata or {},
        )
        with self._locked():
            artifacts = self._load_artifacts()
            artifacts.append(artifact.__dict__)
            self._save_artifacts(artifacts)

            # Notify other fellows (under the same lock — fcntl.flock is
            # not reentrant across opens, so call the unlocked variant).
            self._post_unlocked(
                MessageType.ARTIFACT_READY,
                sender=fellow,
                data={
                    "path": path,
                    "backend": backend,
                    "type": artifact_type,
                    "metadata": metadata or {},
                },
            )

        return artifact

    def get_artifacts(
        self,
        backend: str | None = None,
        artifact_type: str | None = None,
        latest_only: bool = False,
    ) -> list[Artifact]:
        """Query registered artifacts."""
        raw = self._load_artifacts()
        artifacts = [Artifact(**a) for a in raw]

        if backend:
            artifacts = [a for a in artifacts if a.backend == backend]
        if artifact_type:
            artifacts = [a for a in artifacts if a.artifact_type == artifact_type]

        # Sort by timestamp (newest first)
        artifacts.sort(key=lambda a: a.timestamp, reverse=True)

        if latest_only and artifacts:
            return [artifacts[0]]

        return artifacts

    def get_reference(self, operation: str) -> Artifact | None:
        """Get the latest reference implementation for an operation."""
        refs = self.get_artifacts(artifact_type="reference", latest_only=True)
        for ref in refs:
            if ref.metadata.get("operation") == operation:
                return ref
        return refs[0] if refs else None

    def get_best_benchmark(self, operation: str | None = None) -> Artifact | None:
        """Get the best benchmark result across all backends."""
        benches = self.get_artifacts(artifact_type="benchmark")
        if operation:
            benches = [b for b in benches if b.metadata.get("operation") == operation]
        if not benches:
            return None
        return min(benches, key=lambda b: b.metadata.get("wall_ms", float("inf")))

    # ─── File Locks (conflict prevention) ───

    def _load_locks(self) -> dict[str, dict]:
        if self._locks_path.exists():
            return json.loads(self._locks_path.read_text())
        return {}

    def _save_locks(self, locks: dict) -> None:
        self._atomic_write_json(self._locks_path, locks)

    def lock_file(self, fellow: str, file_path: str) -> bool:
        """Lock a file for exclusive editing.

        Returns True if lock acquired, False if already locked by another fellow.
        """
        with self._locked():
            locks = self._load_locks()
            if file_path in locks and locks[file_path]["fellow"] != fellow:
                # Already locked by someone else — check if stale (>1 hour)
                if time.time() - locks[file_path]["timestamp"] > 3600:
                    pass  # Stale lock, override
                else:
                    return False

            locks[file_path] = {
                "fellow": fellow,
                "timestamp": time.time(),
            }
            self._save_locks(locks)
            self._post_unlocked(MessageType.FILE_LOCK, sender=fellow,
                                data={"file": file_path})
            return True

    def unlock_file(self, fellow: str, file_path: str) -> None:
        """Release a file lock."""
        with self._locked():
            locks = self._load_locks()
            if file_path in locks and locks[file_path]["fellow"] == fellow:
                del locks[file_path]
                self._save_locks(locks)
                self._post_unlocked(MessageType.FILE_UNLOCK, sender=fellow,
                                    data={"file": file_path})

    def check_conflicts(self, fellow: str, files: list[str]) -> list[str]:
        """Check if any files are locked by other fellows."""
        locks = self._load_locks()
        conflicts = []
        for f in files:
            if (
                f in locks
                and locks[f]["fellow"] != fellow
                and time.time() - locks[f]["timestamp"] < 3600
            ):
                conflicts.append(f"{f} (locked by {locks[f]['fellow']})")
        return conflicts

    # ─── Summary for Agent Context ───

    def context_for_fellow(self, fellow: str) -> str:
        """Generate coordination context for a fellow agent's prompt.

        Includes unread messages, available artifacts, and active locks.
        """
        lines = ["## Inter-Agent Coordination"]

        # Unread messages
        msgs = self.get_messages(fellow, unread_only=True)
        if msgs:
            lines.append(f"\n### Unread Messages ({len(msgs)})")
            for msg in msgs[-10:]:  # Last 10
                lines.append(f"  [{msg.type.value}] from {msg.sender}: {msg.data}")
        else:
            lines.append("\n### No unread messages")

        # Available artifacts from other fellows
        artifacts = self.get_artifacts()
        other_artifacts = [a for a in artifacts if a.fellow != fellow]
        if other_artifacts:
            lines.append(f"\n### Available Artifacts ({len(other_artifacts)})")
            for a in other_artifacts[:5]:  # Last 5
                meta = a.metadata
                wall = f" ({meta['wall_ms']:.3f} ms)" if "wall_ms" in meta else ""
                lines.append(f"  [{a.artifact_type}] {a.backend}: {a.path}{wall}")

        # Active file locks
        locks = self._load_locks()
        active = {f: l for f, l in locks.items()
                  if l["fellow"] != fellow and time.time() - l["timestamp"] < 3600}
        if active:
            lines.append("\n### Locked Files (do NOT edit)")
            for f, l in active.items():
                lines.append(f"  {f} — locked by {l['fellow']}")

        return "\n".join(lines)
