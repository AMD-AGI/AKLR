# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Git worktree manager — parallel agent workspaces without conflicts.

Each fellow agent gets its own git worktree so they can:
  - Edit files without conflicting with other fellows
  - Build independently (separate build directories)
  - Commit experiments without affecting the main branch
  - Merge successful changes back when validated

Worktree layout:
  /path/to/worktrees/
  ├── triton-fellow-abc123/    ← Triton Fellow's isolated workspace
  ├── flydsl-fellow-def456/    ← FlyDSL Fellow's workspace
  ├── hip-fellow-ghi789/       ← HIP Fellow's workspace
  └── shared/                  ← Shared artifacts (benchmarks, configs)
"""

from __future__ import annotations

import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Worktree:
    """A git worktree assigned to a fellow agent."""

    path: Path
    branch: str
    fellow: str
    base_branch: str = "main"
    active: bool = True

    @property
    def name(self) -> str:
        return self.path.name

    def __str__(self):
        status = "active" if self.active else "inactive"
        return f"{self.fellow}: {self.path} ({self.branch}) [{status}]"


class WorktreeManager:
    """Manages git worktrees for parallel fellow agent work.

    Usage:
        mgr = WorktreeManager(repo_root="/work/repo",
                              worktree_base="/tmp/kernel-agent-worktrees")
        wt = mgr.create("triton-fellow", base_branch="main")
        # ... fellow works in wt.path ...
        mgr.merge_back(wt)      # merge successful changes
        mgr.cleanup(wt)         # remove worktree
    """

    def __init__(
        self,
        repo_root: str | Path,
        worktree_base: str | Path | None = None,
    ):
        self.repo_root = Path(repo_root).resolve()
        if worktree_base is None:
            worktree_base = self.repo_root.parent / f"{self.repo_root.name}_worktrees"
        self.worktree_base = Path(worktree_base)
        self.worktree_base.mkdir(parents=True, exist_ok=True)
        self.worktrees: dict[str, Worktree] = {}

    def _git(self, *args: str, cwd: str | Path | None = None) -> subprocess.CompletedProcess:
        """Run git command."""
        return subprocess.run(
            ["git", *args],
            cwd=str(cwd or self.repo_root),
            capture_output=True,
            text=True,
            check=False,
        )

    def create(
        self,
        fellow: str,
        base_branch: str = "main",
        branch_suffix: str = "",
    ) -> Worktree:
        """Create a new worktree for a fellow agent.

        Args:
            fellow: Fellow agent name (e.g., "triton-fellow").
            base_branch: Branch to base the worktree on.
            branch_suffix: Optional suffix for the branch name.

        Returns:
            Worktree object with the path to the new workspace.
        """
        uid = str(uuid.uuid4())[:8]
        suffix = f"-{branch_suffix}" if branch_suffix else ""
        branch_name = f"agent/{fellow}{suffix}-{uid}"
        worktree_path = self.worktree_base / f"{fellow}-{uid}"

        # Create worktree with new branch
        result = self._git(
            "worktree", "add",
            "-b", branch_name,
            str(worktree_path),
            base_branch,
        )

        if result.returncode != 0:
            raise RuntimeError(
                f"Failed to create worktree for {fellow}: {result.stderr}"
            )

        wt = Worktree(
            path=worktree_path,
            branch=branch_name,
            fellow=fellow,
            base_branch=base_branch,
        )
        self.worktrees[fellow] = wt
        return wt

    def get(self, fellow: str) -> Worktree | None:
        """Get the active worktree for a fellow."""
        return self.worktrees.get(fellow)

    def get_or_create(self, fellow: str, **kwargs) -> Worktree:
        """Get existing worktree or create a new one."""
        wt = self.get(fellow)
        if wt and wt.active:
            return wt
        return self.create(fellow, **kwargs)

    def list_worktrees(self) -> list[Worktree]:
        """List all managed worktrees."""
        return list(self.worktrees.values())

    def has_changes(self, wt: Worktree) -> bool:
        """Check if a worktree has uncommitted or committed changes."""
        # Check for uncommitted changes
        result = self._git("status", "--porcelain", cwd=wt.path)
        if result.stdout.strip():
            return True

        # Check for commits ahead of base
        result = self._git(
            "rev-list", "--count",
            f"{wt.base_branch}..{wt.branch}",
            cwd=wt.path,
        )
        return int(result.stdout.strip() or "0") > 0

    def diff_vs_base(self, wt: Worktree) -> str:
        """Get diff of worktree changes vs base branch."""
        result = self._git(
            "diff", f"{wt.base_branch}...{wt.branch}",
            cwd=wt.path,
        )
        return result.stdout

    def changed_files(self, wt: Worktree) -> list[str]:
        """Get list of files changed in this worktree vs base."""
        result = self._git(
            "diff", "--name-only",
            f"{wt.base_branch}...{wt.branch}",
            cwd=wt.path,
        )
        return [f for f in result.stdout.strip().splitlines() if f]

    def commit_in_worktree(self, wt: Worktree, message: str) -> str:
        """Stage all changes and commit in the worktree."""
        self._git("add", "-A", cwd=wt.path)
        self._git("commit", "-m", message, cwd=wt.path)
        result = self._git("rev-parse", "HEAD", cwd=wt.path)
        return result.stdout.strip()

    def merge_back(
        self,
        wt: Worktree,
        target_branch: str | None = None,
        strategy: str = "merge",
    ) -> bool:
        """Merge worktree changes back to the target branch.

        Args:
            wt: Worktree to merge from.
            target_branch: Branch to merge into (default: wt.base_branch).
            strategy: "merge" or "cherry-pick".

        Returns:
            True if merge succeeded, False if conflicts.
        """
        target = target_branch or wt.base_branch

        if strategy == "merge":
            # Switch to target branch in main repo and merge
            self._git("checkout", target)
            result = self._git("merge", wt.branch, "--no-ff",
                             "-m", f"Merge {wt.fellow} results from {wt.branch}")
            return result.returncode == 0

        elif strategy == "cherry-pick":
            # Cherry-pick individual commits
            result = self._git(
                "log", "--format=%H", "--reverse",
                f"{wt.base_branch}..{wt.branch}",
                cwd=wt.path,
            )
            commits = result.stdout.strip().splitlines()

            self._git("checkout", target)
            for commit in commits:
                r = self._git("cherry-pick", commit)
                if r.returncode != 0:
                    self._git("cherry-pick", "--abort")
                    return False
            return True

        return False

    def cleanup(self, wt: Worktree, force: bool = False) -> None:
        """Remove a worktree and its branch.

        Args:
            wt: Worktree to remove.
            force: Force removal even if there are changes.
        """
        if not force and self.has_changes(wt):
            raise RuntimeError(
                f"Worktree {wt.name} has uncommitted changes. "
                f"Use force=True to remove anyway."
            )

        # Remove worktree
        remove_args = ["worktree", "remove"]
        if force:
            remove_args.append("--force")
        remove_args.append(str(wt.path))
        self._git(*remove_args)

        # Delete the branch
        self._git("branch", "-D", wt.branch)

        wt.active = False
        if wt.fellow in self.worktrees:
            del self.worktrees[wt.fellow]

    def cleanup_all(self, force: bool = False) -> None:
        """Remove all managed worktrees."""
        for wt in list(self.worktrees.values()):
            try:
                self.cleanup(wt, force=force)
            except RuntimeError:
                pass

    def copy_artifacts(
        self,
        source_wt: Worktree,
        target_wt: Worktree,
        artifacts: list[str],
    ) -> list[str]:
        """Copy build artifacts from one worktree to another.

        Used when one fellow produces a .so that another needs to test against.

        Args:
            source_wt: Worktree containing the artifacts.
            target_wt: Worktree that needs the artifacts.
            artifacts: List of relative paths to copy.

        Returns:
            List of paths to copied artifacts in the target worktree.
        """
        import shutil

        copied = []
        for artifact in artifacts:
            src = source_wt.path / artifact
            dst = target_wt.path / artifact
            if src.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(str(src), str(dst))
                copied.append(str(dst))

        return copied
