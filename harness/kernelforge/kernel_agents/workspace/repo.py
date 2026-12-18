# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Repository workspace model — maps the repo structure for each backend.

Each fellow agent needs to know:
  - Where its kernel source files live
  - Where its build artifacts go
  - What upstream repo/branch to track
  - What submodules it depends on
  - What other backends depend on it

No mapping is built in: a workspace's mappings come from ``from_yaml`` or are passed
to ``from_path``. A fellow whose backend is not mapped gets no workspace context.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class BackendMapping:
    """Maps a kernel backend to its locations within the repo.

    This is the core data structure that tells a fellow agent WHERE to work.
    """

    name: str                           # "flydsl", "triton", "hip"

    # Source locations (relative to repo root)
    source_dirs: list[str]              # Where kernel source code lives
    build_dir: str = ""                 # Where builds happen (ninja/cmake)
    artifact_dir: str = ""              # Where compiled .so/.co output goes
    config_dir: str = ""                # Tuning config CSVs
    test_dir: str = ""                  # Backend-specific tests

    # Submodule info (if applicable)
    submodule_path: str = ""            # e.g., "3rdparty/FlyDSL"
    submodule_url: str = ""             # e.g., "https://github.com/ROCm/FlyDSL.git"
    submodule_branch: str = ""          # Tracked branch

    # Dependencies
    depends_on: list[str] = field(default_factory=list)   # Backends this one uses
    depended_by: list[str] = field(default_factory=list)  # Backends that use this

    # Python dispatch layer
    ops_module: str = ""                # e.g., "mylib.ops.gemm"
    jit_module: str = ""                # e.g., "module_gemm"

    # Environment variables that control this backend
    env_vars: dict[str, str] = field(default_factory=dict)

    def all_paths(self) -> list[str]:
        """All paths this backend touches."""
        paths = list(self.source_dirs)
        for attr in [self.build_dir, self.artifact_dir, self.config_dir, self.test_dir]:
            if attr:
                paths.append(attr)
        if self.submodule_path:
            paths.append(self.submodule_path)
        return paths


@dataclass
class RepoWorkspace:
    """Represents a kernel development workspace rooted at a git repo.

    Provides structured access to backend locations, dependency info,
    and path resolution for fellow agents.
    """

    root: Path
    backend_mappings: dict[str, BackendMapping] = field(default_factory=dict)

    def __post_init__(self):
        self.root = Path(self.root).resolve()

    @classmethod
    def from_path(cls, root: str | Path, mappings: dict | None = None) -> RepoWorkspace:
        """Create a workspace from a repo root path."""
        return cls(
            root=Path(root),
            backend_mappings=dict(mappings or {}),
        )

    @classmethod
    def from_yaml(cls, yaml_path: str | Path) -> RepoWorkspace:
        """Load workspace configuration from a YAML file."""
        data = yaml.safe_load(Path(yaml_path).read_text())
        mappings = {}
        for name, m in data.get("backends", {}).items():
            mappings[name] = BackendMapping(name=name, **m)
        return cls(root=Path(data["root"]), backend_mappings=mappings)

    def get_backend(self, name: str) -> BackendMapping:
        """Get backend mapping by name."""
        if name not in self.backend_mappings:
            available = ", ".join(self.backend_mappings.keys())
            raise KeyError(f"Unknown backend '{name}'. Available: {available}")
        return self.backend_mappings[name]

    def resolve(self, relative_path: str) -> Path:
        """Resolve a relative path against the repo root."""
        return self.root / relative_path

    def backend_for_path(self, file_path: str) -> str | None:
        """Determine which backend owns a given file path."""
        for name, mapping in self.backend_mappings.items():
            for src_dir in mapping.source_dirs:
                if file_path.startswith(src_dir):
                    return name
        return None

    def downstream_of(self, backend: str) -> list[str]:
        """Get backends that depend on this one (affected by changes)."""
        return self.get_backend(backend).depended_by

    def upstream_of(self, backend: str) -> list[str]:
        """Get backends that this one depends on."""
        return self.get_backend(backend).depends_on

    def impact_analysis(self, changed_files: list[str]) -> dict[str, list[str]]:
        """Analyze which backends are affected by a set of file changes.

        Returns dict mapping backend → list of changed files in that backend.
        Also includes downstream backends that might be affected.
        """
        direct: dict[str, list[str]] = {}
        for f in changed_files:
            backend = self.backend_for_path(f)
            if backend:
                direct.setdefault(backend, []).append(f)

        # Add downstream impact
        affected = dict(direct)
        for backend in list(direct.keys()):
            for downstream in self.downstream_of(backend):
                if downstream not in affected:
                    affected[downstream] = []  # affected but no direct changes

        return affected

    def context_for_fellow(self, backend: str) -> str:
        """Generate workspace context string for a fellow agent's prompt.

        This tells the fellow WHERE everything is so it can navigate the repo.
        Empty when the backend has no mapping.
        """
        if backend not in self.backend_mappings:
            return ""
        mapping = self.get_backend(backend)
        lines = [
            f"## Workspace: {self.root}",
            f"## Backend: {backend}",
            "",
            "### Your Source Directories",
        ]
        for d in mapping.source_dirs:
            exists = (self.root / d).exists()
            lines.append(f"  - {d} {'✓' if exists else '(not found)'}")

        if mapping.build_dir:
            lines.append(f"\n### Build Directory: {mapping.build_dir}")
        if mapping.artifact_dir:
            lines.append(f"### Artifact Directory: {mapping.artifact_dir}")
        if mapping.config_dir:
            lines.append(f"### Config Directory: {mapping.config_dir}")
        if mapping.test_dir:
            lines.append(f"### Test Directory: {mapping.test_dir}")

        if mapping.submodule_path:
            lines.append(f"\n### Submodule: {mapping.submodule_path}")
            lines.append(f"  URL: {mapping.submodule_url}")

        if mapping.depends_on:
            lines.append(f"\n### Dependencies: {', '.join(mapping.depends_on)}")
            lines.append("  Changes in these backends may affect your code.")
        if mapping.depended_by:
            lines.append(f"\n### Depended by: {', '.join(mapping.depended_by)}")
            lines.append("  YOUR changes may affect these backends — coordinate!")

        if mapping.env_vars:
            lines.append("\n### Environment Variables")
            for k, v in mapping.env_vars.items():
                lines.append(f"  {k}={v}")

        return "\n".join(lines)
