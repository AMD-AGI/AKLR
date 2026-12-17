# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Central configuration for kernel-agents."""

from __future__ import annotations

import os
import re
import subprocess
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _detect_gpu_target() -> str:
    """Detect the GPU arch (gfx950 / gfx942 / …) from the runtime instead of
    hardcoding it. A wrong arch silently mis-targets the card: gfx950 (MI355X) and
    gfx942 (MI300) differ in fp8 format (OCP e4m3fn vs fnuz) AND ship different
    tuned-kernel sets — so a gfx942 default on a gfx950 box makes a fellow reason
    about kernels/configs that don't apply (e.g. missing the gfx950 A16W8_BLOCKSCALE
    tuned variants). Falls back to gfx942 only if detection fails."""
    with suppress(OSError, subprocess.SubprocessError):
        out = subprocess.run(
            ["rocminfo"], capture_output=True, text=True, timeout=10, check=False
        ).stdout
        m = re.search(r"\bgfx9\d{2}\b", out)
        if m:
            return m.group(0)
    with suppress(ImportError, AttributeError, RuntimeError, AssertionError):
        import torch
        name = torch.cuda.get_device_properties(0).gcnArchName
        m = re.search(r"gfx9\d{2}", name)
        if m:
            return m.group(0)
    return "gfx942"


@dataclass
class Config:
    """Runtime configuration loaded from environment + optional overrides."""

    # GPU environment
    rocm_path: str = "/opt/rocm"
    gpu_target: str = "gfx942"

    # Workspace where kernel source trees live
    workspace: str = ""

    # Agent settings
    model: str = "claude-opus-4-8"
    max_turns: int = 100

    # Paths (derived)
    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    experiments_dir: Path = field(default=None)
    knowledge_dir: Path = field(default=None)
    skills_dir: Path = field(default=None)
    skills_cache_dir: Path = field(default=None)   # upstream-fetched skills cache

    # Appending provider settings after every legacy field preserves existing
    # positional Config(...) argument mapping. Claude stays the default.
    provider: str = "claude"
    # Empty means "use the model selected by the Codex CLI/config".
    codex_model: str = ""
    codex_cli: str = ""
    codex_timeout_sec: int = 1800
    # Use the Python Codex SDK/app-server path by default. ``cli`` remains an
    # explicit compatibility option for older deployments.
    codex_runtime: str = "sdk"
    # Compact long Codex trajectories well before they fill the model window.
    # The app-server performs this inside an active turn, so direct-edit runs
    # do not need to wait for a phase boundary to shed old tool output.
    codex_compact_token_limit: int = 64_000

    # Optional token-saving mode for autonomous loops. Enabled by default for
    # agent providers; use --full-context or KERNEL_AGENTS_LEAN_MODE=0 to opt out.
    lean_mode: bool = True
    lean_max_program_chars: int = 8000
    lean_max_context_chars: int = 4000
    lean_max_history_chars: int = 4000
    lean_include_fellow_prompt: bool = False
    lean_thinking_budget: int = 1500
    # Adaptive-thinking Claude models use effort rather than a fixed thinking
    # token budget. Lean Codex trio also applies this effort to read-only plan
    # and critic roles while leaving the kernel implementation at the
    # operator-selected Codex effort.
    lean_effort: str = "medium"
    lean_max_turns: int = 30
    # Lean Claude turns are patch authors; deterministic work belongs to the
    # host runner. Both settings remain explicitly overridable.
    lean_claude_disable_bash: bool = True
    lean_isolate_settings: bool = True
    # In lean Codex loops, keep the LLM as a patch author only. The host
    # KernelForge runner owns deterministic build/test/bench/PMC work so large
    # logs and Docker output do not burn model tokens.
    codex_forbid_deterministic_tests: bool = False
    # Patch-only Codex mode: the model receives a bounded kernel excerpt and
    # returns a machine-appliable unified diff. The host applies/validates it.
    # Defaults on for lean Codex loops; use --direct-edit or
    # KERNEL_AGENTS_CODEX_PATCH_ONLY=0 to opt out.
    codex_patch_only: bool = False
    codex_patch_only_max_kernel_chars: int = 12000
    # Preserve complete medium-sized targets before falling back to symbol-aware
    # excerpts. Related editable files still use max_kernel_chars.
    codex_patch_only_full_target_chars: int = 32000
    codex_patch_only_max_feedback_chars: int = 3000
    codex_patch_only_large_rewrite_lines: int = 120
    codex_patch_only_force_search_replace: bool = False
    # Comma-separated repo-relative files that a patch-only Codex turn may edit
    # together with the target kernel. Default empty preserves the original
    # single-file boundary.
    codex_patch_only_extra_files: str = ""

    # One-shot, read-only precedent research. Direct construction stays off so
    # embedders do not gain an unexpected provider call; runtime config enables
    # it by default. Only a normalized design card reaches editing prompts.
    precedent_search: bool = False
    # Normal runs consume an existing synthesized card but do not block on a
    # model/web scout. Set explicitly for a research refresh run.
    precedent_refresh: bool = False
    precedent_web_search: bool = True
    precedent_max_sources: int = 3
    precedent_max_chars: int = 2400
    precedent_cache_ttl_hours: int = 168
    precedent_timeout_sec: int = 180

    def __post_init__(self):
        self.provider = self.provider.strip().lower()
        if self.provider not in {"claude", "codex"}:
            raise ValueError(
                f"unsupported agent provider {self.provider!r}; expected 'claude' or 'codex'"
            )
        self.codex_runtime = self.codex_runtime.strip().lower()
        if self.codex_runtime not in {"sdk", "cli"}:
            raise ValueError("codex_runtime must be one of: sdk, cli")
        if self.codex_compact_token_limit < 8_000:
            raise ValueError("codex_compact_token_limit must be at least 8000")
        self.lean_effort = self.lean_effort.strip().lower()
        if self.lean_effort not in {"low", "medium", "high", "xhigh", "max"}:
            raise ValueError(
                "lean_effort must be one of: low, medium, high, xhigh, max"
            )
        if self.experiments_dir is None:
            # Default under the repo, but allow an env override: forcing per-iteration
            # experiment writes into the repo tree fails hard when that mount is full or
            # read-only, which would take down the whole run.
            env = os.getenv("KERNEL_AGENTS_EXPERIMENTS_DIR")
            self.experiments_dir = Path(env) if env else self.project_root / "experiments"
        if self.knowledge_dir is None:
            self.knowledge_dir = self.project_root / "knowledge_base"
        if self.skills_dir is None:
            # skills_dir is an OPTIONAL external skill pack used only as the last-resort
            # offline fallback (a fellow prefers its workspace checkout's own
            # .claude/skills, then upstream-fetched skills — see
            # knowledge/skills.py:build_fellow_skill_context). Not vendored in-tree.
            # Resolution: $KERNEL_AGENTS_SKILLS_DIR, else a sibling rocm-docs-markdown/
            # checkout if one happens to be present, else a non-existent path (→ the
            # fallback tier simply yields nothing, which is fine).
            env = os.getenv("KERNEL_AGENTS_SKILLS_DIR")
            self.skills_dir = Path(env) if env else self.project_root.parent / "rocm-docs-markdown"
        if self.skills_cache_dir is None:
            # Where `kernel-agents skills sync` caches upstream-fetched skills.
            env = os.getenv("KERNEL_AGENTS_SKILLS_CACHE")
            self.skills_cache_dir = Path(env) if env else self.project_root / ".skills_cache"

    @classmethod
    def from_env(cls, **overrides) -> Config:
        """Load config from environment variables with optional overrides."""
        provider = overrides.get(
            "provider", os.getenv("KERNEL_AGENTS_PROVIDER", "claude")
        )
        lean_mode = overrides.get(
            "lean_mode",
            _env_bool("KERNEL_AGENTS_LEAN_MODE", True),
        )
        is_codex = str(provider).strip().lower() == "codex"
        return cls(
            rocm_path=overrides.get("rocm_path", os.getenv("ROCM_PATH", "/opt/rocm")),
            gpu_target=overrides.get(
                "gpu_target", os.getenv("GPU_TARGET") or _detect_gpu_target()),
            workspace=overrides.get("workspace", os.getenv("KERNEL_WORKSPACE", "")),
            provider=provider,
            model=overrides.get("model", os.getenv("KERNEL_AGENTS_MODEL", "claude-opus-4-8")),
            codex_model=overrides.get(
                "codex_model",
                os.getenv("KERNEL_AGENTS_CODEX_MODEL", "") if is_codex else "",
            ),
            codex_cli=overrides.get(
                "codex_cli",
                (
                    os.getenv("KERNEL_AGENTS_CODEX_CLI")
                    or os.getenv("FORGE_CODEX_BIN", "")
                ) if is_codex else "",
            ),
            codex_timeout_sec=int(overrides.get(
                "codex_timeout_sec",
                os.getenv("KERNEL_AGENTS_CODEX_TIMEOUT_SEC", "1800")
                if is_codex else 1800,
            )),
            codex_runtime=str(overrides.get(
                "codex_runtime",
                os.getenv("KERNEL_AGENTS_CODEX_RUNTIME", "sdk") if is_codex else "sdk",
            )),
            codex_compact_token_limit=int(overrides.get(
                "codex_compact_token_limit",
                _env_int("KERNEL_AGENTS_CODEX_COMPACT_TOKEN_LIMIT", 64_000),
            )),
            max_turns=int(
                overrides.get("max_turns", os.getenv("KERNEL_AGENTS_MAX_TURNS", "100"))
            ),
            lean_mode=lean_mode,
            lean_max_program_chars=int(overrides.get(
                "lean_max_program_chars",
                _env_int("KERNEL_AGENTS_LEAN_MAX_PROGRAM_CHARS", 8000),
            )),
            lean_max_context_chars=int(overrides.get(
                "lean_max_context_chars",
                _env_int("KERNEL_AGENTS_LEAN_MAX_CONTEXT_CHARS", 4000),
            )),
            lean_max_history_chars=int(overrides.get(
                "lean_max_history_chars",
                _env_int("KERNEL_AGENTS_LEAN_MAX_HISTORY_CHARS", 4000),
            )),
            lean_include_fellow_prompt=overrides.get(
                "lean_include_fellow_prompt",
                _env_bool("KERNEL_AGENTS_LEAN_INCLUDE_FELLOW_PROMPT", False),
            ),
            lean_thinking_budget=int(overrides.get(
                "lean_thinking_budget",
                _env_int("KERNEL_AGENTS_LEAN_THINKING_BUDGET", 1500),
            )),
            lean_effort=str(overrides.get(
                "lean_effort",
                os.getenv("KERNEL_AGENTS_LEAN_EFFORT", "medium"),
            )).strip().lower(),
            lean_max_turns=int(overrides.get(
                "lean_max_turns",
                _env_int("KERNEL_AGENTS_LEAN_MAX_TURNS", 30),
            )),
            lean_claude_disable_bash=overrides.get(
                "lean_claude_disable_bash",
                _env_bool("KERNEL_AGENTS_LEAN_DISABLE_BASH", bool(lean_mode)),
            ),
            lean_isolate_settings=overrides.get(
                "lean_isolate_settings",
                _env_bool("KERNEL_AGENTS_LEAN_ISOLATE_SETTINGS", bool(lean_mode)),
            ),
            codex_forbid_deterministic_tests=overrides.get(
                "codex_forbid_deterministic_tests",
                _env_bool(
                    "KERNEL_AGENTS_CODEX_FORBID_DETERMINISTIC_TESTS",
                    bool(lean_mode),
                ),
            ),
            codex_patch_only=overrides.get(
                "codex_patch_only",
                _env_bool("KERNEL_AGENTS_CODEX_PATCH_ONLY", bool(lean_mode)),
            ),
            codex_patch_only_max_kernel_chars=int(overrides.get(
                "codex_patch_only_max_kernel_chars",
                _env_int("KERNEL_AGENTS_CODEX_PATCH_ONLY_MAX_KERNEL_CHARS", 12000),
            )),
            codex_patch_only_full_target_chars=int(overrides.get(
                "codex_patch_only_full_target_chars",
                _env_int(
                    "KERNEL_AGENTS_CODEX_PATCH_ONLY_FULL_TARGET_CHARS",
                    32000,
                ),
            )),
            codex_patch_only_max_feedback_chars=int(overrides.get(
                "codex_patch_only_max_feedback_chars",
                _env_int("KERNEL_AGENTS_CODEX_PATCH_ONLY_MAX_FEEDBACK_CHARS", 3000),
            )),
            codex_patch_only_large_rewrite_lines=int(overrides.get(
                "codex_patch_only_large_rewrite_lines",
                _env_int("KERNEL_AGENTS_CODEX_PATCH_ONLY_LARGE_REWRITE_LINES", 120),
            )),
            codex_patch_only_force_search_replace=overrides.get(
                "codex_patch_only_force_search_replace",
                _env_bool(
                    "KERNEL_AGENTS_CODEX_PATCH_ONLY_FORCE_SEARCH_REPLACE",
                    False,
                ),
            ),
            codex_patch_only_extra_files=str(overrides.get(
                "codex_patch_only_extra_files",
                os.getenv("KERNEL_AGENTS_CODEX_PATCH_ONLY_EXTRA_FILES", ""),
            )),
            precedent_search=overrides.get(
                "precedent_search",
                _env_bool("KERNEL_AGENTS_PRECEDENT_SEARCH", True),
            ),
            precedent_refresh=overrides.get(
                "precedent_refresh",
                _env_bool("KERNEL_AGENTS_PRECEDENT_REFRESH", False),
            ),
            precedent_web_search=overrides.get(
                "precedent_web_search",
                _env_bool("KERNEL_AGENTS_PRECEDENT_WEB_SEARCH", True),
            ),
            precedent_max_sources=int(overrides.get(
                "precedent_max_sources",
                _env_int("KERNEL_AGENTS_PRECEDENT_MAX_SOURCES", 3),
            )),
            precedent_max_chars=int(overrides.get(
                "precedent_max_chars",
                _env_int("KERNEL_AGENTS_PRECEDENT_MAX_CHARS", 2400),
            )),
            precedent_cache_ttl_hours=int(overrides.get(
                "precedent_cache_ttl_hours",
                _env_int("KERNEL_AGENTS_PRECEDENT_CACHE_TTL_HOURS", 168),
            )),
            precedent_timeout_sec=int(overrides.get(
                "precedent_timeout_sec",
                _env_int("KERNEL_AGENTS_PRECEDENT_TIMEOUT_SEC", 180),
            )),
        )

    @property
    def effective_model(self) -> str:
        """Provider-specific model label.

        An empty Codex value deliberately delegates model selection to the
        user's Codex CLI configuration instead of guessing a fast-moving model
        name in KernelForge.
        """
        if self.provider == "codex":
            return self.codex_model or "Codex CLI default"
        return self.model
