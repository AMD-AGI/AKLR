# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Knowledge base loader for injecting domain knowledge into agent prompts."""

from kernel_agents.knowledge.loader import (
    KNOWLEDGE_BACKENDS,
    KNOWLEDGE_DIRS,
    NON_KNOWLEDGE_DIRS,
    REFERENCE_DIR,
    KnowledgeAudit,
    audit_knowledge_base,
    build_knowledge_index,
    load_knowledge,
    load_knowledge_for_backend,
)
from kernel_agents.knowledge.skills import (
    BACKEND_SKILL_DIR,
    build_fellow_skill_context,
    build_skill_context,
    build_workspace_skill_context,
    skill_status,
)
from kernel_agents.knowledge.upstream_skills import (
    UPSTREAM_SKILL_REPOS,
    cached_upstream_dir,
    load_upstream_registry,
    sync_upstream_skill,
)

__all__ = [
    "BACKEND_SKILL_DIR",
    "KNOWLEDGE_BACKENDS",
    "KNOWLEDGE_DIRS",
    "NON_KNOWLEDGE_DIRS",
    "REFERENCE_DIR",
    "UPSTREAM_SKILL_REPOS",
    "KnowledgeAudit",
    "audit_knowledge_base",
    "build_fellow_skill_context",
    "build_knowledge_index",
    "build_skill_context",
    "build_workspace_skill_context",
    "cached_upstream_dir",
    "load_knowledge",
    "load_knowledge_for_backend",
    "load_upstream_registry",
    "skill_status",
    "sync_upstream_skill",
]
