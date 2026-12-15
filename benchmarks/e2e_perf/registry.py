# SPDX-License-Identifier: MIT
"""Write each planned group's execution.json for a sweep on SaFE; see utils.registry."""

from __future__ import annotations

from utils import registry

from e2e_perf.model_config import group_path


def main(argv: list[str] | None = None) -> int:
    return registry.main(argv, "e2e_perf", group_path)
