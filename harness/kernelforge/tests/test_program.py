# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from kernel_agents.loop.program import generate_program_md


def test_generate_program_md_preserves_campaign_steering(tmp_path):
    task_yaml = """
task_id: focused_campaign
operation: mla_decode
gpu_target: gfx950
backends: [gluon]
shapes:
  primary: {batch: 64, context: 655360}
current_evidence:
  bottleneck: memory latency
required_strategy:
  - change only the split budget
do_not_repeat:
  - relaxed shared load
measurement_contract:
  metric: candidate / asm
"""

    program = generate_program_md(task_yaml, knowledge_dir=tmp_path)

    assert "## Current Evidence (MUST ground the plan)" in program
    assert "**bottleneck**: memory latency" in program
    assert "## Required Strategy (MUST follow)" in program
    assert "- change only the split budget" in program
    assert "## Do Not Repeat (hard exclusions)" in program
    assert "- relaxed shared load" in program
    assert "## Measurement Contract (MUST follow)" in program
    assert "**metric**: candidate / asm" in program


def test_generate_program_md_omits_empty_campaign_sections(tmp_path):
    task_yaml = """
task_id: minimal
operation: add
gpu_target: gfx950
backends: []
shapes:
  primary: {}
"""

    program = generate_program_md(task_yaml, knowledge_dir=tmp_path)

    assert "Current Evidence (MUST ground the plan)" not in program
    assert "Required Strategy (MUST follow)" not in program
    assert "Do Not Repeat (hard exclusions)" not in program
    assert "Measurement Contract (MUST follow)" not in program
