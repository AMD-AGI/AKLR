# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for SDK launch-env prep: lift the 600s background-task ceiling."""

from __future__ import annotations

from kernel_agents.orchestrator.launch_env import BG_CEILING_VAR, ensure_bg_ceiling


def test_sets_ceiling_when_unset():
    env = {}
    ensure_bg_ceiling(env)
    assert env[BG_CEILING_VAR] == "0"          # 0 = no clip


def test_sets_ceiling_when_empty_string():
    env = {BG_CEILING_VAR: ""}
    ensure_bg_ceiling(env)
    assert env[BG_CEILING_VAR] == "0"          # empty is treated as unset


def test_respects_explicit_operator_override():
    env = {BG_CEILING_VAR: "900000"}
    ensure_bg_ceiling(env)
    assert env[BG_CEILING_VAR] == "900000"     # a deliberate finite ceiling is kept


def test_custom_value():
    env = {}
    ensure_bg_ceiling(env, value="1200000")
    assert env[BG_CEILING_VAR] == "1200000"


def test_idempotent():
    env = {}
    ensure_bg_ceiling(env)
    ensure_bg_ceiling(env)
    assert env[BG_CEILING_VAR] == "0"
