# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import asyncio
import json
import subprocess

from kernel_agents.config import Config
from kernel_agents.orchestrator import codex
from kernel_agents.orchestrator.agent import make_agent_fn
from kernel_agents.orchestrator.patch_only import (
    _build_patch_prompt,
    _high_signal_feedback,
    _relevant_kernel_excerpt,
    apply_patch_only_response,
    parse_patch_only_response,
    target_kernel_excerpt,
)


def _git(repo, *args):
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )


def _init_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "kf@example.com")
    _git(repo, "config", "user.name", "KernelForge Test")
    kernel = repo / "kernel.py"
    kernel.write_text("def value():\n    return 1\n")
    _git(repo, "add", "kernel.py")
    _git(repo, "commit", "-m", "init")
    return repo, kernel


def _add_related_file(repo, name="launcher.py"):
    related = repo / name
    related.write_text("def launch():\n    return value()\n")
    _git(repo, "add", name)
    _git(repo, "commit", "-m", f"add {name}")
    return related


def _patch_response(path="kernel.py", diff_path="kernel.py"):
    diff = (
        f"diff --git a/{diff_path} b/{diff_path}\n"
        f"--- a/{diff_path}\n"
        f"+++ b/{diff_path}\n"
        "@@ -1,2 +1,2 @@\n"
        " def value():\n"
        "-    return 1\n"
        "+    return 2\n"
    )
    payload = {
        "patch_bundle": [{"path": path, "unified_diff": diff}],
        "rationale": "reduce one instruction",
    }
    return "```json\n" + json.dumps(payload) + "\n```"


def _patch_response_from_diff(diff, path="kernel.py"):
    payload = {
        "patch_bundle": [{"path": path, "unified_diff": diff}],
        "rationale": "reduce one instruction",
    }
    return "```json\n" + json.dumps(payload) + "\n```"


def _hunk_only_response(path="kernel.py"):
    diff = (
        "@@ -1,2 +1,2 @@\n"
        " def value():\n"
        "-    return 1\n"
        "+    return 4\n"
    )
    payload = {
        "patch_bundle": [{"path": path, "unified_diff": diff}],
        "rationale": "remove a redundant path",
    }
    return "```json\n" + json.dumps(payload) + "\n```"


def _search_replace_response(path="kernel.py"):
    payload = {
        "patch_bundle": [
            {
                "path": path,
                "search": "def value():\n    return 1\n",
                "replace": "def value():\n    return 3\n",
            }
        ],
        "rationale": "replace a slow constant path",
    }
    return "```json\n" + json.dumps(payload) + "\n```"


def _multi_file_search_replace_response():
    payload = {
        "patch_bundle": [
            {
                "path": "kernel.py",
                "search": "def value():\n    return 1\n",
                "replace": "def value():\n    return 2\n",
            },
            {
                "path": "launcher.py",
                "search": "def launch():\n    return value()\n",
                "replace": "def launch():\n    return value() + 1\n",
            },
        ],
        "rationale": "update producer and launcher together",
    }
    return "```json\n" + json.dumps(payload) + "\n```"


def _empty_patch_response():
    payload = {
        "patch_bundle": [],
        "rationale": "no non-repeated lever is supported by current evidence",
    }
    return "```json\n" + json.dumps(payload) + "\n```"


def test_patch_only_applies_one_target_diff(tmp_path):
    _, kernel = _init_repo(tmp_path)

    applied = apply_patch_only_response(_patch_response(), kernel_path=kernel)

    assert applied == "kernel.py"
    assert kernel.read_text() == "def value():\n    return 2\n"


def test_patch_only_applies_hunk_only_diff_with_json_path(tmp_path):
    _, kernel = _init_repo(tmp_path)

    applied = apply_patch_only_response(_hunk_only_response(), kernel_path=kernel)

    assert applied == "kernel.py"
    assert kernel.read_text() == "def value():\n    return 4\n"


def test_patch_only_repairs_incorrect_hunk_counts(tmp_path):
    _, kernel = _init_repo(tmp_path)
    diff = (
        "diff --git a/kernel.py b/kernel.py\n"
        "--- a/kernel.py\n"
        "+++ b/kernel.py\n"
        "@@ -1,1 +1,1 @@\n"
        " def value():\n"
        "-    return 1\n"
        "+    return 5\n"
    )

    apply_patch_only_response(_patch_response_from_diff(diff), kernel_path=kernel)

    assert kernel.read_text() == "def value():\n    return 5\n"


def test_patch_only_applies_zero_context_hunk(tmp_path):
    _, kernel = _init_repo(tmp_path)
    diff = (
        "diff --git a/kernel.py b/kernel.py\n"
        "--- a/kernel.py\n"
        "+++ b/kernel.py\n"
        "@@ -2 +2 @@\n"
        "-    return 1\n"
        "+    return 6\n"
    )

    apply_patch_only_response(_patch_response_from_diff(diff), kernel_path=kernel)

    assert kernel.read_text() == "def value():\n    return 6\n"


def test_patch_only_restores_file_when_three_way_conflicts(tmp_path):
    repo, kernel = _init_repo(tmp_path)
    kernel.write_text("def value():\n    return 2\n")
    diff = _git(repo, "diff", "--", "kernel.py").stdout
    drifted = "def value():\n    x = 0\n    return 1\n"
    kernel.write_text(drifted)
    _git(repo, "add", "kernel.py")
    _git(repo, "commit", "-m", "context drift")

    try:
        apply_patch_only_response(_patch_response_from_diff(diff), kernel_path=kernel)
    except RuntimeError as exc:
        assert "git apply --3way" in str(exc)
    else:
        raise AssertionError("expected conflicting three-way patch to be rejected")

    assert kernel.read_text() == drifted
    assert _git(repo, "diff", "--name-only").stdout == ""


def test_patch_only_applies_exact_search_replace(tmp_path):
    _, kernel = _init_repo(tmp_path)

    applied = apply_patch_only_response(_search_replace_response(), kernel_path=kernel)

    assert applied == "kernel.py"
    assert kernel.read_text() == "def value():\n    return 3\n"


def test_patch_only_rejects_new_debug_and_unfinished_code(tmp_path):
    repo, kernel = _init_repo(tmp_path)
    replacements = (
        "def value():\n    print('debug')\n    return 1\n",
        "def value():\n    # TODO: tune this\n    return 1\n",
    )

    for replacement in replacements:
        payload = {
            "patch_bundle": [{
                "path": "kernel.py",
                "search": "def value():\n    return 1\n",
                "replace": replacement,
            }],
            "rationale": "temporary instrumentation",
        }
        response = "```json\n" + json.dumps(payload) + "\n```"

        try:
            apply_patch_only_response(response, kernel_path=kernel)
        except RuntimeError as exc:
            assert "production quality gate rejected" in str(exc)
        else:
            raise AssertionError("development residue was accepted")

        assert kernel.read_text() == "def value():\n    return 1\n"
        assert _git(repo, "status", "--porcelain").stdout == ""


def test_patch_only_applies_exact_deletion(tmp_path):
    _, kernel = _init_repo(tmp_path)
    payload = {
        "patch_bundle": [
            {
                "path": "kernel.py",
                "search": "    return 1\n",
                "replace": "",
            }
        ],
        "rationale": "delete a redundant operation",
    }

    apply_patch_only_response(
        "```json\n" + json.dumps(payload) + "\n```", kernel_path=kernel
    )

    assert kernel.read_text() == "def value():\n"


def test_patch_only_allows_explicit_related_files(tmp_path):
    repo, kernel = _init_repo(tmp_path)
    related = _add_related_file(repo)

    applied = apply_patch_only_response(
        _multi_file_search_replace_response(),
        kernel_path=kernel,
        config=Config(
            provider="codex",
            codex_patch_only=True,
            codex_patch_only_extra_files="launcher.py",
        ),
    )

    assert applied == "kernel.py, launcher.py"
    assert kernel.read_text() == "def value():\n    return 2\n"
    assert related.read_text() == "def launch():\n    return value() + 1\n"


def test_patch_only_rolls_back_whole_bundle_when_later_edit_fails(tmp_path):
    repo, kernel = _init_repo(tmp_path)
    related = _add_related_file(repo)
    payload = {
        "patch_bundle": [
            {
                "path": "kernel.py",
                "search": "def value():\n    return 1\n",
                "replace": "def value():\n    return 2\n",
            },
            {
                "path": "launcher.py",
                "search": "text that is not present",
                "replace": "replacement",
            },
        ],
        "rationale": "update the producer and launcher atomically",
    }
    response = "```json\n" + json.dumps(payload) + "\n```"

    try:
        apply_patch_only_response(
            response,
            kernel_path=kernel,
            config=Config(
                provider="codex",
                codex_patch_only=True,
                codex_patch_only_extra_files="launcher.py",
            ),
        )
    except RuntimeError as exc:
        assert "matched 0" in str(exc)
    else:
        raise AssertionError("expected the second edit to fail")

    assert kernel.read_text() == "def value():\n    return 1\n"
    assert related.read_text() == "def launch():\n    return value()\n"
    assert _git(repo, "status", "--porcelain").stdout == ""


def test_patch_prompt_includes_explicit_related_file(tmp_path):
    repo, kernel = _init_repo(tmp_path)
    _add_related_file(repo)

    prompt = _build_patch_prompt(
        Config(
            provider="codex",
            codex_patch_only=True,
            codex_patch_only_extra_files="launcher.py",
        ),
        program_md="update both files",
        pre_task_context="",
        kernel_path=kernel,
        experiment_history="",
    )

    assert "Touch only these allowed files: kernel.py, launcher.py" in prompt
    assert "## Related editable file: launcher.py" in prompt


def test_patch_only_rejects_diff_that_touches_another_file(tmp_path):
    _, _kernel = _init_repo(tmp_path)

    try:
        parse_patch_only_response(_patch_response(path="kernel.py", diff_path="other.py"), kernel_rel="kernel.py")
    except RuntimeError as exc:
        assert "expected only 'kernel.py'" in str(exc)
    else:
        raise AssertionError("expected patch-only validation to reject escaped diff")


def test_patch_only_counts_only_changed_search_replace_lines():
    old = "\n".join([f"line {i}" for i in range(200)] + ["old"])
    new = "\n".join([f"line {i}" for i in range(200)] + ["new"])
    payload = {
        "patch_bundle": [{"path": "kernel.py", "search": old, "replace": new}],
        "rationale": "reduce one instruction",
    }
    edit = parse_patch_only_response(
        "```json\n" + json.dumps(payload) + "\n```",
        kernel_rel="kernel.py",
        large_rewrite_lines=2,
    )

    assert edit.path == "kernel.py"


def test_patch_only_requires_reason_for_actual_large_rewrite():
    payload = {
        "patch_bundle": [{
            "path": "kernel.py",
            "search": "\n".join(f"old {i}" for i in range(61)),
            "replace": "\n".join(f"new {i}" for i in range(61)),
        }],
    }

    try:
        parse_patch_only_response(
            "```json\n" + json.dumps(payload) + "\n```",
            kernel_rel="kernel.py",
            large_rewrite_lines=120,
        )
    except RuntimeError as exc:
        assert "requires rewrite_reason or rationale" in str(exc)
    else:
        raise AssertionError("large rewrite without reason was accepted")


def test_large_patch_uses_rationale_as_rewrite_reason():
    payload = {
        "patch_bundle": [
            {
                "path": "kernel.py",
                "search": "\n".join(f"old_{i}" for i in range(4)),
                "replace": "\n".join(f"new_{i}" for i in range(4)),
            }
        ],
        "rationale": "replace the split dataflow with a fused kernel",
    }
    edit = parse_patch_only_response(
        f"```json\n{json.dumps(payload)}\n```",
        kernel_rel="kernel.py",
        large_rewrite_lines=2,
    )
    assert edit.rewrite_reason == payload["rationale"]


def test_patch_only_allows_reasoned_large_rewrite():
    payload = {
        "patch_bundle": [{
            "path": "kernel.py",
            "search": "\n".join(f"old {i}" for i in range(61)),
            "replace": "\n".join(f"new {i}" for i in range(61)),
        }],
        "rationale": "reduce traffic",
        "rewrite_reason": "replace the two-stage dataflow with one owned-output kernel",
    }

    edit = parse_patch_only_response(
        "```json\n" + json.dumps(payload) + "\n```",
        kernel_rel="kernel.py",
        large_rewrite_lines=120,
    )

    assert edit.rewrite_reason


def test_make_agent_fn_routes_codex_patch_only_and_applies_host_side(monkeypatch, tmp_path):
    _, kernel = _init_repo(tmp_path)
    captured = {}

    async def fake_run_codex_exec(prompt, **kwargs):
        captured["prompt"] = prompt
        captured["kwargs"] = kwargs
        return codex.CodexExecResult(final_text=_patch_response(), completed=True)

    monkeypatch.setattr(codex, "run_codex_exec", fake_run_codex_exec)
    config = Config(provider="codex", codex_patch_only=True, lean_mode=True)
    agent_fn = make_agent_fn(config, program_md="make it faster")

    rationale = asyncio.run(agent_fn(str(kernel), "best=1.0ms"))

    assert "reduce one instruction" in rationale
    assert "patch-only kernel editor" in captured["prompt"]
    assert "## Production code quality" in captured["prompt"]
    assert captured["kwargs"]["sandbox"] == "read-only"
    assert kernel.read_text() == "def value():\n    return 2\n"


def test_patch_only_agent_exposes_structural_rewrite_reason(monkeypatch, tmp_path):
    _, kernel = _init_repo(tmp_path)
    raw = _patch_response().removeprefix("```json\n").removesuffix("\n```")
    response = json.loads(raw)
    response["rewrite_reason"] = "remove Q staging and its barrier"

    async def fake_run_codex_exec(prompt, **kwargs):
        return codex.CodexExecResult(
            final_text="```json\n" + json.dumps(response) + "\n```",
            completed=True,
        )

    monkeypatch.setattr(codex, "run_codex_exec", fake_run_codex_exec)
    config = Config(provider="codex", codex_patch_only=True, lean_mode=True)
    agent_fn = make_agent_fn(config, program_md="replace Q staging")

    asyncio.run(agent_fn(str(kernel), ""))

    assert agent_fn.last_rewrite_reason == "remove Q staging and its barrier"


def test_patch_only_host_injects_required_grounding(monkeypatch, tmp_path):
    _, kernel = _init_repo(tmp_path)
    knowledge = tmp_path / "knowledge"
    (knowledge / "flydsl").mkdir(parents=True)
    (knowledge / "shared").mkdir()
    pitfalls = knowledge / "flydsl" / "pitfalls.md"
    architecture = knowledge / "shared" / "gpu_arch_gfx950.md"
    pitfalls.write_text("FLYDSL_HAZARD_SENTINEL\n")
    architecture.write_text("GFX950_HAZARD_SENTINEL\n")
    captured = {}

    async def fake_run_codex_exec(prompt, **kwargs):
        captured["prompt"] = prompt
        return codex.CodexExecResult(final_text=_empty_patch_response(), completed=True)

    monkeypatch.setattr(codex, "run_codex_exec", fake_run_codex_exec)
    config = Config(
        provider="codex",
        codex_patch_only=True,
        knowledge_dir=knowledge,
    )
    agent_fn = make_agent_fn(
        config,
        program_md="optimize decode",
        fellow_name="flydsl-fellow",
    )

    asyncio.run(agent_fn(str(kernel), "best=1.0ms"))

    assert "FLYDSL_HAZARD_SENTINEL" in captured["prompt"]
    assert "GFX950_HAZARD_SENTINEL" in captured["prompt"]
    assert agent_fn.reads_this_call == [str(pitfalls), str(architecture)]


def test_patch_only_empty_bundle_is_noop_rationale(monkeypatch, tmp_path):
    _, kernel = _init_repo(tmp_path)

    async def fake_run_codex_exec(prompt, **kwargs):
        return codex.CodexExecResult(final_text=_empty_patch_response(), completed=True)

    monkeypatch.setattr(codex, "run_codex_exec", fake_run_codex_exec)
    config = Config(provider="codex", codex_patch_only=True, lean_mode=True)
    agent_fn = make_agent_fn(config, program_md="make it faster")

    rationale = asyncio.run(agent_fn(str(kernel), "best=1.0ms"))

    assert "no non-repeated lever" in rationale
    assert kernel.read_text() == "def value():\n    return 1\n"


def test_patch_only_feedback_keeps_hard_negatives_and_drops_noise():
    noisy = "\n".join(
        ["long unimportant log line"] * 20
        + [
            "[ALREADY TRIED & REVERTED — do not repeat these]",
            "  - waves_per_eu=2 — no speedup",
            "[ROOFLINE] memory-bound; reduce traffic",
            "iter 7 REVERT(perf) wall=0.054ms rat='waves_per_eu=2'",
        ]
    )

    digest = _high_signal_feedback(noisy)

    assert "waves_per_eu=2" in digest
    assert "[ROOFLINE]" in digest
    assert "long unimportant" not in digest


def test_patch_prompt_preserves_do_not_repeat_without_full_log(tmp_path):
    _, kernel = _init_repo(tmp_path)
    history = (
        "[ALREADY TRIED & REVERTED — do not repeat these]\n"
        "  - waves_per_eu=2 — no speedup\n"
        + "\n".join("noise" for _ in range(50))
    )

    prompt = _build_patch_prompt(
        Config(provider="codex", codex_patch_only=True),
        program_md="optimize decode",
        pre_task_context="",
        kernel_path=kernel,
        experiment_history=history,
    )

    assert "waves_per_eu=2" in prompt
    assert "Treat Recent feedback as binding" in prompt
    assert "## Production code quality" in prompt
    assert "large rewrite is allowed" in prompt
    assert "trust the Target kernel" in prompt
    assert "copied verbatim from the Target" in prompt
    assert prompt.count("noise") < 5


def test_patch_excerpt_selects_task_named_definitions_from_a_long_kernel():
    source = (
        "import math\n"
        + "\n".join(f"UNRELATED_{index} = {index}" for index in range(200))
        + "\n\ndef _compile_sparse_decode_fine(ni):\n"
        + "    return ni * 2\n"
        + "\n".join(f"TAIL_{index} = {index}" for index in range(200))
    )

    excerpt = _relevant_kernel_excerpt(
        source,
        "Edit `_compile_sparse_decode_fine` only.",
        900,
    )

    assert "def _compile_sparse_decode_fine" in excerpt
    assert "return ni * 2" in excerpt
    assert len(excerpt) <= 900
    assert "UNRELATED_199" not in excerpt


def test_patch_excerpt_selects_task_named_hip_definitions_from_middle():
    source = (
        "#include <hip/hip_runtime.h>\n"
        + "\n".join(f"int unrelated_{index} = {index};" for index in range(300))
        + "\ntemplate <int NG>\n"
        + "__global__ void sparse_mla_decode_split_kernel(float* out) {\n"
        + "  out[threadIdx.x] = 1.0f;\n"
        + "}\n"
        + "\n".join(f"int tail_{index} = {index};" for index in range(300))
    )

    excerpt = _relevant_kernel_excerpt(
        source,
        "Edit `sparse_mla_decode_split_kernel` only.",
        1200,
    )

    assert "task-relevant definition: sparse_mla_decode_split_kernel" in excerpt
    assert "out[threadIdx.x] = 1.0f" in excerpt
    assert "unrelated_299" not in excerpt
    assert "tail_299" not in excerpt
    assert len(excerpt) <= 1200


def test_patch_prompt_keeps_medium_target_complete_but_bounds_related_file(tmp_path):
    repo, kernel = _init_repo(tmp_path)
    kernel.write_text("TARGET_START\n" + "x = 1\n" * 2000 + "TARGET_END\n")
    related = repo / "related.py"
    related.write_text("RELATED_START\n" + "y = 2\n" * 2000 + "RELATED_END\n")
    config = Config(
        provider="codex",
        codex_patch_only=True,
        codex_patch_only_max_kernel_chars=1000,
        codex_patch_only_full_target_chars=20000,
        codex_patch_only_extra_files="related.py",
    )

    prompt = _build_patch_prompt(
        config,
        program_md="optimize the kernel",
        pre_task_context="",
        kernel_path=kernel,
        experiment_history="",
    )

    target_section, related_section = prompt.split("## Related editable file:", 1)
    assert "TARGET_START" in target_section and "TARGET_END" in target_section
    related_excerpt = related_section.split("```text\n", 1)[1].split("\n```", 1)[0]
    assert "RELATED_START" in related_excerpt
    assert len(related_excerpt) <= config.codex_patch_only_max_kernel_chars


def test_target_excerpt_keeps_medium_kernel_complete_for_trio():
    source = "TARGET_START\n" + "x = 1\n" * 1000 + "TARGET_END\n"
    config = Config(
        provider="codex",
        codex_patch_only=True,
        codex_patch_only_max_kernel_chars=1000,
        codex_patch_only_full_target_chars=10000,
    )

    excerpt = target_kernel_excerpt(source, "optimize the kernel", config)

    assert excerpt == source
