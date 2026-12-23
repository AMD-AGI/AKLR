# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The pull request's RL gates on a CPU (gates/run_pr_rl_gates.py): which gates a diff selects by each path and
content rule, the labels and the draft state that select none, the BF16 fused_moe schemas moe_routing_check.py is
run on, the diff git gives (a throwaway repository, a rename), the workflow's outputs, and the run itself with the
three gate scripts replaced by stand-ins. The paths are AKLR's at c85915889, held to this checkout's own files; the test
that reads AKLR's history is skipped where the checkout does not hold those commits.

    python3 -m pytest -q -p no:cacheprovider tests/benchmarks/rl_e2e/test_pr_rl_gates.py
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3] / "benchmarks" / "rl_e2e"
from rl_e2e.gates import run_pr_rl_gates as cli

AKLR = Path(__file__).resolve().parents[3]  # this checkout: the rules are held to its own files
BASE, HEAD = "3b46035b2", "c85915889"
BOTH = ("ci:rl", "ci:gpu")

SGLANG, PROVIDER = "aklr/plugins/sglang", "aklr/plugins/aiter/provider"
EPOCH, HOOK, INIT = f"{SGLANG}/weight_epoch.py", f"{SGLANG}/hook.py", f"{SGLANG}/__init__.py"
K3_COPIES = f"{SGLANG}/layers/k3_fp8_linear/api.py"
K3_SCHEMA = (f"{SGLANG}/layers/k3_fp8_linear/impls/flydsl/kimi_k3_fp8_linear_shuffled_16x16_model_dim3584/"
             "b280f1baf697ec88.json")  # fmt: skip
SELECTOR, BF16_REFERENCE = f"{PROVIDER}/fused_moe/selector.py", f"{PROVIDER}/fused_moe_bf16/reference.py"
TOPK = f"{PROVIDER}/topk/selector.py"
MOE_BLOCKS, QWEN2_MOE = f"{SGLANG}/models/moe_blocks.py", f"{SGLANG}/models/qwen2_moe/api.py"
MOE_TOPK = f"{SGLANG}/layers/moe_topk/api.py"
GLUE = f"{SGLANG}/monokernels/deepseek_v4_pro/glue/gate.py"  # a select_experts route outside the MoE packages
GDN = f"{SGLANG}/models/qwen3_5/api.py"
BF16_DIR = f"{PROVIDER}/fused_moe_bf16/impls/flydsl"
BF16_SCENARIO = "fused_moe_bf16_shuffled_16x16_model_dim2048_n_experts256_topk8_inter_dim512"
BF16_SCHEMA = f"{BF16_DIR}/{BF16_SCENARIO}/41be42dc37ea79fe.json"
# fused_moe's own schemas hold fp4 experts; a BF16 schema of another contract; a dense GEMM
FP4_SCHEMA = (f"{PROVIDER}/fused_moe/impls/flydsl/fused_moe_shuffled_16x16_model_dim4096_n_experts256_topk1_"
              "inter_dim512/0406d4dde7c767c3.json")  # fmt: skip
ATTENTION_SCHEMA = (f"{SGLANG}/models/qwen3_5/impls/triton/gated_attention_decode_bf16_cache_qkv_dim9216_n_kv_heads2_"
                    "head_dim256/5c569de996a7901c.json")  # fmt: skip
GEMM_SCHEMA = f"{PROVIDER}/gemm/impls/flydsl/gemm_n2048_k512/399c89562d648773.json"
NOT_RL = ["docs/env.md", "aklr/plugins/README.md", "tests/plugins/sglang/test_weight_epoch.py", GDN, GEMM_SCHEMA,
          K3_SCHEMA, ATTENTION_SCHEMA, "aklr/plugins/vllm/models/kimi_k3/latent_moe_front/api.py"]  # fmt: skip
REAL_PATHS = [EPOCH, HOOK, INIT, K3_COPIES, SELECTOR, BF16_REFERENCE, TOPK, MOE_BLOCKS, QWEN2_MOE, MOE_TOPK, GLUE,
              BF16_SCHEMA, FP4_SCHEMA, *NOT_RL]  # fmt: skip


def plan(files, *, root: Path | None = None, labels=BOTH, draft: bool = False) -> dict:
    return cli.build_plan(list(files), labels=sorted(labels), draft=draft, root=root)


def selected(made: dict) -> tuple[bool, bool, list[str]]:
    gates = made["gates"]
    assert gates["moe_routing_check"]["run"] == bool(gates["moe_routing_check"]["schemas"])
    return gates["g1"]["run"], gates["g2"]["run"], gates["moe_routing_check"]["schemas"]


def tree(root: Path, files: dict[str, str]) -> Path:
    for path, text in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text)
    return root


def schema_text(contract: str = "fused_moe_bf16@1.0", **shape: int) -> str:
    axes = {
        name: {"type": "const", "value": value} for name, value in {**cli.MOE_CHECK_SHAPE, **shape}.items()
    }
    return json.dumps({"contract_id": contract, "axes": {"n_tokens": {"type": "var"}, **axes}})


def main(capsys, *argv) -> tuple[int, str, str]:
    code = cli.main([str(arg) for arg in argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


# ------------------------------------------------------------------ the rules


def test_the_paths_of_these_tests_are_aklrs():
    assert [path for path in REAL_PATHS if not (AKLR / path).is_file()] == []


@pytest.mark.parametrize(("path", "rule"), [
    (EPOCH, "weight_epoch"),
    (HOOK, "sglang_hook"),
    (INIT, "sglang_plugin_init"),
    (K3_COPIES, "derived_weight_copy"),
    (f"{SGLANG}/layers/k3_fp8_linear/a_new_module.py", "derived_weight_copy"),
])  # fmt: skip
def test_g1_path_rules(path, rule):
    made = plan([path, "docs/env.md"])
    assert made["gates"]["g1"] == {"run": True, "why": [f"{rule}: {path}"]}
    assert (
        made["gates"]["moe_routing_check"]["run"] is False
        and made["gates"]["moe_routing_check"]["schemas"] == []
    )
    # the hook's version policy is the one rule of both gates
    assert made["gates"]["g2"]["run"] == (path == HOOK)
    assert (
        made["changed_files"] == 2 and "1 of 2 changed files match no RL gate rule" in made["unmatched_note"]
    )


def test_g1_content_rule_needs_the_files(tmp_path):
    """A module that registers a weight-epoch callback is G1's wherever it is; a test or a document that names the
    API is not, and without a checkout to read nothing is found by content."""
    new = f"{SGLANG}/layers/packed_proj/api.py"
    files = {
        new: "from aklr.plugins.sglang.weight_epoch import on_weight_epoch_change\n",
        "aklr/core/runtime/refresh.py": "def refresh(param):\n    return param.weight_loader\n",
        "tests/plugins/sglang/test_packed_proj.py": "import aklr.plugins.sglang.weight_epoch\n",
        "aklr/plugins/README.md": "see weight_epoch.py\n",
        f"{SGLANG}/layers/other/api.py": "# the weight epoch, in words only\n",
    }
    made = plan(files, root=tree(tmp_path, files))
    assert made["gates"]["g1"] == {"run": True, "why": [
        f"weight_epoch_api (content): {new}", "weight_epoch_api (content): aklr/core/runtime/refresh.py"]}  # fmt: skip
    assert not made["gates"]["g2"]["run"] and "3 of 5 changed files" in made["unmatched_note"]
    unread = plan(files)
    assert (
        selected(unread) == (False, False, [])
        and "content rules were not applied" in unread["unmatched_note"]
    )


@pytest.mark.parametrize(("path", "rule"), [
    (SELECTOR, "fused_moe_provider"),
    (BF16_REFERENCE, "fused_moe_provider"),
    (FP4_SCHEMA, "fused_moe_provider"),
    (TOPK, "aiter_topk_provider"),
    (HOOK, "sglang_hook"),
    (MOE_BLOCKS, "moe_blocks"),
    (QWEN2_MOE, "qwen2_moe_block"),
    (MOE_TOPK, "moe_topk"),
])  # fmt: skip
def test_g2_path_rules(path, rule):
    made = plan([path])
    assert made["gates"]["g2"] == {"run": True, "why": [f"{rule}: {path}"]}
    assert made["gates"]["g1"]["run"] == (path == HOOK)
    assert made["gates"]["moe_routing_check"]["schemas"] == []


def test_g2_content_rule(tmp_path):
    """A route of sglang's router, or code that reads the replay's switch, in a package no path rule names. The
    vLLM plugin's router is not G2's."""
    files = {
        f"{SGLANG}/models/new_model/api.py": '@sglang_route("sglang.srt.layers.moe.topk.select_experts")\n',
        f"{SGLANG}/models/other_model/api.py": "if exec_.features.enable_return_routed_experts:\n    pass\n",
        "aklr/plugins/vllm/models/new_model/api.py": "def _select_experts(self): ...\n",
        f"{SGLANG}/models/dense_model/api.py": "def forward(self): ...\n",
    }
    made = plan(files, root=tree(tmp_path, files))
    routers = ("new_model", "other_model")
    assert made["gates"]["g2"]["why"] == [
        f"routing_replay_api (content): {SGLANG}/models/{m}/api.py" for m in routers
    ]
    assert selected(made) == (False, True, [])
    assert (
        "selected by code moe_routing_check.py does not load" in made["gates"]["moe_routing_check"]["why"][0]
    )


def test_content_rules_on_aklrs_own_files():
    """deepseek_v4_pro's glue routes select_experts: G2's by what it says. Qwen3.5's routes name neither API."""
    assert selected(plan([GLUE], root=AKLR)) == (False, True, [])
    assert selected(plan([GLUE])) == (False, False, [])
    assert selected(plan([GDN], root=AKLR)) == (False, False, [])


def test_no_module_of_c85915889_registers_a_weight_epoch_callback():
    """What the G1 rules were written from: at c85915889 the weight-epoch API is named by weight_epoch.py, the
    plugin's entry point that imports it, and the one package that rejects online updates for its copies. None
    registers a callback. Read from git's objects, so whatever the checkout is at."""
    _gate, _rule, files, names = cli.CONTENT_RULES[0]
    words = ("on_weight_epoch_change", "weight_epoch", "_derived_weight_cache_error", "weight_loader")
    assert names.pattern == rf"\b(?:{'|'.join(words)})\b"
    grep = ["git", "-C", str(AKLR), "grep", "-l", "-w", *(arg for word in words for arg in ("-e", word)), HEAD, "--",
            "aklr/*.py"]  # fmt: skip
    found = subprocess.run(grep, capture_output=True, text=True)
    if found.returncode not in (0, 1) or "bad object" in found.stderr:
        pytest.skip(f"{HEAD} is not in the AKLR checkout")
    named = sorted(line.split(":", 1)[1] for line in found.stdout.splitlines())
    assert named == sorted([EPOCH, INIT, K3_COPIES]) and all(files.fullmatch(path) for path in named)
    sources = {path: git(AKLR, "show", f"{HEAD}:{path}") for path in named}
    assert all(names.search(text) for text in sources.values())
    assert [
        path for path, text in sources.items() if path != EPOCH and "on_weight_epoch_change" in text
    ] == []


def test_a_diff_of_both_and_a_diff_of_neither():
    both = plan([EPOCH, QWEN2_MOE, "docs/env.md"])
    assert selected(both) == (True, True, [])
    assert both["gates"]["g1"]["why"] == [f"weight_epoch: {EPOCH}"]
    assert both["gates"]["g2"]["why"] == [f"qwen2_moe_block: {QWEN2_MOE}"]
    neither = plan(NOT_RL)
    assert selected(neither) == (False, False, []) and neither["skipped"] is None
    assert neither["gates"]["g1"]["why"] == neither["gates"]["g2"]["why"] == []
    assert neither["changed_files"] == len(NOT_RL)
    assert f"{len(NOT_RL)} of {len(NOT_RL)} changed files match no RL gate rule" in neither["unmatched_note"]


def test_a_diff_of_neither_with_the_files_read():
    made = plan(NOT_RL, root=AKLR)
    assert selected(made) == (False, False, [])
    assert made["unmatched_note"].startswith(
        f"{len(NOT_RL)} of {len(NOT_RL)} changed files match no RL gate rule"
    )


# ------------------------------------------------------------------ labels and drafts


@pytest.mark.parametrize(("labels", "draft", "reason"), [
    (("ci:gpu",), False, "not labelled ci:rl:"),
    (("ci:gpu-direct",), False, "not labelled ci:rl:"),
    (("ci:rl", "bug"), False, "not labelled ci:gpu:"),
    ((), False, "not labelled ci:rl and ci:gpu:"),
    (BOTH, True, "a draft pull request is given no GPU work"),
    ((), True, "a draft pull request is given no GPU work"),
])  # fmt: skip
def test_no_gate_without_both_labels_or_for_a_draft(labels, draft, reason):
    files = [EPOCH, SELECTOR, BF16_SCHEMA]
    assert selected(plan(files)) == (True, True, [BF16_SCHEMA])
    made = plan(files, labels=labels, draft=draft)
    assert made["skipped"].startswith(reason) and made["draft"] is draft and made["labels"] == sorted(labels)
    assert selected(made) == (False, False, [])
    # what the diff matched is still told
    assert made["gates"]["g1"]["why"] == [f"weight_epoch: {EPOCH}"]


def test_the_local_docker_runners_label_stands_for_the_gpu_label():
    """ci.yaml gives a pull request a GPU for ci:gpu (SaFE) or ci:gpu-direct (Docker on the runner): either,
    beside ci:rl, selects the gates."""
    files = [EPOCH, SELECTOR, BF16_SCHEMA]
    for labels in (("ci:rl", "ci:gpu-direct"), ("ci:rl", "ci:gpu", "ci:gpu-direct")):
        made = plan(files, labels=labels)
        assert made["skipped"] is None and selected(made) == (True, True, [BF16_SCHEMA])


def test_labels_and_draft_as_a_workflow_gives_them(tmp_path, capsys):
    diff = tmp_path / "diff.txt"
    diff.write_text(f"./{EPOCH}\n\n  {EPOCH}  \ndocs/env.md\n")
    for flags, skipped in (
        (["--labels", '["ci:rl", "ci:gpu", "bug"]'], False),
        (["--labels", " ci:gpu , ci:rl "], False),
        (["--labels", "ci:rl,ci:gpu", "--draft", "false"], False),
        (["--labels", "ci:rl,ci:gpu", "--draft", "true"], True),
        (["--labels", "ci:rl,ci:gpu", "--draft"], True),
        (["--labels", "ci:rl"], True),
        ([], True),
    ):
        code, out, _err = main(capsys, "plan", "--diff-files", diff, *flags)
        made = json.loads(out)
        assert code == 0 and made["schema"] == "pr_rl_gates/plan/1" and made["changed_files"] == 2
        assert (made["skipped"] is not None) == skipped and made["gates"]["g1"]["run"] == (not skipped)
    assert list(json.loads(out)) == [
        "schema",
        "labels",
        "draft",
        "skipped",
        "gates",
        "changed_files",
        "unmatched_note",
    ]


# ------------------------------------------------------------------ the BF16 fused_moe schemas


def test_bf16_schema_by_its_path():
    assert selected(plan([BF16_SCHEMA])) == (False, True, [BF16_SCHEMA])
    assert plan([BF16_SCHEMA])["gates"]["moe_routing_check"]["why"] == [
        f"changed BF16 fused_moe schema: {BF16_SCHEMA}"
    ]
    # fp4 experts of fused_moe (G2 by its package, no check), a BF16 schema of another contract, a GEMM, a
    # source file of the package, a file that is not in a scenario's directory
    for path in (FP4_SCHEMA, ATTENTION_SCHEMA, GEMM_SCHEMA, BF16_REFERENCE, f"{BF16_DIR}/notes.json"):
        assert selected(plan([path]))[2] == [], path
    assert selected(plan([ATTENTION_SCHEMA, GEMM_SCHEMA])) == (False, False, [])


def test_bf16_schema_by_aklrs_own_files():
    made = plan([BF16_SCHEMA, FP4_SCHEMA, ATTENTION_SCHEMA, GEMM_SCHEMA], root=AKLR)
    assert selected(made) == (False, True, [BF16_SCHEMA])
    assert json.loads((AKLR / BF16_SCHEMA).read_text())["contract_id"] == f"{cli.BF16_OP}@1.0"
    assert cli.other_shape(BF16_SCHEMA, (AKLR / BF16_SCHEMA).read_text()) == {}


def test_bf16_schema_by_its_content(tmp_path):
    """Where the file can be read its contract decides: a fused_moe schema under a BF16 name is not one, a BF16
    one in fused_moe's package is, and one that is deleted or of another shape is named and not run."""
    misnamed = f"{BF16_DIR}/{BF16_SCENARIO}/00000000000000aa.json"
    misplaced = (
        f"{PROVIDER}/fused_moe/impls/flydsl/fused_moe_shuffled_16x16_model_dim2048/00000000000000bb.json"
    )
    wide = f"{BF16_DIR}/{BF16_SCENARIO.replace('model_dim2048', 'model_dim4096')}/00000000000000cc.json"
    deleted = f"{BF16_DIR}/{BF16_SCENARIO}/00000000000000dd.json"
    broken = f"{BF16_DIR}/{BF16_SCENARIO}/00000000000000ee.json"
    root = tree(tmp_path, {
        misnamed: schema_text("fused_moe@1.0"),
        misplaced: schema_text(),
        wide: schema_text(model_dim=4096),
        broken: "{not json",
    })  # fmt: skip
    made = plan([misnamed, misplaced, wide, deleted, broken], root=root)
    assert selected(made) == (False, True, [misplaced, broken])
    why = made["gates"]["moe_routing_check"]["why"]
    assert f"changed BF16 fused_moe schema: {misplaced}" in why and not any(misnamed in line for line in why)
    assert any(line.startswith("not checked, moe_routing_check.py is written for") and "{'model_dim': 4096}" in line
               and line.endswith(wide) for line in why)  # fmt: skip
    assert f"not checked, it is not in the checkout (deleted, or renamed away): {deleted}" in why
    # unread, the same paths are taken by their names: the other shape is still read off the scenario's
    assert selected(plan([misnamed, misplaced, wide, deleted]))[2] == sorted([misnamed, deleted])


def test_the_one_shape_is_moe_routing_checks():
    source = (ROOT / "gates" / "moe_routing_check.py").read_text()
    values = re.search(r"^D, INTER, E, TOPK = (\d+), (\d+), (\d+), (\d+)$", source, re.M)
    assert (
        dict(zip(("model_dim", "inter_dim", "n_experts", "topk"), map(int, values.groups())))
        == cli.MOE_CHECK_SHAPE
    )
    # and what the check does not load is why sglang-side code alone selects no schema
    assert (
        "aklr.plugins.aiter.provider.fused_moe_bf16.reference" in source
        and "aklr.plugins.sglang" not in source
    )


def test_schemas_when_only_code_changed(tmp_path):
    """The provider's code: every committed BF16 schema, which needs the checkout. sglang-side code: none."""
    first, second = (
        f"{BF16_DIR}/{BF16_SCENARIO}/{name}.json" for name in ("1111111111111111", "2222222222222222")
    )
    root = tree(tmp_path, {first: schema_text(), second: schema_text(), SELECTOR: "", QWEN2_MOE: "",
                           FP4_SCHEMA: schema_text("fused_moe@1.0")})  # fmt: skip
    made = plan([SELECTOR], root=root)
    assert selected(made) == (False, True, [first, second])
    assert made["gates"]["moe_routing_check"]["why"] == [
        f"committed BF16 fused_moe schema, the provider's code changed ({SELECTOR}): {path}"
        for path in (first, second)
    ]
    # a schema that changed with the code is told as changed, the other as committed
    assert plan([SELECTOR, second], root=root)["gates"]["moe_routing_check"]["why"] == [
        f"committed BF16 fused_moe schema, the provider's code changed ({SELECTOR}): {first}",
        f"changed BF16 fused_moe schema: {second}",
    ]
    unlisted = plan([SELECTOR])
    assert selected(unlisted) == (False, True, [])
    assert "not listed without --aklr-root" in unlisted["gates"]["moe_routing_check"]["why"][0]
    for sglang_side in (QWEN2_MOE, MOE_BLOCKS, MOE_TOPK, HOOK):
        made = plan([sglang_side], root=root)
        assert selected(made)[1:] == (True, []), sglang_side
        assert "does not load" in made["gates"]["moe_routing_check"]["why"][0]
    # a schema of fused_moe's fp4 experts is not the provider's code
    assert plan([FP4_SCHEMA], root=root)["gates"]["moe_routing_check"]["schemas"] == []


def test_aklrs_committed_bf16_schemas():
    assert selected(plan([SELECTOR], root=AKLR)) == (False, True, [BF16_SCHEMA])


# ------------------------------------------------------------------ the diff git gives


def git(repo: Path, *args: str) -> str:
    cmd = [
        "git",
        "-C",
        str(repo),
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@example.com",
        "-c",
        "commit.gpgsign=false",
    ]
    return subprocess.run([*cmd, *args], check=True, capture_output=True, text=True).stdout


def test_base_mode_on_a_repository(tmp_path, capsys):
    """Three dots: what the base gained after the branch left it is not the pull request's. A renamed file counts
    at its old path (a rule's) and its new one, and the head's files are read for the content rules."""
    repo = tree(
        tmp_path / "aklr", {EPOCH: "EPOCH = 0\n" * 20, QWEN2_MOE: "ROUTES = 1\n", "docs/env.md": "a\n"}
    )
    git(repo, "init", "-q")
    git(repo, "checkout", "-q", "-b", "main")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "base")
    git(repo, "checkout", "-q", "-b", "pr")
    moved, packed = f"{SGLANG}/epochs.py", f"{SGLANG}/layers/packed_proj/api.py"
    git(repo, "mv", EPOCH, moved)
    tree(repo, {packed: "weight_epoch.on_weight_epoch_change(refresh)\n", "docs/env.md": "b\n"})
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "the pull request")
    git(repo, "checkout", "-q", "main")
    tree(repo, {QWEN2_MOE: "ROUTES = 2\n"})
    git(repo, "commit", "-q", "-a", "-m", "the base moves on")
    git(repo, "checkout", "-q", "pr")
    assert "R100" in git(repo, "diff", "--name-status", "main...pr")  # git itself calls it a rename

    for head in (["--head", "pr"], []):
        code, out, _err = main(
            capsys, "plan", "--base", "main", *head, "--aklr-root", repo, "--labels", "ci:rl,ci:gpu"
        )
        made = json.loads(out)
        assert code == 0 and made["changed_files"] == 4
        assert made["gates"]["g1"] == {"run": True, "why": [f"weight_epoch_api (content): {packed}",
                                                            f"weight_epoch: {EPOCH}"]}  # fmt: skip
        assert selected(made) == (True, False, [])
        assert made["unmatched_note"].startswith("2 of 4 changed files match no RL gate rule")
    # two dots would have counted the base's own change
    assert QWEN2_MOE in git(repo, "diff", "--name-only", "main..pr")

    code, out, err = main(
        capsys, "plan", "--base", "no-such-ref", "--aklr-root", repo, "--labels", "ci:rl,ci:gpu"
    )
    assert code == 2 and out == "" and "no-such-ref" in err
    with pytest.raises(SystemExit) as usage:
        cli.main(["plan", "--base", "main"])
    assert usage.value.code == 2 and "--base needs --aklr-root" in capsys.readouterr().err


def test_plan_of_aklrs_bf16_rollout_range(capsys):
    """3b46035b2...c85915889 on AKLR's own history: three commits that add the provider's fused_moe_bf16 (its
    contract, reference and one FlyDSL schema, and its branch in fused_moe/selector.py), dense GEMM schemas, and
    Qwen3.5's gdn_decode_sliced and gated_attention_decode_bf16_cache (models/qwen3_5 code and Triton schemas).

    Expected: G2, by the seven changed files of the provider's fused_moe packages, and moe_routing_check.py on the
    one BF16 fused_moe schema the range adds, which is also every committed one. Not G1: the range touches neither
    the weight epoch, the hook nor the plugin's entry point, and none of its files names the weight-epoch API. The
    new kernels read sglang's own parameters at each call (fused_moe_bf16/contract.py:45-46), so they hold no copy
    an update would leave stale. The GEMM schemas, the GDN and attention decodes and the tests match no rule: no
    PR gate covers them."""
    for commit in (BASE, HEAD):
        if subprocess.run(["git", "-C", str(AKLR), "cat-file", "-e", f"{commit}^{{commit}}"]).returncode != 0:
            pytest.skip(f"{commit} is not in the AKLR checkout")
    code, out, _err = main(capsys, "plan", "--base", BASE, "--head", HEAD, "--aklr-root", AKLR, "--labels",
                           "ci:rl,ci:gpu")  # fmt: skip
    made = json.loads(out)
    assert code == 0 and made["skipped"] is None and made["changed_files"] == 39
    assert selected(made) == (False, True, [BF16_SCHEMA])
    assert made["gates"]["g1"]["why"] == []
    package = f"{PROVIDER}/fused_moe_bf16"
    assert made["gates"]["g2"]["why"] == [f"fused_moe_provider: {path}" for path in (
        SELECTOR, f"{package}/__init__.py", f"{package}/api.py", f"{package}/baseline.py", f"{package}/contract.py",
        BF16_SCHEMA, BF16_REFERENCE)]  # fmt: skip
    assert made["gates"]["moe_routing_check"]["why"] == [f"changed BF16 fused_moe schema: {BF16_SCHEMA}"]
    assert made["unmatched_note"].startswith("32 of 39 changed files match no RL gate rule")


# ------------------------------------------------------------------ the workflow's outputs


def test_github_output_and_the_plan_file(tmp_path, capsys, monkeypatch):
    output, diff = tmp_path / "github_output", tmp_path / "diff.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    diff.write_text("\n".join([EPOCH, BF16_SCHEMA]) + "\n")
    labelled = ["--diff-files", diff, "--labels", "ci:rl,ci:gpu"]
    code, out, _err = main(capsys, "plan", *labelled, "--out", tmp_path / "plan.json")
    assert code == 0 and json.loads((tmp_path / "plan.json").read_text()) == json.loads(out)
    assert output.read_text().splitlines() == [
        "run_g1=true", "run_g2=true", "run_g2_moe=true", f'moe_schemas=["{BF16_SCHEMA}"]', "any=true"]  # fmt: skip
    output.write_text("")
    assert main(capsys, "plan", *labelled, "--draft")[0] == 0
    assert output.read_text().splitlines() == [
        "run_g1=false", "run_g2=false", "run_g2_moe=false", "moe_schemas=[]", "any=false"]  # fmt: skip
    output.write_text("")
    diff.write_text(f"{MOE_BLOCKS}\n")
    assert main(capsys, "plan", *labelled)[0] == 0
    assert output.read_text().splitlines() == [
        "run_g1=false", "run_g2=true", "run_g2_moe=true", "moe_schemas=[]", "any=true"]  # fmt: skip


def test_diff_files_from_stdin(capsys, monkeypatch):
    import io

    monkeypatch.setattr(sys, "stdin", io.StringIO(f"{HOOK}\n"))
    code, out, _err = main(capsys, "plan", "--diff-files", "-", "--labels", "ci:rl,ci:gpu")
    assert code == 0 and selected(json.loads(out)) == (True, True, [])


# ------------------------------------------------------------------ the run

STAND_IN = """import json, os, sys
with open(os.environ["STAND_IN_LOG"], "a") as log:
    log.write(json.dumps({"argv": sys.argv, "gpu": os.environ.get("CUDA_VISIBLE_DEVICES")}) + "\\n")
fail = os.environ.get("STAND_IN_FAIL")
sys.exit(3 if fail and any(fail in arg for arg in sys.argv) else 0)
"""
SCHEMAS = tuple(
    f"{BF16_DIR}/{BF16_SCENARIO}/{name}.json" for name in ("1111111111111111", "2222222222222222")
)


@pytest.fixture
def pod(tmp_path, monkeypatch):
    """A pull request's checkout with two BF16 schemas, a pruned checkpoint, and the three gates as stand-ins that
    log their arguments and fail when STAND_IN_FAIL is part of one."""
    yaml = pytest.importorskip("yaml")
    recipe = yaml.safe_load((ROOT / "recipes" / "pruned_models" / "qwen35_35b_a3b_4layer.yaml").read_text())
    root = tree(tmp_path / "aklr", {
        **{path: schema_text() for path in SCHEMAS},
        "pruned/pruned_model.json": json.dumps({"recipe": recipe}),
        "full/config.json": "{}",
        "data.jsonl": "{}\n",
        "diff.txt": "\n".join([EPOCH, QWEN2_MOE, *SCHEMAS, "docs/env.md"]) + "\n",
    })  # fmt: skip
    scripts = {name: tmp_path / "stand_ins" / f"{name}.py" for name in cli.SCRIPTS}
    tree(tmp_path, {str(path.relative_to(tmp_path)): STAND_IN for path in scripts.values()})
    monkeypatch.setattr(cli, "SCRIPTS", scripts)
    log = tmp_path / "stand_in.log"
    monkeypatch.setenv("STAND_IN_LOG", str(log))
    monkeypatch.delenv("STAND_IN_FAIL", raising=False)
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)

    def argv(*more, diff=root / "diff.txt", labels="ci:rl,ci:gpu"):
        return ["run", "--diff-files", diff, "--aklr-root", root, "--labels", labels, "--out", tmp_path / "out",
                "--model-path", root / "pruned", "--data", root / "data.jsonl", "--work-dir", tmp_path / "work",
                *more]  # fmt: skip

    def calls():
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    return type("Pod", (), {"root": root, "out": tmp_path / "out", "work": tmp_path / "work", "scripts": scripts,
                            "argv": staticmethod(argv), "calls": staticmethod(calls)})  # fmt: skip


def value(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


def test_run_all_pass(pod, capsys):
    code, out, _err = main(capsys, *pod.argv("--aiter-mode", "stack", "--gpus", "2,5"))
    record = json.loads((pod.out / "pr_rl_gates.json").read_text())
    assert code == 0 and record["pass"] is True and record["schema"] == "pr_rl_gates/run/1"
    assert record["plan"]["gates"]["moe_routing_check"]["schemas"] == list(SCHEMAS)
    names = ["g1", "g2", *(f"moe_routing_check:{path}" for path in SCHEMAS)]
    assert [gate["name"] for gate in record["gates"]] == names
    for gate in record["gates"]:
        assert gate["rc"] == 0 and gate["wall_s"] >= 0 and Path(gate["out"]).parent.is_dir()
    assert json.loads(out.splitlines()[-1]) == {"pr_rl_gates": str(pod.out / "pr_rl_gates.json"), "pass": True,
                                                "skipped": None, "gates": dict.fromkeys(names, 0)}  # fmt: skip
    # one after another, each the gate's own script with its own result under --out
    g1, g2, first, second = (call["argv"] for call in pod.calls())
    assert [call["argv"] for call in pod.calls()] == [gate["cmd"][1:] for gate in record["gates"]]
    assert g1[0] == str(pod.scripts["g1"]) and g2[0] == str(pod.scripts["g2"])
    assert value(g1, "--out-json") == str(pod.out / "g1_weight_reload.json")
    assert value(g2, "--out-json") == str(pod.out / "g2_routing_replay.json")
    assert (value(g1, "--server-gpu"), value(g1, "--sender-gpu"), value(g2, "--server-gpu")) == (
        "2",
        "5",
        "2",
    )
    assert "--sender-gpu" not in g2 and value(g1, "--aiter-mode") == value(g2, "--aiter-mode") == "stack"
    assert value(g1, "--work-dir") == str(pod.work / "g1") and value(g2, "--work-dir") == str(pod.work / "g2")
    # the check, once a schema, on the server's GPU
    assert [call["gpu"] for call in pod.calls()][2:] == ["2", "2"]
    for call, path in zip((first, second), SCHEMAS):
        result = pod.out / "moe_routing_check" / BF16_SCENARIO / Path(path).name
        assert call == [str(pod.scripts["moe_routing_check"]), str(pod.root / path), str(result)]


@pytest.mark.parametrize("failing", ["g1.py", "g2.py", "2222222222222222.json", "1111111111111111.json"])
def test_run_goes_on_after_a_failing_gate(pod, capsys, monkeypatch, failing):
    monkeypatch.setenv("STAND_IN_FAIL", failing)
    code, _out, _err = main(capsys, *pod.argv())
    record = json.loads((pod.out / "pr_rl_gates.json").read_text())
    assert code == 1 and record["pass"] is False and len(pod.calls()) == 4
    failed = [gate["name"] for gate in record["gates"] if gate["rc"] != 0]
    assert len(failed) == 1 and [gate["rc"] for gate in record["gates"]].count(3) == 1
    assert failed[0].endswith(failing) or failed[0] == failing.removesuffix(".py")


def test_run_of_a_gate_whose_script_is_missing_fails_that_gate_alone(pod, capsys):
    pod.scripts["g1"].unlink()
    code, _out, _err = main(capsys, *pod.argv())
    record = json.loads((pod.out / "pr_rl_gates.json").read_text())
    assert code == 1 and [gate["rc"] == 0 for gate in record["gates"]] == [False, True, True, True]
    assert len(pod.calls()) == 3


def test_run_dry_run_prints_the_commands(pod, capsys):
    code, out, _err = main(capsys, *pod.argv("--dry-run", "--port", "31000", "--measured-dir", "/m/schemas",
                                              "--g1-arg=--num-prompts", "--g1-arg=8", "--g2-arg=--slack",
                                              "--g2-arg=0.05"))  # fmt: skip
    assert code == 0 and pod.calls() == [] and not pod.out.exists() and not pod.work.exists()
    lines = [line.removeprefix("[pr-rl-gates] ") for line in out.splitlines()]
    python, pruned, data = sys.executable, pod.root / "pruned", pod.root / "data.jsonl"
    # the pruned checkpoint's servers get its recipe's engine arguments
    engine = "--server-arg=--max-mamba-cache-size --server-arg=1119"
    assert lines == [
        f"g1: {python} {pod.scripts['g1']} --model-path {pruned} --data {data} --work-dir {pod.work / 'g1'} "
        f"--out-json {pod.out / 'g1_weight_reload.json'} --server-gpu 0 --sender-gpu 1 --port 31000 "
        f"--measured-dir /m/schemas {engine} --num-prompts 8",
        f"g2: {python} {pod.scripts['g2']} --model-path {pruned} --data {data} --work-dir {pod.work / 'g2'} "
        f"--out-json {pod.out / 'g2_routing_replay.json'} --server-gpu 0 --port 31000 "
        f"--measured-dir /m/schemas {engine} --slack 0.05",
        *(f"moe_routing_check:{path}: CUDA_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0 {python} "
          f"{pod.scripts['moe_routing_check']} {pod.root / path} "
          f"{pod.out / 'moe_routing_check' / BF16_SCENARIO / Path(path).name}" for path in SCHEMAS),
    ]  # fmt: skip


def test_run_commands_are_the_gates_own_arguments(pod, monkeypatch):
    """The commands through the gates' own parsers; G1 on the full-size model takes no pruned-model arguments."""
    from rl_e2e.gates import gate_g1_weight_reload, gate_g2_routing_replay

    args = cli.parse_args([str(arg) for arg in pod.argv("--g1-model-path", pod.root / "full", "--aiter-mode", "stack",
                                                         "--g1-arg=--min-shift", "--g1-arg=0.1")])  # fmt: skip
    made = cli.build_plan(cli.changed_files(args), labels=list(BOTH), draft=False, root=args.aklr_root)
    g1, g2, *checks = cli.gate_steps(made, args)
    monkeypatch.setattr(sys, "argv", g1["cmd"][1:])
    parsed = gate_g1_weight_reload.parse_args()
    assert (parsed.model_path, parsed.server_arg, parsed.min_shift) == (str(pod.root / "full"), [], 0.1)
    assert (parsed.server_gpu, parsed.sender_gpu, parsed.aiter_mode, parsed.port) == (0, 1, "stack", 30099)
    monkeypatch.setattr(sys, "argv", g2["cmd"][1:])
    parsed = gate_g2_routing_replay.parse_args()
    assert (parsed.model_path, parsed.data) == (str(pod.root / "pruned"), str(pod.root / "data.jsonl"))
    assert parsed.server_arg == ["--max-mamba-cache-size", "1119"] and parsed.out_json == g2["out"]
    # moe_routing_check.py reads sys.argv[1] and [2]
    assert [len(check["cmd"]) for check in checks] == [4, 4]


def test_run_with_nothing_selected(pod, capsys, tmp_path):
    (tmp_path / "docs.txt").write_text("docs/env.md\n")
    for flags in (pod.argv(diff=tmp_path / "docs.txt"), pod.argv(labels="ci:rl"), pod.argv("--draft")):
        code, out, _err = main(capsys, *flags)
        record = json.loads((pod.out / "pr_rl_gates.json").read_text())
        assert code == 0 and record["gates"] == [] and record["pass"] is True and pod.calls() == []
    assert record["plan"]["skipped"] == "a draft pull request is given no GPU work"
    assert "[pr-rl-gates] skipped: a draft pull request is given no GPU work" in out


def test_run_refuses_what_it_cannot_start(pod, capsys, tmp_path):
    base = ["run", "--diff-files", pod.root / "diff.txt", "--labels", "ci:rl,ci:gpu", "--out", pod.out]
    for flags, missing in (
        ([*base, "--aklr-root", pod.root], "--model-path (or --g1-model-path), for g1"),
        ([*base, "--aklr-root", pod.root, "--model-path", pod.root / "pruned"], "--data, for g1 and g2"),
        ([*pod.argv(), "--gpus", "0"], "--gpus a,b"),
        ([*base, "--model-path", pod.root / "pruned", "--data", pod.root / "data.jsonl"], "--aklr-root"),
    ):
        code, out, err = main(capsys, *flags)
        assert code == 2 and missing in err and pod.calls() == [] and not pod.out.exists(), missing
