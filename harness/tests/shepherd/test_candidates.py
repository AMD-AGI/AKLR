"""Exercise candidate listing through its CLI on a scratch Git repository."""

import json
import subprocess
import sys
from pathlib import Path

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "automations/shepherd/skills/optimize-and-deliver-kernels/scripts/candidate.py"
)
NOT_A_SCHEMA = "not a schema: a JSON object whose kernel is an object"
CONFIG = """
policy:
  strategies:
    - type: manual
      schemas: [aklr/plugins/aiter/provider/gemm/impls/flydsl/manual/a.json, aklr/plugins/aiter/provider/gemm/impls/flydsl/gone/a.json]
    - type: kernel-less
  allowed_ops: [gemm, moe]
  backends: [flydsl, triton]
"""
SCHEMAS = {
    "aklr/plugins/aiter/provider/gemm/impls/flydsl/manual/a.json": {"kernel": {"sources": ["k.py"]}},
    "aklr/plugins/aiter/provider/gemm/impls/triton/empty/a.json": {
        "kernel": {"language": "triton", "sources": []}
    },
    "aklr/plugins/aiter/provider/gemm/impls/hip/empty/a.json": {"kernel": None},
    "aklr/plugins/aiter/provider/gemm/impls/flydsl/served/a.json": {"kernel": {"sources": ["k.py"]}},
    "aklr/plugins/aiter/provider/norm/impls/flydsl/empty/a.json": {"kernel": None},
}


def listed(tmp_path, commit, campaigns, **more):
    (tmp_path / "ledger.json").write_text(json.dumps({"state": {"campaigns": campaigns, **more}}))
    command = ["list", "--config", "config.yaml", "--commit", commit, "--ledger", "ledger.json"]
    result = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), *command],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout)


def test_candidates_follow_strategies_filters_and_the_ledger(tmp_path):
    for path, schema in SCHEMAS.items():
        (tmp_path / path).parent.mkdir(parents=True)
        (tmp_path / path).write_text(json.dumps(schema))
    # One unreadable file on main must not hide the other candidates.
    for name, text in (("broken", "{broken"), ("list", "[]"), ("text", '{"kernel": "x"}')):
        (tmp_path / f"aklr/plugins/aiter/provider/gemm/impls/flydsl/{name}").mkdir()
        (tmp_path / f"aklr/plugins/aiter/provider/gemm/impls/flydsl/{name}/a.json").write_text(text)
    (tmp_path / "config.yaml").write_text(CONFIG)
    git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "aklr"], check=True)
    subprocess.run([*git, "commit", "-qm", "schemas"], check=True)
    head = subprocess.run(
        [*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    first = listed(tmp_path, head, [])
    assert [(c["path"], c["strategy"]) for c in first["candidates"]] == [
        ("aklr/plugins/aiter/provider/gemm/impls/flydsl/manual/a.json", "manual"),
        ("aklr/plugins/aiter/provider/gemm/impls/triton/empty/a.json", "kernel-less"),
    ]
    assert {s["path"]: s["reason"] for s in first["skipped"]} == {
        "aklr/plugins/aiter/provider/gemm/impls/flydsl/broken/a.json": NOT_A_SCHEMA,
        "aklr/plugins/aiter/provider/gemm/impls/flydsl/gone/a.json": "missing at this commit",
        "aklr/plugins/aiter/provider/gemm/impls/flydsl/list/a.json": NOT_A_SCHEMA,
        "aklr/plugins/aiter/provider/gemm/impls/flydsl/text/a.json": NOT_A_SCHEMA,
        "aklr/plugins/aiter/provider/gemm/impls/hip/empty/a.json": "language not in policy.backends",
        "aklr/plugins/aiter/provider/norm/impls/flydsl/empty/a.json": "op not in policy.allowed_ops",
    }

    manual, empty = first["candidates"]

    def reasons(*campaigns):
        result = listed(tmp_path, head, [{"id": "c", "schema_path": manual["path"], **c} for c in campaigns])
        skipped = {s["path"]: s["reason"] for s in result["skipped"]}
        kept = {c["path"]: c.get("skip_regimes") for c in result["candidates"]}
        return skipped.get(manual["path"]), kept

    ended = {"phase": "ended", "input_sha256": manual["input_sha256"]}
    assert reasons({"phase": "pr_open", "regime": "small"})[0] == "campaign c is undelivered"
    assert reasons({**ended, "outcome": "merged"})[0] == "already delivered by campaign c"
    # The input changed since: a candidate again. A cooldown that passed lifts; an unreadable one does not.
    past = {**ended, "outcome": "failed", "cooldown_until": "2000-01-01T00:00:00+00:00"}
    for again in ({**ended, "outcome": "merged", "input_sha256": "other"}, past):
        assert reasons(again) == (None, {manual["path"]: None, empty["path"]: None}), again
    for cooldown in ("2100-01-01T00:00:00+00:00", "soon"):
        assert reasons({**past, "cooldown_until": cooldown})[0].startswith("cooldown until"), cooldown
    # A campaign of one regime closes that regime only.
    reason, kept = reasons({**ended, "outcome": "merged", "regime": "small"})
    assert reason is None and kept[manual["path"]][0]["regime"] == "small"
    # A blocked contract blocks the whole op until its key changes.
    block = {"contract": "gemm@1.0", "op": "gemm", "lifts_when_changed": manual["contract_key"]}
    assert listed(tmp_path, head, [], blocked_contracts=[block])["candidates"] == []
    block["lifts_when_changed"] = {**manual["contract_key"], "runtime_revision": "older"}
    assert len(listed(tmp_path, head, [], blocked_contracts=[block])["candidates"]) == 2
    # A measurement update under impls/ does not lift a block; a change of the op's code does.
    (tmp_path / "aklr/plugins/aiter/provider/gemm/impls/flydsl/served/a.json").write_text("{}")
    (tmp_path / "aklr/plugins/aiter/provider/gemm/op.py").write_text("x")
    for added, same in (
        ("aklr/plugins/aiter/provider/gemm/impls", True),
        ("aklr/plugins/aiter/provider/gemm/op.py", False),
    ):
        subprocess.run([*git, "add", added], check=True)
        subprocess.run([*git, "commit", "-qm", added], check=True)
        key = listed(tmp_path, "HEAD", [])["candidates"][0]["contract_key"]
        assert (key == manual["contract_key"]) is same, added
    assert (
        subprocess.run(
            [
                sys.executable,
                "-I",
                str(SCRIPT),
                "list",
                "--config",
                "config.yaml",
                "--commit",
                "nope",
                "--ledger",
                "ledger.json",
            ],
            cwd=tmp_path,
        ).returncode
        == 2
    )


def test_a_schema_whose_workloads_all_have_a_sibling_kernel_is_not_kernel_less(tmp_path):
    one, two = {"axes": {"m": 1}}, {"axes": {"m": 2}}
    schemas = {
        "kernel": {
            "kernel": {"sources": ["k.py"]},
            "workloads": [{**one, "speedup": 2.0, "accuracy": "passed"}],
        },
        "served": {"kernel": None, "workloads": [one]},
        "partly": {"kernel": None, "workloads": [one, two]},
    }
    directory = tmp_path / "aklr/plugins/aiter/provider/gemm/impls/flydsl/name"
    directory.mkdir(parents=True)
    for name, schema in schemas.items():
        (directory / f"{name}.json").write_text(json.dumps(schema))
    (tmp_path / "config.yaml").write_text(CONFIG)
    git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "aklr"], check=True)
    subprocess.run([*git, "commit", "-qm", "schemas"], check=True)
    result = listed(tmp_path, "HEAD", [])
    kernel_less = [c["path"] for c in result["candidates"] if c["strategy"] == "kernel-less"]
    assert kernel_less == ["aklr/plugins/aiter/provider/gemm/impls/flydsl/name/partly.json"]


def test_a_manual_schema_is_kept_wherever_its_strategy_stands(tmp_path):
    path = "aklr/plugins/aiter/provider/gemm/impls/flydsl/name/a.json"
    (tmp_path / path).parent.mkdir(parents=True)
    (tmp_path / path).write_text(json.dumps({"kernel": {"sources": ["k.py"]}}))
    (tmp_path / "config.yaml").write_text(
        f"policy:\n  strategies:\n    - type: kernel-less\n    - type: manual\n      schemas: [{path}]\n"
        "  allowed_ops: [all]\n  backends: [flydsl]\n"
    )
    git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "aklr"], check=True)
    subprocess.run([*git, "commit", "-qm", "schemas"], check=True)
    assert [(c["path"], c["strategy"]) for c in listed(tmp_path, "HEAD", [])["candidates"]] == [
        (path, "manual")
    ]


def test_roofline_takes_kernels_by_time_over_the_roofline_times_the_target_models_calls(tmp_path):
    """A bf16 GEMM of n=128, k=512 has its roofline at the timer's floor, 4.1 µs. A workload's gap is its
    published time, or the baseline's where faster, over that, counted when at least min_gap_us and once per
    call of the target models; the most first, after the kernel-less candidates."""

    def gemm(*workloads, kernel=True, contract="gemm@1.0"):
        tensor = {"dtype": "bfloat16"}
        return {
            "contract_id": contract,
            "axes": {
                "m": {"type": "var"},
                "n": {"type": "const", "value": 128},
                "k": {"type": "const", "value": 512},
            },
            "attrs": {},
            "inputs": {"a": {**tensor, "shape": ["m", "k"]}, "b": {**tensor, "shape": ["n", "k"]}},
            "outputs": {"out": {**tensor, "shape": ["m", "n"]}},
            "layout_variants": {"by_name": {"row_major": {}}},
            "kernel": {"sources": ["k.py"] if kernel else []},
            "workloads": [
                {"axes": {"m": m}, "accuracy": "passed", "speedup": speedup, "microseconds": us}
                for m, us, speedup in workloads
            ],
        }

    schemas = {
        "often": gemm((1, 7.1, 2.0)),  # 3 µs over, 61 calls
        "far": gemm(
            (1, 54.1, 2.0), (2, 5.1, 2.0)
        ),  # 50 µs over, 2 calls of each model; 1 µs over: not counted
        "slow": gemm((1, 20.2, 0.5)),  # the baseline serves it in 10.1 µs: 6 µs over
        "near": gemm((1, 5.1, 2.0)),  # 1 µs over
        "unpublished": gemm((1, None, 2.0)),
        "attention": gemm((1, 54.1, 2.0), contract="unified_attention@1.0"),
        "uncalled": gemm((1, 54.1, 2.0)),
        "empty": gemm((4, None, 2.0), kernel=False),
    }
    for name, schema in schemas.items():
        path = tmp_path / f"aklr/plugins/aiter/provider/gemm/impls/flydsl/{name}/a.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(schema))
    tables = {
        "kimi-k3": {
            "often": {"m=1": 61},
            "far": {"m=1": 2, "m=2": 2},
            "slow": {"m=1": 1},
            "empty": {"m=4": 1},
        }
        | dict.fromkeys(("near", "unpublished", "attention"), {"m=1": 1}),
        "glm-5.2": {"far": {"m=1": 2}},
    }
    (tmp_path / "harness/automations/shepherd/models").mkdir(parents=True)
    for model, calls in tables.items():
        (tmp_path / f"harness/automations/shepherd/models/{model}.json").write_text(
            json.dumps({"model": model, "per": "forward pass", "calls": calls})
        )
    git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "aklr", "harness"], check=True)
    subprocess.run([*git, "commit", "-qm", "schemas"], check=True)

    def found(target_models):
        (tmp_path / "config.yaml").write_text(
            "policy:\n  strategies:\n    - type: roofline\n      min_gap_us: 2\n    - type: kernel-less\n"
            f"  allowed_ops: [all]\n  backends: [flydsl]\n  target_models: {target_models}\n"
        )
        result = listed(tmp_path, "HEAD", [])
        return (
            [(c["path"].split("/")[7], c["strategy"], c.get("gap_us")) for c in result["candidates"]],
            {s["path"].split("/")[7]: s["reason"] for s in result["skipped"]},
        )

    candidates, skipped = found("[all]")
    assert candidates == [
        ("empty", "kernel-less", None),
        ("far", "roofline", 200.0),
        ("often", "roofline", 183.0),
        ("slow", "roofline", 6.0),
    ]
    assert skipped == {
        "near": "roofline: no workload a target model calls is min_gap_us over",
        "unpublished": "roofline: no published time",
        "attention": "roofline: no cost formula for unified_attention",
        "uncalled": "roofline: no workload a target model calls is min_gap_us over",
    }
    candidates, skipped = found("[kimi-k3]")
    assert candidates[:3] == [
        ("empty", "kernel-less", None),
        ("often", "roofline", 183.0),
        ("far", "roofline", 100.0),
    ]
    assert skipped["uncalled"] == "no model in policy.target_models calls it"
    assert found("[glm-5.2]")[0] == [("far", "roofline", 100.0)]
    (tmp_path / "config.yaml").write_text(
        "policy:\n  strategies:\n    - type: roofline\n  allowed_ops: [all]\n  backends: [flydsl]\n"
    )
    command = [sys.executable, "-I", str(SCRIPT), "list", "--config", "config.yaml", "--commit", "HEAD"]
    failed = subprocess.run(
        [*command, "--ledger", "ledger.json"], cwd=tmp_path, capture_output=True, text=True
    )
    assert failed.returncode == 2 and "min_gap_us is a positive number, not None" in failed.stderr


def test_an_open_request_lists_what_it_names_and_selects_with_its_issue(tmp_path):
    ops = "aklr/plugins/aiter/provider"
    named, other = (f"{ops}/gemm/impls/flydsl/{name}/a.json" for name in ("named", "other"))
    empty, norm = (f"{ops}/{op}/impls/flydsl/empty/a.json" for op in ("gemm", "norm"))
    for path in (named, other, empty, norm):
        (tmp_path / path).parent.mkdir(parents=True)
        # A request names its schema as a manual strategy does: a kernel does not drop it.
        kernel = {"sources": [] if path in (empty, norm) else ["k.py"]}
        (tmp_path / path).write_text(json.dumps({"kernel": kernel}))
    (tmp_path / "state/requests").mkdir(parents=True)
    kernel_less = {"strategies": [{"type": "kernel-less"}]}
    for request in (
        {"issue": 7, "schemas": [named], "selection": {**kernel_less, "allowed_ops": ["gemm"]}},
        {"issue": 8, "schemas": [other], "stopped_at": "2026-01-01T00:00:00+00:00"},
        {"issue": 9, "schemas": [other], "closed_at": "2026-01-01T00:00:00+00:00"},
        # What an earlier request already asked for stays that request's.
        {"issue": 10, "schemas": [], "selection": kernel_less},
    ):
        (tmp_path / f"state/requests/{request['issue']}.json").write_text(json.dumps(request))
    git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "aklr"], check=True)
    subprocess.run([*git, "commit", "-qm", "schemas"], check=True)

    def found(allowed_ops):
        # No standing strategy: only the requests admit.
        (tmp_path / "config.yaml").write_text(
            f"execution: {{state_dir: {tmp_path}/state}}\n"
            f"policy: {{allowed_ops: {allowed_ops}, backends: [flydsl]}}\n"
        )
        result = listed(tmp_path, "HEAD", [])
        return (
            [(c["path"], c["strategy"], c["issue"]) for c in result["candidates"]],
            {(s["path"], s["issue"]): s["reason"] for s in result["skipped"]},
        )

    assert found("[all]") == (
        [(empty, "kernel-less", 7), (named, "issue", 7), (norm, "kernel-less", 10)],
        {(norm, 7): "op not in the request's allowed_ops"},
    )
    # A request narrows the policy and never widens it.
    assert found("[gemm]") == (
        [(empty, "kernel-less", 7), (named, "issue", 7)],
        {(norm, 7): "op not in policy.allowed_ops", (norm, 10): "op not in policy.allowed_ops"},
    )
    for request in tmp_path.glob("state/requests/*.json"):
        request.unlink()
    assert found("[all]") == ([], {})
