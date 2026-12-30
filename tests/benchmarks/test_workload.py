# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The workload interface, on fake checkouts, servers and clients."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from e2e_perf import model_config
from e2e_perf.runtime import switches
from workload import __main__ as cli
from workload import definition, measure, served, version

from tests.benchmarks import fake_serving

ROOT = Path(__file__).parents[2]
WORKLOAD = "dsv41flash-fp4-tp4/mi355x/sglang/8k1k"
KERNEL = "aklr/plugins/sglang/models/toy/impls/triton/toy_n8/0123456789abcdef.json"
KERNEL_HASH = version.kernel_hash(
    {"entry_point": "k.py::run", "sources": [{"path": "k.py", "content": "new"}]}
)
SERVED = (
    f"W [aklr op] pid=7 contract=toy@1.0 scenario=toy_n8 point=n=8, m=2 result=served "
    f"kernel=triton:toy_n8:{KERNEL_HASH} reason=-"
)
FALLBACK = "W [aklr op] pid=7 contract=toy@1.0 scenario=toy_n8 point=n=9, m=2 result=fallback kernel=- reason=not_measured"


def write_json(path: Path, value) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


def schema(measured=False, source="new") -> dict:
    workload = {"axes": {"n": 8}, **({"accuracy": "passed", "speedup": 1.5} if measured else {})}
    kernel = {"entry_point": "k.py::run", "sources": [{"path": "k.py", "content": source}]}
    return {"contract_id": "toy@1.0", "name": "toy_n8", "workloads": [workload], "kernel": kernel}


def make_checkout(root: Path) -> Path:
    """An AKLR checkout with the packages its entry points name, and one unmeasured kernel."""
    for package in (
        "aklr",
        "aklr/plugins",
        "aklr/plugins/sglang",
        "aklr/plugins/aiter",
        "aklr/plugins/aiter/provider",
    ):
        (root / package).mkdir(parents=True)
        (root / package / "__init__.py").write_text("def register(): pass\ndef provider(): pass\n")
    (root / "pyproject.toml").write_text(
        '[project]\nname = "aklr"\ndependencies = ["pytest>=1"]\n'
        '[project.entry-points."sglang.srt.plugins"]\naklr = "aklr.plugins.sglang:register"\n'
        '[project.entry-points."aiter.plugins"]\naklr = "aklr.plugins.aiter.provider:provider"\n'
    )
    (root / "stack.json").write_text((ROOT / "stack.json").read_text())
    write_json(root / KERNEL, schema())
    return root


@pytest.fixture
def versions(tmp_path):
    """Version files: `old` without new kernels, `new` with one and its measurements."""
    write_json(tmp_path / "measured" / KERNEL, schema(measured=True))
    old = {"checkout": str(make_checkout(tmp_path / "old"))}
    new = {
        "checkout": str(make_checkout(tmp_path / "new")),
        "measured": str(tmp_path / "measured"),
        "new_kernels": [KERNEL],
    }
    return {"old": write_json(tmp_path / "old.json", old), "new": write_json(tmp_path / "new.json", new)}


@pytest.fixture
def host(tmp_path, monkeypatch):
    fake = fake_serving.install(tmp_path / "host", monkeypatch)
    load_recipe = model_config.load_recipe

    def quick_recipe(group):
        recipe = load_recipe(group)
        recipe["runtime"].update(ready_timeout_s=30, poll_s=0.05)
        recipe["launch"]["env"]["FAKE_SERVER"] = json.dumps(fake.server_options)
        return recipe

    fake.server_options = {"trace": [SERVED, FALLBACK]}
    monkeypatch.setattr("e2e_perf.plan.load_recipe", quick_recipe)
    return fake


def run(tmp_path, command, *args):
    """(exit code, results.json or None) of one command at concurrency 48."""
    out = tmp_path / "out"
    code = cli.main(
        [command, "--workload", WORKLOAD, "--concurrency", "48", "--out", str(out), *map(str, args)]
    )
    results = out / "results.json"
    return code, json.loads(results.read_text()) if results.exists() else None


# The definition and what may be changed in it.


def test_show_prints_the_recipes_launch_with_aklr_on(capsys):
    assert cli.main(["show", "--workload", WORKLOAD]) == 0
    shown = json.loads(capsys.readouterr().out)
    (group,) = model_config.groups(model_config.load_config(), "dsv41flash-fp4-tp4", "sglang")
    recipe = model_config.load_recipe(group)
    assert shown["launch"]["command"] == recipe["launch"]["command"]
    assert shown["launch"]["env"] == {**recipe["launch"]["env"], **switches("sglang", "enabled")}
    assert shown["parameters"]["concurrency"] == [1, 2, 8, 16, 48]
    assert shown["parameters"]["overrides"] == {}
    assert shown["definition"]["workloads"][0]["isl"] == 8192


@pytest.mark.parametrize(
    "args, message",
    [
        (["--workload", "nope"], WORKLOAD),
        (["--workload", WORKLOAD, "--concurrency", "49"], "1, 2, 8, 16, 48"),
    ],
)
def test_an_unknown_workload_or_concurrency_is_refused_with_the_known_ones(capsys, args, message):
    assert cli.main(["show", *args]) == cli.EXIT_CODES["refused"]
    assert message in capsys.readouterr().err


def show_overrides(tmp_path, capsys, overrides, grant):
    checkout = make_checkout(tmp_path / "checkout")
    path = write_json(tmp_path / "version.json", {"checkout": str(checkout), "overrides": overrides})
    args = ["show", "--workload", WORKLOAD, "--version", str(path)]
    if grant is not None:
        args += ["--grant", str(write_json(tmp_path / "grant.json", grant))]
    code = cli.main(args)
    captured = capsys.readouterr()
    return code, captured.err if code else json.loads(captured.out)["launch"]


def test_granted_overrides_change_only_what_they_name(tmp_path, capsys):
    grant = {
        "arguments": {
            "mem-fraction-static": ["0.88", "0.9"],
            "chunked-prefill-size": ["8192"],
            "disable-radix-cache": ["on", "off"],
        },
        "env": {"SGLANG_USE_ROCM700A": ["1"]},
    }
    overrides = {
        "mem-fraction-static": "0.9",
        "chunked-prefill-size": "8192",
        "disable-radix-cache": "off",
        "SGLANG_USE_ROCM700A": "1",
    }
    code, launch = show_overrides(tmp_path, capsys, overrides, grant)
    assert code == 0
    command = launch["command"]
    assert command[command.index("--mem-fraction-static") + 1] == "0.9"
    assert command[-2:] == ["--chunked-prefill-size", "8192"]
    assert "--disable-radix-cache" not in command and "--watchdog-timeout" in command
    assert launch["env"]["SGLANG_USE_ROCM700A"] == "1"


@pytest.mark.parametrize(
    "overrides, grant, message",
    [
        ({"mem-fraction-static": "0.9"}, None, "not granted"),
        ({"mem-fraction-static": "0.95"}, {"arguments": {"mem-fraction-static": ["0.9"]}}, "0.9"),
        ({"NEW_ENV": "1"}, {"arguments": {"mem-fraction-static": ["0.9"]}}, "not granted"),
        ({}, {"arguments": {"model-path": ["/other"]}}, "model-path"),
        ({}, {"arguments": {"tp": ["8"]}}, "tp"),
        ({}, {"env": {"AKLR_DISABLE": ["1"]}}, "AKLR_DISABLE"),
        ({}, {"environment": {}}, "environment"),
    ],
)
def test_an_override_outside_the_grant_is_refused(tmp_path, capsys, overrides, grant, message):
    code, error = show_overrides(tmp_path, capsys, overrides, grant)
    assert code == cli.EXIT_CODES["refused"]
    assert message in error


# Versions.


def test_a_kernel_hash_is_the_one_aklr_logs():
    spec = pytest.importorskip("aklr.core.contract.spec")
    path = next((ROOT / "aklr/plugins/sglang/models/deepseek_v41/impls/triton").glob("*/*.json"))
    kernel = json.loads(path.read_text())["kernel"]
    assert version.kernel_hash(kernel) == spec.KernelSpec.model_validate(kernel).content_hash[:12]


def test_a_version_replaces_the_installed_aklr_and_its_entry_points(tmp_path, versions):
    installed = version.load(versions["old"], "A").link(tmp_path / "installed")
    selected = version.load(versions["new"], "B")
    path = selected.link(tmp_path / "links")
    loaded = version.loaded(selected, "sglang", {"PYTHONPATH": f"{path}:{installed}"})
    checkout = tmp_path / "new"
    assert loaded["aklr"] == str(checkout / "aklr/__init__.py")
    assert loaded["entry_points"] == {
        "sglang.srt.plugins": str(checkout / "aklr/plugins/sglang/__init__.py"),
        "aiter.plugins": str(checkout / "aklr/plugins/aiter/provider/__init__.py"),
    }
    with pytest.raises(RuntimeError, match="loads AKLR from"):
        version.loaded(selected, "sglang", {"PYTHONPATH": f"{installed}:{path}"})


def test_a_version_loads_its_copies_of_installed_packages(tmp_path, versions):
    for directory, text in (("site/engine", "x = 1\n"), ("packages/engine", "x = 2\n")):
        (tmp_path / directory).mkdir(parents=True)
        (tmp_path / directory / "__init__.py").write_text(text)
    data = json.loads(versions["old"].read_text())
    write_json(versions["old"], {**data, "packages": {"engine": "packages/engine"}})
    selected = version.load(versions["old"], "A")
    path, site = selected.link(tmp_path / "links"), tmp_path / "site"
    loaded = version.loaded(selected, "sglang", {"PYTHONPATH": f"{path}:{site}"})
    assert loaded["packages"] == {"engine": str(path / "engine")}
    assert len(selected.identity()["packages"]["engine"]) == 64
    with pytest.raises(RuntimeError, match="loads engine from"):
        version.loaded(selected, "sglang", {"PYTHONPATH": f"{site}:{path}"})
    for packages in ({"aklr": "packages/engine"}, {"engine": "packages/missing"}):
        write_json(versions["old"], {**data, "packages": packages})
        with pytest.raises(definition.Refused, match="no package to replace"):
            version.load(versions["old"], "A")


def test_a_version_whose_dependencies_the_image_lacks_is_refused(tmp_path, versions):
    project = tmp_path / "new" / "pyproject.toml"
    project.write_text(project.read_text().replace("pytest>=1", "pytest>=9999"))
    selected = version.load(versions["new"], "A")
    with pytest.raises(RuntimeError, match="pytest>=9999"):
        version.loaded(selected, "sglang", {"PYTHONPATH": str(selected.link(tmp_path / "links"))})


def test_a_version_records_its_sources_and_measurements(tmp_path, versions):
    before = version.load(versions["new"], "A").identity()
    (tmp_path / "new/aklr/__init__.py").write_text("changed = 1\n")
    after = version.load(versions["new"], "A").identity()
    assert before["measured_digest"] == after["measured_digest"] and len(before["measured_digest"]) == 64
    assert before["aklr_digest"] != after["aklr_digest"]


def remove_measurement(root):
    (root / "measured" / KERNEL).unlink()


def leave_unmeasured(root):
    write_json(root / "measured" / KERNEL, schema())


def measure_another_kernel(root):
    write_json(root / "measured" / KERNEL, schema(measured=True, source="other"))


def measure_a_missing_kernel(root):
    write_json(root / "measured" / KERNEL.replace("0123", "4567"), schema(measured=True))


def use_another_image(root):
    stack = json.loads((root / "new/stack.json").read_text())
    write_json(root / "new/stack.json", {**stack, "sglang_image": "other@sha256:" + "0" * 64})


@pytest.mark.parametrize(
    "change, message",
    [
        (remove_measurement, "no measured schema"),
        (leave_unmeasured, "no measured schema"),
        (measure_another_kernel, "another kernel"),
        (measure_a_missing_kernel, "does not hold"),
        (use_another_image, "sglang_image"),
    ],
)
def test_a_version_that_would_silently_serve_something_else_is_refused(
    tmp_path, versions, host, capsys, change, message
):
    change(tmp_path)
    for command in ("measure", "profile", "served"):
        code, results = run(tmp_path, command, "--version", versions["new"])
        assert (code, results) == (cli.EXIT_CODES["refused"], None)
        assert message in capsys.readouterr().err
    assert host.servers == []


# Measuring.


def test_two_versions_alternate_on_their_own_servers(tmp_path, versions, host):
    old, fast, faster, older = ({"total_token_throughput": 4000.0 + step} for step in (0, 800, 880, 40))
    host.set_client(old, fast, faster, older)
    code, results = run(
        tmp_path, "measure", "--version", versions["old"], "--version", versions["new"], "--repeats", "2"
    )
    assert (code, results["outcome"], results["error"]) == (0, "measured", None)
    assert [repetition["version"] for repetition in results["repetitions"]] == ["A", "B", "B", "A"]
    point = results["repetitions"][1]["points"][0]
    assert point["raw"]["total_token_throughput"] == 4800.0 and point["raw"]["p90_ttft_ms"] == 500.0
    # the served check of B, then the four repetitions
    trace, *servers = host.servers
    assert trace["env"]["AKLR_TRACE"] == "all"
    assert all("AKLR_TRACE" not in server["env"] for server in servers)
    assert all(server["env"]["AKLR_DISABLE"] == "0" for server in servers)
    assert [server["env"].get("AKLR_MEASURED_DIR") for server in servers] == [
        None,
        str(tmp_path / "measured"),
        str(tmp_path / "measured"),
        None,
    ]
    assert len({tuple(server["argv"][:-1]) for server in host.servers}) == 1
    throughput = results["comparison"]["48"]["total_token_throughput"]
    assert throughput["A"] == 4020.0 and throughput["B"] == 4840.0
    assert throughput["change"] == pytest.approx(4840 / 4020 - 1)
    assert throughput["noise"] == pytest.approx(80 / 4840)
    run_record = results["run"]
    assert run_record["weights"]["revision"] == "abc123" and run_record["hardware"]["devices"]
    assert run_record["image"]["run"].startswith("lmsysorg/sglang:")
    recorded = results["versions"]["B"]
    assert recorded["loaded"]["aklr"].startswith(str(tmp_path / "new"))
    assert recorded["launch"]["env"]["AKLR_MEASURED_DIR"] == str(tmp_path / "measured")


def test_the_server_gets_exactly_what_show_prints(tmp_path, versions, host, capsys):
    assert cli.main(["show", "--workload", WORKLOAD, "--version", str(versions["new"])]) == 0
    shown = json.loads(capsys.readouterr().out)["launch"]
    assert run(tmp_path, "measure", "--version", versions["new"])[0] == 0
    started = host.servers[-1]
    port = started["argv"][-1]
    model = started["argv"][started["argv"].index("--model-path") + 1]
    known = {"${E2E_PORT}": port, "${E2E_MODEL_PATH}": model}
    assert [known.get(arg, arg) for arg in shown["command"]] == started["argv"]
    work = str(tmp_path / "out/work")
    for name, value in shown["env"].items():
        assert started["env"][name] == value.replace("${WORK}", work)


def test_an_expected_kernel_that_is_not_served_makes_the_run_invalid(tmp_path, versions, host):
    host.server_options["trace"] = [FALLBACK]
    code, results = run(tmp_path, "measure", "--version", versions["old"], "--version", versions["new"])
    assert (code, results["outcome"]) == (cli.EXIT_CODES["invalid"], "invalid")
    assert results["repetitions"] == [] and results["comparison"] is None
    assert KERNEL in results["error"] and "not_measured" in results["error"]


def test_a_failed_point_fails_the_run(tmp_path, versions, host):
    host.set_client({"total_token_throughput": 4000.0, "completed": 1})
    code, results = run(tmp_path, "measure", "--version", versions["old"])
    assert (code, results["outcome"]) == (cli.EXIT_CODES["failed"], "failed")
    assert "requests completed" in results["error"]


def repetition(label, throughput, ttft=500.0):
    raw = {"total_token_throughput": throughput, "p90_ttft_ms": ttft, "p90_tpot_ms": 20.0}
    return {"version": label, "points": [{"conc": 48, "status": "ok", "raw": raw}]}


def test_one_version_reports_its_noise_and_one_pair_its_change():
    alone = measure.compare([repetition("A", 100.0), repetition("A", 104.0)])["48"]["total_token_throughput"]
    assert alone["change"] is None and alone["noise"] == pytest.approx(4 / 102)
    pair = measure.compare([repetition("A", 100.0), repetition("B", 90.0, ttft=550.0)])["48"]
    assert pair["total_token_throughput"]["change"] == pytest.approx(-0.1)
    assert pair["total_token_throughput"]["noise"] is None
    assert pair["p90_ttft_ms"]["change"] == pytest.approx(0.1)
    assert pair["total_token_throughput"]["higher_is_better"] and not pair["p90_ttft_ms"]["higher_is_better"]


# What the versions serve.


def test_served_lists_every_served_call_and_every_fallback(tmp_path, versions, host):
    code, results = run(tmp_path, "served", "--version", versions["new"])
    assert (code, results["outcome"]) == (0, "served")
    report = json.loads((tmp_path / "out/served.json").read_text())["A"]
    assert [call["point"] for call in report["served"]] == ["n=8, m=2"]
    assert [(call["point"], call["reason"]) for call in report["fallbacks"]] == [("n=9, m=2", "not_measured")]
    (expected,) = report["expected"]
    assert expected["served"] is True and expected["kernel"] == KERNEL_HASH
    assert expected["fallbacks"] == {"not_measured": ["n=9, m=2"]}


def test_calls_logged_by_several_ranks_are_one_call(tmp_path):
    log = tmp_path / "server.log"
    log.write_text("\n".join([SERVED, SERVED.replace("pid=7", "pid=8"), "unrelated"]))
    (call,) = served.read_calls(log)
    assert call["processes"] == 2 and call["kernel"].endswith(KERNEL_HASH)


def test_a_route_that_the_engine_called_is_listed_once(tmp_path):
    line = "W [aklr plugin] pid=%d framework=sglang target=sglang.a.f route=toy result=fallback reason=out_of_contract"
    log = tmp_path / "server.log"
    log.write_text("\n".join([line % 7, SERVED, line % 8]))
    (route,) = served.read_routes(log)
    assert route == {
        "target": "sglang.a.f",
        "route": "toy",
        "result": "fallback",
        "reason": "out_of_contract",
    }


def test_an_op_the_run_never_reached_is_named(tmp_path):
    kernel = {"path": KERNEL, "contract": "toy@1.0", "kernel": KERNEL_HASH}
    (judged,) = served.judge([], [kernel])
    assert judged["served"] is False
    assert "no call reached toy@1.0" in served.why_not_served(judged)


def test_another_kernel_serving_the_call_is_named(tmp_path):
    log = tmp_path / "server.log"
    log.write_text(SERVED.replace(KERNEL_HASH, "f" * 12))
    kernel = {"path": KERNEL, "contract": "toy@1.0", "kernel": KERNEL_HASH}
    (judged,) = served.judge(served.read_calls(log), [kernel])
    assert judged["served"] is False
    assert f"triton:toy_n8:{'f' * 12} served n=8, m=2" in served.why_not_served(judged)


# Profiling.


def test_a_profile_captures_both_phases_of_every_rank_under_load(tmp_path, versions, host):
    host.set_client(point_s=30)
    tool = tmp_path / "TraceLens/TraceLens/TraceUtils/generic_shape_profiler"
    tool.mkdir(parents=True)
    (tool / "sitecustomize.py").touch()
    code, results = run(
        tmp_path,
        "profile",
        "--version",
        versions["new"],
        "--tracelens",
        tmp_path / "TraceLens",
    )
    assert (code, results["outcome"], results["error"]) == (0, "captured", None)
    (server,) = host.servers
    assert server["argv"][-1] == "--enable-profile-cuda-graph"
    traces = str(tmp_path / "out/traces")
    assert server["env"]["SGLANG_TORCH_PROFILER_DIR"] == traces
    assert server["env"]["SGLANG_GRAPH_BATCH_CAPTURE"] == "1"
    assert server["env"]["TRACELENS_SHAPE_DISCOVERY"] == "1"
    assert server["env"]["PYTHONPATH"].startswith(f"{tool}:")
    prefill, stop, decode, _ = host.posts
    assert (prefill["path"], stop["path"]) == ("/start_profile", "/stop_profile")
    assert (decode["body"]["profile_id"], decode["body"]["num_steps"]) == ("decode", 16)
    assert prefill["body"] == {
        "output_dir": traces,
        "profile_id": "prefill",
        "num_steps": 4,
        "activities": ["CPU", "GPU"],
        "with_stack": True,
        "record_shapes": True,
        "detailed_annotations": True,
        "merge_profiles": False,
    }
    manifest = json.loads((tmp_path / "out/manifest.json").read_text())
    captured = [(trace["phase"], trace["rank"]) for trace in manifest["traces"]]
    assert captured == [(phase, rank) for phase in ("prefill", "decode") for rank in range(4)]
    assert all(trace["bytes"] and trace["kernels"] == 3 for trace in manifest["traces"])
    assert [trace["steps"] for trace in manifest["traces"][3:5]] == [{"EXTEND": 4}, {"DECODE": 16}]
    assert [window["steps"] for window in manifest["windows"]] == [4, 16] and manifest[
        "requests_in_flight"
    ] == 48
    assert [Path(trace["file"]).parts[0] for trace in manifest["graph_captures"]] == ["traces"]
    assert "repetitions" not in results


def test_a_profile_captures_the_steps_it_is_asked_for(tmp_path, versions, host):
    host.set_client(point_s=30)
    code, results = run(tmp_path, "profile", "--version", versions["old"], "--decode-steps", 64)
    assert (code, results["outcome"]) == (0, "captured")
    prefill, _, decode, _ = host.posts
    assert (prefill["body"]["num_steps"], decode["body"]["num_steps"]) == (4, 64)
    manifest = json.loads((tmp_path / "out/manifest.json").read_text())
    assert [window["steps"] for window in manifest["windows"]] == [4, 64]


@pytest.mark.parametrize(
    "options, message",
    [({"kernels": 0}, "no GPU kernel"), ({"running": 3}, "concurrency")],
)
def test_a_profile_that_missed_the_load_or_the_gpu_fails(
    tmp_path, versions, host, monkeypatch, options, message
):
    monkeypatch.setattr("workload.profile.LOAD_TIMEOUT_S", 0.3)
    host.set_client(point_s=30)
    host.server_options.update(options)
    code, results = run(tmp_path, "profile", "--version", versions["old"])
    assert (code, results["outcome"]) == (cli.EXIT_CODES["failed"], "failed")
    assert message in results["error"]


def test_a_profile_takes_one_version_and_one_concurrency(versions, tmp_path, capsys):
    args = [
        "profile",
        "--workload",
        WORKLOAD,
        "--out",
        str(tmp_path / "out"),
        "--version",
        str(versions["old"]),
    ]
    assert cli.main(args) == cli.EXIT_CODES["refused"]
    assert "one concurrency" in capsys.readouterr().err


def test_a_used_output_directory_is_refused(tmp_path, versions, host, capsys):
    assert run(tmp_path, "measure", "--version", versions["old"])[0] == 0
    assert run(tmp_path, "measure", "--version", versions["old"])[0] == cli.EXIT_CODES["refused"]
    assert "fresh" in capsys.readouterr().err


def test_every_e2e_group_is_a_workload():
    config = model_config.load_config()
    ids = definition.workload_ids(config)
    assert WORKLOAD in ids and len(ids) == len(model_config.groups(config)) == len(set(ids))
