# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The RL CI contract gates on a CPU: gates/verify_bench_contract.py (L1a: the change's points are more than 5%
faster, read from the validation run's report.json) and gates/verify_target_served.py (L1b/L2: the model's own
process served them). No GPU, no AKLR checkout, no git: the schemas at the base and at the commit measured are held
in memory, and the validation run's files are written as `python -m aklr validate` writes them.

    python3 -m pytest tests/benchmarks/rl_e2e/test_rl_ci_contracts.py -q
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from rl_e2e.gates import targets_contract
from rl_e2e.gates import verify_bench_contract as bench_gate
from rl_e2e.gates import verify_target_served as served_gate

BASE, TESTED, PR_HEAD = "b" * 40, "c" * 40, "a" * 40
GEMM = "aklr/plugins/aiter/provider/gemm/impls/triton/gemm_n16_k2048"
NORM = "aklr/plugins/aiter/provider/rms_norm/impls/triton/rmsnorm_hidden_size2048"
OLD_KERNEL = "def run(*, a, b, out, **_):\n    out.copy_(a @ b.mT)\n"
NEW_KERNEL = OLD_KERNEL + "# tiled\n"
BARS = {"hard_entry": 1.05, "soft_entry": 1.03, "retain": 0.99}


def schema(source: str, *workloads: dict, contract: str = "gemm@1.0", name: str = "gemm_n16_k2048") -> dict:
    """A kernel's schema file: one source, and its workloads as (axes, scalars, stored measurement)."""
    kernel = {
        "language": "triton",
        "targets": [{"arch": "gfx950", "hardware": "MI355X"}],
        "requires": {"triton": ">=3.8"},
        "entry_point": "kernel.py::run",
        "sources": [{"path": "kernel.py", "content": source}],
    }
    # as a schema file lists them: every axis of its contract, the ones that vary and the ones it fixes
    axes = {axis: {"type": "var"} for axis in (workloads[0]["axes"] if workloads else ())}
    axes |= {"k": {"type": "const", "value": 2048}}
    return {
        "name": name,
        "contract_id": contract,
        "axes": axes,
        "workloads": list(workloads),
        "kernel": kernel,
    }


def workload(axes: dict, scalars: dict | None = None, speedup: float | None = None) -> dict:
    item: dict = {"axes": axes}
    if scalars:
        item["scalars"] = scalars
    if speedup is not None:
        item |= {"accuracy": "passed", "speedup": speedup}
    return item


class Repo:
    """The AKLR checkout's schema files at the base and at the commit measured, as gates' GitRepo reads them."""

    def __init__(self, base: dict[str, dict] | None, tested: dict[str, dict]) -> None:
        self.trees = {TESTED: tested} | ({} if base is None else {BASE: base})
        self.reads = {"paths_at": 0, "texts_at": 0, "text_at": 0}

    def is_commit(self, sha: str) -> bool:
        return sha in self.trees

    def is_ancestor(self, base: str, tested: str) -> bool:
        # the commit measured is the pull request's merge commit: it descends from the base and from the head
        return (base in self.trees or base == PR_HEAD) and tested == TESTED and base != tested

    def changed_paths(self, base: str, tested: str) -> list[str]:
        old, new = self.trees[base], self.trees[tested]
        return sorted(path for path in old.keys() | new.keys() if old.get(path) != new.get(path))

    def paths_at(self, sha: str, directory: str) -> list[str]:
        self.reads["paths_at"] += 1
        return sorted(path for path in self.trees[sha] if path.startswith(directory + "/"))

    def texts_at(self, sha: str, paths: list[str]) -> dict[str, str]:
        self.reads["texts_at"] += 1
        return {path: json.dumps(self.trees[sha][path]) for path in paths}

    def text_at(self, sha: str, path: str) -> str | None:
        self.reads["text_at"] += 1
        held = self.trees[sha].get(path)
        return None if held is None else json.dumps(held)


class Run:
    """A validation run's directory (report.json, schemas/) for the points `measure` adds, each judged as AKLR's
    bench judges it."""

    def __init__(
        self, directory: Path, repo: Repo, *, base: str | None = BASE, pr_head: str = PR_HEAD
    ) -> None:
        self.directory, self.repo, self.base, self.pr_head = directory, repo, base, pr_head
        self.records: list[dict] = []
        self.evaluations: dict[str, dict] = {}
        self.soft_admissions: list[str] = []

    def measure(
        self,
        path: str,
        key: str,
        ratio: float | None,
        *,
        versus: str = "baseline",
        threshold: str = "hard_entry",
        is_released: bool = True,
        defends: bool = False,
        holds: bool = False,
        incumbent_speedup: float = 1.0,
        two_targets: bool = False,
        any_size: list[str] | None = None,
    ) -> None:
        """One workload timed at `ratio` over its opponent (None: the bench could not measure it), planned from
        (is_released, defends, holds) and judged at `threshold`. `two_targets`: the kernel names two devices, and
        its schema file can hold no measurement."""
        tested = self.repo.trees[TESTED][path]
        (held,) = [w for w in tested["workloads"] if bench_gate.workload_key(w["axes"]) == key]
        passes = ratio is not None and ratio > BARS[threshold]
        verdict = "passed" if passes else {"hard_entry": "not_faster", "retain": "regressed"}[threshold]
        if ratio is None:
            verdict = "platform_fault"
        comparison = None
        if ratio is not None:
            comparison = {
                "candidate_ms": [1.0],
                "opponent_ms": [ratio],
                "ratio": ratio,
                "speedup": round(ratio, 3),
            }
        kernel = tested["kernel"]
        if two_targets:
            kernel["targets"] = [*kernel["targets"], {"arch": "gfx942", "hardware": "MI300X"}]
        self.records.append(
            {
                "schema_path": path,
                "workload": {"axes": held["axes"]},
                "verdict": verdict,
                "is_demoted": ratio is not None and not passes,
                "versus": versus,
                "versus_name": versus,
                "threshold": threshold,
                "comparison": comparison,
                "kernel_hash": bench_gate.kernel_hash(kernel),
                "admission": "soft_entry" if holds else "hard_entry",
                "is_released": is_released,
                "defends": defends,
                "holds": holds,
                "any_size_axes": (["m"] if "m" in held["axes"] else []) if any_size is None else any_size,
            }
        )
        if ratio is not None:
            # as AKLR writes a workload back: over the baseline, so an incumbent's stored speedup is multiplied in
            speedup = round(ratio * incumbent_speedup, 3)
            self.evaluations.setdefault(path, {})[key] = held | {"accuracy": "passed", "speedup": speedup}

    def written_back(self) -> list[str]:
        """The schemas AKLR writes into schemas/ (ValidationReport.measured_schemas): one target, the device
        measured, and a workload whose accuracy or having a speedup changed, or whose speedup moved by more than
        2% of the committed one."""
        moved = []
        for path, measured in sorted(self.evaluations.items()):
            held = self.repo.trees[TESTED][path]
            if len(held["kernel"]["targets"]) != 1:
                continue
            for committed in held["workloads"]:
                now = measured[bench_gate.workload_key(committed["axes"])]
                before = (committed.get("accuracy"), committed.get("speedup") is None)
                if (
                    before != (now["accuracy"], False)
                    or abs(now["speedup"] / committed["speedup"] - 1) > 0.02
                ):
                    moved.append(path)
                    break
        return moved

    def write(self, *, tested: str = TESTED) -> Path:
        for path in self.written_back():
            held, measured = self.repo.trees[TESTED][path], self.evaluations[path]
            written = held | {
                "workloads": [measured[bench_gate.workload_key(w["axes"])] for w in held["workloads"]]
            }
            (self.directory / "schemas" / path).parent.mkdir(parents=True, exist_ok=True)
            (self.directory / "schemas" / path).write_text(json.dumps(written, indent=2))
        self.directory.mkdir(parents=True, exist_ok=True)
        bench = {
            "name": "bench",
            "status": "passed",
            "records": self.records,
            "evaluations": self.evaluations,
            "bars": BARS,
            "soft_admissions": self.soft_admissions,
            "min_speedup": 1.05,
        }
        report = {
            "head_sha": tested,
            "base_sha": self.base,
            "platform": {"arch": "gfx950", "hardware": "MI355X"},
            "bench_paths": sorted({record["schema_path"] for record in self.records}),
            "validators": [bench],
        }
        (self.directory / "report.json").write_text(json.dumps(report))
        return self.directory

    def edit(self, change) -> None:
        """Rewrite the run's report.json after `change`."""
        path = self.directory / "report.json"
        data = json.loads(path.read_text())
        change(data)
        path.write_text(json.dumps(data))

    def verify(self, **options) -> dict:
        # as the gate's command line does: validate's own schemas/ where the run wrote one
        options.setdefault(
            "schemas", self.directory / "schemas" if (self.directory / "schemas").is_dir() else None
        )
        options.setdefault("expect_tested", TESTED)
        if options.get("mode", "pr") == "pr":
            options.setdefault("expect_base", BASE)
            options.setdefault("expect_pr_head", self.pr_head)
        report = json.loads((self.directory / "report.json").read_text())
        return bench_gate.verify(repo=self.repo, report=report, **options)


def new_kernel_beside_an_incumbent(tmp_path: Path, ratio: float, *, key: str = "m=1") -> Run:
    """A change that adds a kernel where the base already serves another one, stored at 1.20."""
    old = {f"{GEMM}/{'1':0>16}.json": schema(OLD_KERNEL, workload({"m": 1}, speedup=1.2))}
    new = old | {f"{GEMM}/{'2':0>16}.json": schema(NEW_KERNEL, workload({"m": 1}))}
    run = Run(tmp_path, Repo(old, new))
    run.measure(f"{GEMM}/{'2':0>16}.json", key, ratio, versus="incumbent", incumbent_speedup=1.2)
    run.write()
    return run


def new_kernel_over_the_baseline(tmp_path: Path, ratio: float | None, **planned) -> Run:
    """A change that adds a kernel to a released base that serves none at its point."""
    old = {
        f"{NORM}/{'9':0>16}.json": schema(OLD_KERNEL, workload({"n": 1}, speedup=1.3), contract="rmsnorm@1.0")
    }
    new = old | {f"{GEMM}/{'2':0>16}.json": schema(NEW_KERNEL, workload({"m": 1}))}
    run = Run(tmp_path, Repo(old, new))
    run.measure(f"{GEMM}/{'2':0>16}.json", "m=1", ratio, **planned)
    run.write()
    return run


def errors(result: dict) -> str:
    return "\n".join(result["errors"])


class TestBenchContract:
    def test_a_job_that_validated_one_directory_is_held_to_the_points_under_it(self, tmp_path: Path) -> None:
        """CI's aiter-test validates aklr/plugins/aiter and sglang-test aklr/plugins/sglang: a change that adds a
        kernel under each is proven by the two reports together, each held to its own directory."""
        elsewhere = "aklr/plugins/sglang/models/qwen3_5/impls/triton/gdn_decode/0000000000000003.json"
        old = {
            f"{NORM}/{'9':0>16}.json": schema(
                OLD_KERNEL, workload({"n": 1}, speedup=1.3), contract="rmsnorm@1.0"
            )
        }
        new = old | {
            f"{GEMM}/{'2':0>16}.json": schema(NEW_KERNEL, workload({"m": 1})),
            elsewhere: schema(NEW_KERNEL, workload({"m": 1}), contract="gdn_decode@1.0"),
        }
        run = Run(tmp_path, Repo(old, new))
        run.measure(f"{GEMM}/{'2':0>16}.json", "m=1", 1.10)
        run.write()
        # the whole diff against this one report: the kernel under the other directory has no record in it
        whole = run.verify()
        assert whole["verdict"] == "FAIL" and elsewhere in errors(whole)
        scoped = run.verify(under="aklr/plugins/aiter")
        assert scoped["verdict"] == "PASS" and scoped["under"] == "aklr/plugins/aiter"
        assert [point["schema_path"] for point in scoped["points"]["mandatory"]] == [
            f"{GEMM}/{'2':0>16}.json"
        ]
        # and the other job's report, with nothing of its directory measured, does not pass for it
        other = run.verify(under="aklr/plugins/sglang")
        assert other["verdict"] == "FAIL" and elsewhere in errors(other)

    def test_a_speedup_carried_through_an_incumbents_is_no_proof(self, tmp_path: Path) -> None:
        """Case 1: 4% over the kernel the base serves, written back as 1.20 x 1.04 = 1.248 over the baseline."""
        run = new_kernel_beside_an_incumbent(tmp_path, 1.04)
        result = run.verify()
        written = json.loads((tmp_path / "schemas" / f"{GEMM}/{'2':0>16}.json").read_text())
        assert written["workloads"][0] == {"axes": {"m": 1}, "accuracy": "passed", "speedup": 1.248}
        (point,) = result["points"]["mandatory"]
        assert (point["verdict"], point["is_demoted"], point["versus"]) == ("not_faster", True, "incumbent")
        assert result["verdict"] == "FAIL"
        assert "ratio 1.0400 is not above 1.05" in errors(result)

    def test_a_kernel_more_than_five_percent_over_its_incumbent_passes(self, tmp_path: Path) -> None:
        result = new_kernel_beside_an_incumbent(tmp_path, 1.07).verify()
        assert (result["verdict"], result["errors"]) == ("PASS", [])
        assert result["counts"] == {"mandatory": 1, "uncovered": 0, "renewal": 0}
        assert result["points"]["mandatory"][0]["change"] == "new_kernel"

    @pytest.mark.parametrize(
        ("ratio", "verdict"), [(1.05, "FAIL"), (1.0499, "FAIL"), (1.0500001, "PASS"), (1.2, "PASS")]
    )
    def test_the_bar_is_strictly_above_five_percent(self, tmp_path: Path, ratio: float, verdict: str) -> None:
        """Case 2: exactly 1.050 is admitted by validate (>= 1.05) and served by dispatch, and proves nothing."""
        assert new_kernel_over_the_baseline(tmp_path, ratio).verify()["verdict"] == verdict

    @pytest.mark.parametrize(("ratio", "verdict"), [(1.10, "PASS"), (1.02, "FAIL")])
    def test_a_point_at_other_scalars_is_held_to_five_percent_though_validate_retains_it(
        self, tmp_path: Path, ratio: float, verdict: str
    ) -> None:
        """Case 3: the RMSNorm kernel the base holds, the same point, epsilon 1e-3 -> 1e-4. The base defends the
        point and does not hold it: validate judges it at Retain (0.99) and admits it at Hard Entry."""
        path = f"{NORM}/{'9':0>16}.json"
        axes = {"n": 1}
        old = {path: schema(OLD_KERNEL, workload(axes, {"epsilon": 1e-3}, 1.06), contract="rmsnorm@1.0")}
        new = {path: schema(OLD_KERNEL, workload(axes, {"epsilon": 1e-4}, 1.06), contract="rmsnorm@1.0")}
        run = Run(tmp_path, Repo(old, new))
        run.measure(path, "n=1", ratio, threshold="retain", defends=True, holds=False)
        run.write()
        result = run.verify()
        (point,) = result["points"]["mandatory"]
        assert (point["change"], point["threshold"], point["plan"]["admission"]) == (
            "scalars_changed",
            "retain",
            "hard_entry",
        )
        assert (point["verdict"], point["is_demoted"]) == (
            "passed",
            False,
        )  # validate's own rule is met at 1.02
        assert result["verdict"] == verdict
        assert ("ratio 1.0200 is not above 1.05" in errors(result)) is (verdict == "FAIL")

    def test_without_a_base_a_new_target_at_retain_passes_in_full_mode_only(self, tmp_path: Path) -> None:
        """Case 4: a run without --base records every point at Retain; 1.08 over the baseline is the proof."""
        path = f"{GEMM}/{'2':0>16}.json"
        run = Run(tmp_path, Repo(None, {path: schema(NEW_KERNEL, workload({"m": 1}))}), base=None)
        run.measure(path, "m=1", 1.08, threshold="retain", is_released=False)
        run.write()
        full = run.verify(mode="full")
        assert (full["verdict"], full["mode"]) == ("PASS", "full_no_base")
        assert full["points"]["mandatory"][0]["change"] == "no_base"
        pull_request = run.verify(mode="pr")
        assert pull_request["verdict"] == "FAIL"
        assert "python -m aklr validate --base" in errors(pull_request)

    def moved_and_unmoved(self, tmp_path: Path, ratio: float = 1.51) -> tuple:
        """A change of two new kernels: one committed with the 1.50 it measured before and measured again at
        `ratio`, one committed without a measurement and measured 1.08."""
        old = {
            f"{NORM}/{'9':0>16}.json": schema(
                OLD_KERNEL, workload({"n": 1}, speedup=1.3), contract="rmsnorm@1.0"
            )
        }
        steady, fresh = f"{GEMM}/{'2':0>16}.json", f"{GEMM}/{'3':0>16}.json"
        new = old | {
            steady: schema(NEW_KERNEL, workload({"m": 1}, speedup=1.5)),
            fresh: schema(NEW_KERNEL + "# again\n", workload({"m": 1})),
        }
        run = Run(tmp_path, Repo(old, new))
        run.measure(steady, "m=1", ratio)
        run.measure(fresh, "m=1", 1.08)
        run.write()
        return run, steady, fresh

    def test_a_point_measured_within_the_write_back_tolerance_is_not_a_missing_file(
        self, tmp_path: Path
    ) -> None:
        """Case 5: committed at 1.50 and measured 1.51, within 2%: validate's schemas/ has no file of it, and
        report.json holds this run's value. The schema beside it, which the run moved, has its file."""
        run, steady, fresh = self.moved_and_unmoved(tmp_path)
        assert sorted(p.name for p in (tmp_path / "schemas").rglob("*.json")) == [Path(fresh).name]
        result = run.verify()
        assert result["verdict"] == "PASS"
        states = {p["schema_path"]: p["artifact_state"] for p in result["points"]["mandatory"]}
        assert states == {steady: "MEASURED_UNCHANGED", fresh: "MEASURED_UPDATED"}

    def test_a_schema_the_run_moved_and_schemas_has_no_file_of_fails(self, tmp_path: Path) -> None:
        """A new kernel committed without a measurement and measured 1.08: validate writes it back, so a schemas/
        without its file is not that run's, and a server of it would not serve the kernel as measured."""
        run, steady, fresh = self.moved_and_unmoved(tmp_path)
        (tmp_path / "schemas" / fresh).unlink()
        result = run.verify(schemas=tmp_path / "schemas")
        assert result["verdict"] == "FAIL"
        states = {p["schema_path"]: p["artifact_state"] for p in result["points"]["mandatory"]}
        assert states == {steady: "MEASURED_UNCHANGED", fresh: "MISSING / MISMATCHED"}
        assert "has no file of its schema, which the run moved and writes back" in errors(result)

    def test_a_speedup_moved_beyond_the_tolerance_needs_its_file(self, tmp_path: Path) -> None:
        """Committed at 1.50 and measured 1.60: written back, and missing where the file is gone."""
        run, steady, fresh = self.moved_and_unmoved(tmp_path, ratio=1.6)
        assert run.verify()["verdict"] == "PASS"
        (tmp_path / "schemas" / steady).unlink()
        result = run.verify()
        assert result["verdict"] == "FAIL"
        states = {p["schema_path"]: p["artifact_state"] for p in result["points"]["mandatory"]}
        assert states == {steady: "MISSING / MISMATCHED", fresh: "MEASURED_UPDATED"}

    def test_one_workload_that_moved_writes_its_whole_schema_back(self, tmp_path: Path) -> None:
        """validate writes a schema, not a workload: m=1 stayed within 2% and m=2 is new, so the file is due, and
        without it both points are missing."""
        old = {
            f"{NORM}/{'9':0>16}.json": schema(
                OLD_KERNEL, workload({"n": 1}, speedup=1.3), contract="rmsnorm@1.0"
            )
        }
        path = f"{GEMM}/{'2':0>16}.json"
        other = f"{GEMM}/{'3':0>16}.json"
        new = old | {
            path: schema(NEW_KERNEL, workload({"m": 1}, speedup=1.5), workload({"m": 2})),
            other: schema(NEW_KERNEL + "# again\n", workload({"m": 1})),
        }
        run = Run(tmp_path, Repo(old, new))
        run.measure(path, "m=1", 1.51)
        run.measure(path, "m=2", 1.2)
        run.measure(other, "m=1", 1.08)
        run.write()
        assert run.verify()["verdict"] == "PASS"
        (tmp_path / "schemas" / path).unlink()
        result = run.verify()
        assert result["verdict"] == "FAIL"
        states = {
            (p["schema_path"], p["workload_key"]): p["artifact_state"] for p in result["points"]["mandatory"]
        }
        assert states == {
            (path, "m=1"): "MISSING / MISMATCHED",
            (path, "m=2"): "MISSING / MISMATCHED",
            (other, "m=1"): "MEASURED_UPDATED",
        }

    def test_a_schemas_directory_named_and_not_there_fails(self, tmp_path: Path) -> None:
        run, _steady, _fresh = self.moved_and_unmoved(tmp_path)
        result = run.verify(schemas=tmp_path / "no-such-schemas")
        assert result["verdict"] == "FAIL"
        assert "no schemas directory at" in errors(result)

    def test_the_run_is_read_from_its_report_alone(self, tmp_path: Path) -> None:
        """No schemas/ directory given: the point is measured, and whether it moved is not said."""
        run = new_kernel_over_the_baseline(tmp_path, 1.08)
        result = run.verify(schemas=None)
        assert result["verdict"] == "PASS"
        assert result["points"]["mandatory"][0]["artifact_state"] == "MEASURED"
        assert (
            bench_gate.served_targets(result)["mandatory"]
            == bench_gate.served_targets(run.verify())["mandatory"]
        )

    @pytest.mark.parametrize(
        ("old", "new", "problem"),
        [
            ("1.08", "1.5", "holds another measurement than report.json"),
            ("# tiled", "# other", "holds another kernel in its file"),
        ],
    )
    def test_a_schemas_file_that_is_not_the_reports_fails(
        self, tmp_path: Path, old: str, new: str, problem: str
    ) -> None:
        """validate's schemas/ is what the next stage serves from (AKLR_MEASURED_DIR): edited after the run, or of
        another kernel, it is not what report.json proves faster."""
        run = new_kernel_over_the_baseline(tmp_path, 1.08)
        path = tmp_path / "schemas" / f"{GEMM}/{'2':0>16}.json"
        path.write_text(path.read_text().replace(old, new))
        result = run.verify()
        assert result["verdict"] == "FAIL"
        assert result["points"]["mandatory"][0]["artifact_state"] == "MISSING / MISMATCHED"
        assert problem in errors(result)

    def test_a_target_the_bench_could_not_measure_fails(self, tmp_path: Path) -> None:
        result = new_kernel_over_the_baseline(tmp_path, None).verify()
        assert result["verdict"] == "FAIL"
        assert result["points"]["mandatory"][0]["artifact_state"] == "SKIPPED / NOT_MEASURED"

    def test_a_target_whose_schema_cannot_hold_its_measurement_fails(self, tmp_path: Path) -> None:
        """A schema of several kernel targets cannot hold measurements: the next stage would serve it unmeasured."""
        result = new_kernel_over_the_baseline(tmp_path, 1.08, two_targets=True).verify()
        assert result["verdict"] == "FAIL"
        assert result["points"]["mandatory"][0]["artifact_state"] == "SKIPPED / NOT_MEASURED"
        assert "its schema cannot hold the measurement" in errors(result)

    def test_a_schema_the_bench_skipped_is_named_with_its_reason(self, tmp_path: Path) -> None:
        run = new_kernel_over_the_baseline(tmp_path, 1.08)

        def skipped(report: dict) -> None:
            report["validators"][0].update(records=[], evaluations={})
            report["validators"][0]["skipped_schemas"] = {f"{GEMM}/{'2':0>16}.json": "requires triton>=3.8"}

        run.edit(skipped)
        result = run.verify()
        assert result["points"]["mandatory"][0]["artifact_state"] == "SKIPPED / NOT_MEASURED"
        assert "the bench skipped its schema: requires triton>=3.8" in errors(result)

    def test_a_run_planned_at_another_minimum_speedup_fails(self, tmp_path: Path) -> None:
        """AKLR_MIN_SPEEDUP decides what the base "holds" and what dispatch serves: the run says which it used."""
        run = new_kernel_over_the_baseline(tmp_path, 1.08)
        for value in (1.0, None):
            run.edit(lambda report, value=value: report["validators"][0].update(min_speedup=value))
            assert f"the run planned with AKLR_MIN_SPEEDUP={value}, not 1.05" in errors(run.verify())

    def test_a_changed_schema_the_run_did_not_bench_fails(self, tmp_path: Path) -> None:
        run = new_kernel_over_the_baseline(tmp_path, 1.08)
        run.repo.trees[TESTED][f"{GEMM}/{'3':0>16}.json"] = schema(
            NEW_KERNEL + "# again\n", workload({"m": 2})
        )
        result = run.verify()
        assert result["verdict"] == "FAIL"
        states = {p["workload_key"]: p["artifact_state"] for p in result["points"]["mandatory"]}
        assert states == {"m=1": "MEASURED_UPDATED", "m=2": "MISSING / MISMATCHED"}

    def test_the_merge_commit_measured_is_not_the_pull_requests_head_and_both_are_checked(
        self, tmp_path: Path
    ) -> None:
        """Case 6: CI validates the merge commit, which report.json names; the pull request's head is the caller's
        to state, and the commit measured must descend from it."""
        run = new_kernel_over_the_baseline(tmp_path, 1.08)
        expected = {"expect_pr_head": PR_HEAD, "expect_tested": TESTED, "expect_base": BASE}
        result = run.verify(**expected)
        assert result["verdict"] == "PASS"
        assert result["shas"] == {"pr_head_sha": PR_HEAD, "tested_sha": TESTED, "base_sha": BASE}
        assert PR_HEAD != TESTED
        for name, other in (
            ("expect_pr_head", "d" * 40),
            ("expect_tested", PR_HEAD),
            ("expect_base", "e" * 40),
        ):
            moved = run.verify(**(expected | {name: other}))
            assert moved["verdict"] == "FAIL", name
            assert name.removeprefix("expect_") + "_sha" in errors(moved)
        assert "is not the commit measured (cccccccccccc) or one it descends from" in errors(
            run.verify(**(expected | {"expect_pr_head": "d" * 40}))
        )
        # a run measured on the head itself: the head is the commit measured
        assert run.verify(**(expected | {"expect_pr_head": TESTED}))["verdict"] == "PASS"

    def test_a_change_of_routes_alone_needs_no_measurement(self, tmp_path: Path) -> None:
        """Case 6: CI skips validate for it and uploads no report; the gate must not take that for a missing one."""
        tree = {f"{GEMM}/{'1':0>16}.json": schema(OLD_KERNEL, workload({"m": 1}, speedup=1.2))}
        result = bench_gate.verify(
            repo=Repo(tree, dict(tree)),
            report=None,
            has_bench_paths=False,
            expect_tested=TESTED,
            expect_base=BASE,
        )
        assert (result["verdict"], result["errors"]) == ("PASS", [])
        assert result["measurement_artifact"] == "not_required (has_bench_paths=false)"
        assert result["counts"] == {"mandatory": 0, "uncovered": 0, "renewal": 0}
        targets = bench_gate.served_targets(result)
        assert (targets["mandatory"], targets["measurement_artifact"]) == (
            [],
            "not_required (has_bench_paths=false)",
        )

    def test_a_change_that_touches_a_kernel_and_measured_nothing_fails(self, tmp_path: Path) -> None:
        old = {f"{GEMM}/{'1':0>16}.json": schema(OLD_KERNEL, workload({"m": 1}, speedup=1.2))}
        new = old | {f"{GEMM}/{'2':0>16}.json": schema(NEW_KERNEL, workload({"m": 1}))}
        result = bench_gate.verify(
            repo=Repo(old, new),
            report=None,
            has_bench_paths=False,
            expect_tested=TESTED,
            expect_base=BASE,
        )
        assert result["verdict"] == "FAIL"
        assert result["measurement_artifact"] == "SKIPPED / NOT_MEASURED"

    def test_no_report_and_no_word_that_none_is_due_fails(self, tmp_path: Path) -> None:
        tree = {f"{GEMM}/{'1':0>16}.json": schema(OLD_KERNEL, workload({"m": 1}, speedup=1.2))}
        result = bench_gate.verify(
            repo=Repo(tree, dict(tree)),
            report=None,
            expect_tested=TESTED,
            expect_base=BASE,
        )
        assert result["verdict"] == "FAIL"
        assert "MISSING / MISMATCHED" in errors(result)

    def test_a_point_the_base_holds_as_it_is_is_listed_apart_and_proves_nothing(self, tmp_path: Path) -> None:
        """A kernel re-measured unchanged is admitted again at Soft Entry (1.03): carried over, and no part of what
        the change adds. The new point beside it still has to clear 5%."""
        path = f"{GEMM}/{'1':0>16}.json"
        old = {path: schema(OLD_KERNEL, workload({"m": 1}, speedup=1.06))}
        new = {path: schema(OLD_KERNEL, workload({"m": 1}, speedup=1.06), workload({"m": 2}))}
        run = Run(tmp_path, Repo(old, new))
        run.measure(path, "m=1", 1.04, threshold="retain", defends=True, holds=True)
        run.measure(path, "m=2", 1.2, threshold="hard_entry", defends=False, holds=False)
        run.soft_admissions.append(path)
        run.write()
        result = run.verify()
        assert result["verdict"] == "PASS"
        assert result["counts"] == {"mandatory": 1, "uncovered": 0, "renewal": 1}
        assert result["points"]["renewal"][0]["plan"]["admission"] == "soft_entry"
        assert result["points"]["mandatory"][0]["change"] == "new_point"
        assert result["soft_admissions"] == [path]

    def test_a_carried_over_point_cannot_stand_in_for_the_new_one(self, tmp_path: Path) -> None:
        path = f"{GEMM}/{'1':0>16}.json"
        old = {path: schema(OLD_KERNEL, workload({"m": 1}, speedup=1.5))}
        new = {path: schema(OLD_KERNEL, workload({"m": 1}, speedup=1.5), workload({"m": 2}))}
        run = Run(tmp_path, Repo(old, new))
        run.measure(path, "m=1", 1.5, threshold="retain", defends=True, holds=True)
        run.measure(path, "m=2", 1.03, threshold="hard_entry")
        run.write()
        result = run.verify()
        assert result["verdict"] == "FAIL"
        assert [p["pass"] for p in result["points"]["mandatory"]] == [False]

    def test_a_plan_that_does_not_follow_from_its_own_flags_fails(self, tmp_path: Path) -> None:
        """A record that says Retain for a kernel new to a released base was not written by this run's plan."""
        run = new_kernel_over_the_baseline(
            tmp_path, 1.08, threshold="retain", is_released=True, defends=False
        )
        result = run.verify()
        assert result["verdict"] == "FAIL"
        assert "give (hard_entry, hard_entry)" in errors(result)

    def test_a_changed_point_the_run_says_the_base_holds_fails(self, tmp_path: Path) -> None:
        run = new_kernel_over_the_baseline(tmp_path, 1.08, threshold="retain", defends=True, holds=True)
        assert "the diff says it changed" in errors(run.verify())

    def test_a_registered_uncovered_point_is_still_held_to_five_percent_and_handed_on_apart(
        self, tmp_path: Path
    ) -> None:
        """Registered as another model's: the next stage does not look for it served. The bench measured it all
        the same, so the 5% rule stands."""
        path = f"{GEMM}/{'2':0>16}.json"
        registered = [
            {"schema_path": path, "workload_key": "m=1", "reason": "Qwen3.8's shape, not Qwen3.5-35B's"}
        ]
        result = new_kernel_over_the_baseline(tmp_path, 1.08).verify(uncovered=registered)
        assert (result["verdict"], result["counts"]["uncovered"], result["counts"]["mandatory"]) == (
            "PASS",
            1,
            0,
        )
        targets = bench_gate.served_targets(result)
        assert targets["mandatory"] == []
        assert targets["uncovered"][0]["reason"] == "Qwen3.8's shape, not Qwen3.5-35B's"
        slow = new_kernel_over_the_baseline(tmp_path / "slow", 1.01).verify(uncovered=registered)
        assert slow["verdict"] == "FAIL"

    def test_an_uncovered_point_without_a_reason_fails(self, tmp_path: Path) -> None:
        registered = [{"schema_path": f"{GEMM}/{'2':0>16}.json", "workload_key": "m=1", "reason": " "}]
        result = new_kernel_over_the_baseline(tmp_path, 1.08).verify(uncovered=registered)
        assert "needs its reason" in errors(result)

    def test_the_targets_handed_on_name_each_point_as_dispatch_traces_it(self, tmp_path: Path) -> None:
        run = new_kernel_over_the_baseline(tmp_path, 1.08)
        (target,) = bench_gate.served_targets(run.verify())["mandatory"]
        kernel = bench_gate.kernel_hash(schema(NEW_KERNEL)["kernel"])
        assert target == {
            "schema_path": f"{GEMM}/{'2':0>16}.json",
            "workload_key": "m=1",
            "contract_id": "gemm@1.0",
            "scenario": "gemm_n16_k2048",
            "point": "m=1,k=2048",
            "any_size_axes": ["m"],
            "kernel_refs": [f"triton:gemm_n16_k2048:{kernel[:12]}"],
            "kernel_hash": kernel,
        }

    def test_the_name_handed_on_is_the_commits_schemas_whatever_the_report_holds(
        self, tmp_path: Path
    ) -> None:
        """The next stage looks for the point by scenario, axes and kernel name: none of them is read from the
        run's files, so a report that names another point or kernel beside its record changes nothing."""
        run = new_kernel_over_the_baseline(tmp_path, 1.08)
        honest = bench_gate.served_targets(run.verify())["mandatory"]

        def named_otherwise(report: dict) -> None:
            report["validators"][0]["records"][0].update(
                scenario="gemm_n16_k4096", point="m=1,k=4096", kernel_ref="triton:gemm_n16_k4096:bbbbbbbbbbbb"
            )

        run.edit(named_otherwise)
        assert bench_gate.served_targets(run.verify())["mandatory"] == honest

    @pytest.mark.parametrize("free", ["m", [1], None])
    def test_a_record_without_a_list_of_its_contracts_any_size_axes_fails(self, tmp_path: Path, free) -> None:
        """Which axes a trace may carry at any size only the run's record says; one without the list is an earlier
        AKLR's, and nothing else may say it."""
        run = new_kernel_over_the_baseline(tmp_path, 1.08)
        run.edit(lambda report: report["validators"][0]["records"][0].update(any_size_axes=free))
        result = run.verify()
        assert result["verdict"] == "FAIL"
        assert f"the record's any_size_axes {free!r} are not a list of axes" in errors(result)
        assert bench_gate.served_targets(result)["mandatory"] == []

    def test_an_any_size_axis_the_commits_schema_does_not_state_is_not_handed_on(
        self, tmp_path: Path
    ) -> None:
        """A contract may leave any size an axis this schema leaves to the contract's default (dsv4_sparse_decode's
        n_positions): it is in no target's point, and the target is whole without it."""
        run = new_kernel_over_the_baseline(tmp_path, 1.08, any_size=["m", "n_positions"])
        result = run.verify()
        assert result["verdict"] == "PASS"
        (target,) = bench_gate.served_targets(result)["mandatory"]
        assert target["any_size_axes"] == ["m"]
        expected = {"expect_tested": TESTED, "expect_base": BASE, "expect_pr_head": PR_HEAD}
        assert targets_contract.problems(bench_gate.served_targets(result), **expected) == []

    def test_a_kernel_may_be_traced_under_the_name_of_another_schema_that_holds_it(
        self, tmp_path: Path
    ) -> None:
        """dispatch builds a kernel once and names it after the first schema it was built for."""
        old = {
            f"{NORM}/{'9':0>16}.json": schema(
                OLD_KERNEL, workload({"n": 1}, speedup=1.3), contract="rmsnorm@1.0"
            )
        }
        twin = f"{GEMM.rsplit('/', 1)[0]}/gemm_n16_k4096/{'4':0>16}.json"
        new = old | {
            f"{GEMM}/{'2':0>16}.json": schema(NEW_KERNEL, workload({"m": 1})),
            twin: schema(NEW_KERNEL, workload({"m": 1}), name="gemm_n16_k4096"),
        }
        run = Run(tmp_path, Repo(old, new))
        run.measure(f"{GEMM}/{'2':0>16}.json", "m=1", 1.08)
        run.measure(twin, "m=1", 1.08)
        run.write()
        targets = bench_gate.served_targets(run.verify())["mandatory"]
        hash12 = bench_gate.kernel_hash(schema(NEW_KERNEL)["kernel"])[:12]
        assert [t["kernel_refs"] for t in targets] == [
            [f"triton:gemm_n16_k2048:{hash12}", f"triton:gemm_n16_k4096:{hash12}"],
            [f"triton:gemm_n16_k4096:{hash12}", f"triton:gemm_n16_k2048:{hash12}"],
        ]

    def carried_over(self, tmp_path: Path, ratio: float = 1.01) -> Run:
        """A kernel the base holds, benched again unchanged, at a ratio that proves nothing."""
        path = f"{GEMM}/{'1':0>16}.json"
        tree = {path: schema(OLD_KERNEL, workload({"m": 1}, speedup=1.06))}
        run = Run(tmp_path, Repo(tree, json.loads(json.dumps(tree))))
        run.measure(path, "m=1", ratio, threshold="retain", defends=True, holds=True)
        run.write()
        return run

    def test_a_point_is_carried_over_only_where_the_diff_and_the_record_both_say_so(
        self, tmp_path: Path
    ) -> None:
        run = self.carried_over(tmp_path)
        assert (run.verify()["verdict"], run.verify()["counts"]["renewal"]) == ("PASS", 1)
        run.edit(
            lambda report: report["validators"][0]["records"][0].update(holds=False, admission="hard_entry")
        )
        result = run.verify()
        assert result["verdict"] == "FAIL"
        (point,) = result["points"]["mandatory"]
        assert point["change"] == "unchanged_not_held"
        assert "ratio 1.0100 is not above 1.05" in errors(result)

    @pytest.mark.parametrize("field", ["is_released", "defends", "holds", "admission"])
    def test_a_record_without_a_plan_fails(self, tmp_path: Path, field: str) -> None:
        """A report of an AKLR that did not record what decided a point: a new point of it is not judged by a
        plan nobody wrote, and a point the diff calls carried over is not taken as held."""
        run = new_kernel_over_the_baseline(tmp_path, 1.08)
        run.edit(lambda report: report["validators"][0]["records"][0].pop(field))
        assert f"the record carries no plan ({field})" in errors(run.verify())
        carried = self.carried_over(tmp_path / "carried")
        carried.edit(lambda report: report["validators"][0]["records"][0].pop("holds"))
        result = carried.verify()
        assert result["points"]["mandatory"][0]["change"] == "unchanged_unproven"
        assert "the record carries no plan (holds)" in errors(result)

    @pytest.mark.parametrize("field", ["admission", "threshold", "is_released", "defends", "versus"])
    def test_a_carried_over_points_record_without_its_plan_fails(self, tmp_path: Path, field: str) -> None:
        """Carried over is decided by `holds`; what else decided the record is still the record's to state."""
        run = self.carried_over(tmp_path)
        run.edit(lambda report: report["validators"][0]["records"][0].pop(field))
        result = run.verify()
        assert result["verdict"] == "FAIL"
        assert (result["counts"]["renewal"], result["points"]["renewal"][0]["pass"]) == (1, False)
        assert f"the record carries no plan ({field})" in errors(result)

    @pytest.mark.parametrize(
        ("planned", "problem"),
        [
            ({"threshold": "hard_entry", "admission": "hard_entry"}, "give (retain, soft_entry)"),
            ({"admission": "hard_entry"}, "give (retain, soft_entry)"),
            ({"threshold": "hard_entry"}, "give (retain, soft_entry)"),
            ({"is_released": "yes"}, "is not one validate writes (is_released='yes')"),
            ({"defends": 1}, "is not one validate writes (defends=1)"),
            ({"versus": "none"}, "is not one validate writes (versus='none')"),
            ({"threshold": "soft_entry"}, "is not one validate writes (threshold='soft_entry')"),
        ],
    )
    def test_a_carried_over_points_plan_follows_from_its_own_flags(
        self, tmp_path: Path, planned: dict, problem: str
    ) -> None:
        """The base defends and holds the point, timed against the baseline: AKLR's SchemaPlan gives Retain and
        Soft Entry, and a record that says otherwise was not written by that plan."""
        run = self.carried_over(tmp_path)
        assert run.verify()["verdict"] == "PASS"
        run.edit(lambda report: report["validators"][0]["records"][0].update(planned))
        result = run.verify()
        assert result["verdict"] == "FAIL"
        assert problem in errors(result)

    @pytest.mark.parametrize("first", ["slow", "fast"])
    def test_two_records_of_one_point_that_differ_fail_in_either_order(
        self, tmp_path: Path, first: str
    ) -> None:
        """report.json is the only account of what was measured: 1.01 demoted and 1.08 passed for the same
        workload are not for their order to decide."""
        run = new_kernel_over_the_baseline(tmp_path, 1.08)

        def twice(report: dict) -> None:
            records = report["validators"][0]["records"]
            slow = json.loads(json.dumps(records[0]))
            slow.update(verdict="not_faster", is_demoted=True)
            slow["comparison"].update(ratio=1.01, speedup=1.01, opponent_ms=[1.01])
            report["validators"][0]["records"] = [slow, records[0]] if first == "slow" else [records[0], slow]

        run.edit(twice)
        result = run.verify()
        assert result["verdict"] == "FAIL"
        assert result["points"]["mandatory"][0]["artifact_state"] == "MISSING / MISMATCHED"
        assert "holds records of the point that differ" in errors(result)
        assert bench_gate.served_targets(result)["mandatory"] == []

    def test_the_same_record_twice_is_one_record(self, tmp_path: Path) -> None:
        run = new_kernel_over_the_baseline(tmp_path, 1.08)
        run.edit(
            lambda report: report["validators"][0]["records"].append(report["validators"][0]["records"][0])
        )
        assert run.verify()["verdict"] == "PASS"

    def test_a_carried_over_point_the_run_benched_and_says_nothing_of_fails(self, tmp_path: Path) -> None:
        run = self.carried_over(tmp_path)
        run.edit(lambda report: report["validators"][0].update(records=[]))
        result = run.verify()
        assert result["verdict"] == "FAIL"
        assert result["points"]["mandatory"][0]["change"] == "unchanged_unproven"

    def test_a_carried_over_point_of_another_kernel_than_the_commits_fails(self, tmp_path: Path) -> None:
        """Carried over proves nothing of the change, and still has to be this commit's."""
        run = self.carried_over(tmp_path)

        def another_kernel(report: dict) -> None:
            for record in report["validators"][0]["records"]:
                record["kernel_hash"] = "0" * 64

        run.edit(another_kernel)
        result = run.verify()
        assert result["verdict"] == "FAIL"
        assert "measured another kernel than the commit's" in errors(result)

    def test_the_same_kernel_at_a_new_schema_path_and_no_measurement_fails(self, tmp_path: Path) -> None:
        """The diff calls its point unchanged (the base holds this kernel at this key): validation benches every
        schema file the base does not have, so a file added without a measurement was skipped."""
        old = {f"{GEMM}/{'1':0>16}.json": schema(OLD_KERNEL, workload({"m": 1}, speedup=1.2))}
        new = old | {f"{GEMM}/{'5':0>16}.json": schema(OLD_KERNEL, workload({"m": 1}, speedup=1.2))}
        result = bench_gate.verify(
            repo=Repo(old, new),
            report=None,
            has_bench_paths=False,
            expect_tested=TESTED,
            expect_base=BASE,
        )
        assert result["verdict"] == "FAIL"
        (point,) = result["points"]["mandatory"]
        assert (point["change"], point["artifact_state"]) == ("unchanged_unproven", "SKIPPED / NOT_MEASURED")

    def test_a_schema_of_the_base_edited_in_place_without_a_new_point_is_carried_over_unbenched(
        self, tmp_path: Path
    ) -> None:
        """validation benches no file the base already has: an edit that leaves its kernel spec, keys and scalars
        (a description) has nothing to measure, and is listed as carried over without a measurement."""
        path = f"{GEMM}/{'1':0>16}.json"
        old = {path: schema(OLD_KERNEL, workload({"m": 1}, speedup=1.2))}
        new = {path: schema(OLD_KERNEL, workload({"m": 1}, speedup=1.2)) | {"description": "reworded"}}
        result = bench_gate.verify(
            repo=Repo(old, new),
            report=None,
            has_bench_paths=False,
            expect_tested=TESTED,
            expect_base=BASE,
        )
        assert (result["verdict"], result["counts"]["renewal"]) == ("PASS", 1)
        assert result["renewals_not_benched"] == [f"{path} m=1"]
        assert result["measurement_artifact"] == "not_required (has_bench_paths=false)"

    def test_the_targets_handed_on_say_how_many_they_are_and_why_there_are_none(self, tmp_path: Path) -> None:
        handed = bench_gate.served_targets(new_kernel_over_the_baseline(tmp_path / "new", 1.08).verify())
        assert handed["counts"] == {"mandatory": 1, "uncovered": 0, "renewal": 0}
        assert handed["no_mandatory_reason"] is None
        assert handed["targets_sha256"] == targets_contract.digest(handed)
        assert handed["shas"] == {"pr_head_sha": PR_HEAD, "tested_sha": TESTED, "base_sha": BASE}
        expected = {"expect_tested": TESTED, "expect_base": BASE, "expect_pr_head": PR_HEAD}
        assert targets_contract.problems(handed, **expected) == []
        carried = bench_gate.served_targets(self.carried_over(tmp_path / "carried").verify())
        assert (carried["mandatory"], carried["counts"]["renewal"]) == ([], 1)
        assert carried["no_mandatory_reason"] == "all_renewal"
        assert targets_contract.problems(carried, **expected) == []
        failed = bench_gate.served_targets(new_kernel_over_the_baseline(tmp_path / "slow", 1.01).verify())
        assert (failed["bench_contract_verdict"], failed["mandatory"]) == ("FAIL", [])
        assert "nothing proves the targets faster" in "\n".join(targets_contract.problems(failed, **expected))

    def gdn_prefill(self, tmp_path: Path) -> Run:
        """AKLR's gdn_prefill@1.0 as its committed schema bff41b5fef61a538.json holds it: four axes vary, and the
        contract leaves only n_slots any size. A new kernel, both workloads measured 1.08 over the baseline."""
        path = f"{GEMM.rsplit('/', 3)[0]}/gdn_prefill/impls/triton/gdn_prefill_n_v_heads16/{'7':0>16}.json"
        gdn = schema(
            NEW_KERNEL,
            workload({"n_tokens": 1024, "n_sequences": 1, "n_slots": 3, "n_starts": 2}),
            workload({"n_tokens": 2048, "n_sequences": 2, "n_slots": 4, "n_starts": 3}),
            contract="gdn_prefill@1.0",
            name="gdn_prefill_n_v_heads16",
        )
        del gdn["axes"]["k"]
        gdn["axes"]["n_v_heads"] = {"type": "const", "value": 16}
        run = Run(tmp_path, Repo({}, {path: gdn}))
        for key in (
            "n_tokens=1024,n_sequences=1,n_slots=3,n_starts=2",
            "n_tokens=2048,n_sequences=2,n_slots=4,n_starts=3",
        ):
            run.measure(path, key, 1.08, any_size=["n_slots"])
        run.write()
        return run

    def test_the_any_size_axes_handed_on_are_the_runs_records(self, tmp_path: Path) -> None:
        """Four axes of gdn_prefill vary in the schema, and the contract leaves only n_slots any size: handed on
        with every varying axis free, the second point (2048 tokens) would be matched by the first's trace."""
        honest = self.gdn_prefill(tmp_path).verify()
        assert honest["verdict"] == "PASS"
        assert [t["any_size_axes"] for t in bench_gate.served_targets(honest)["mandatory"]] == [
            ["n_slots"]
        ] * 2

    def test_a_record_cannot_let_free_an_axis_the_contracts_other_records_do_not(
        self, tmp_path: Path
    ) -> None:
        """The second gdn_prefill point (2048 tokens) with every varying axis called any size would be matched by
        the first point's trace (1024 tokens). AKLR reads a contract's any-size axes once, so two records of the
        contract that state them differently are not one run's."""
        run = self.gdn_prefill(tmp_path)
        honest = bench_gate.served_targets(run.verify())
        first, second = honest["mandatory"]
        only_first = [
            f"[aklr op] pid=101 contract=gdn_prefill@1.0 scenario={first['scenario']} point={first['point']} "
            f"result=served kernel={first['kernel_refs'][0]} reason=-"
        ]
        assert [t["pass"] for t in serve(engines(*only_first), targets=honest)["targets"]] == [True, False]

        def every_varying_axis_free(report: dict) -> None:
            free = ["n_tokens", "n_sequences", "n_slots", "n_starts"]
            report["validators"][0]["records"][1]["any_size_axes"] = free

        run.edit(every_varying_axis_free)
        result = run.verify()
        assert result["verdict"] == "FAIL"
        assert "the records of gdn_prefill@1.0 disagree on its any_size_axes" in errors(result)
        assert bench_gate.served_targets(result)["mandatory"] == []

    def test_an_any_size_axis_the_commits_schema_fixes_fails(self, tmp_path: Path) -> None:
        """`k` is 2048 in the schema: named any size, a trace of another k would be taken for the point."""
        run = new_kernel_over_the_baseline(tmp_path, 1.08, any_size=["m", "k"])
        result = run.verify()
        assert result["verdict"] == "FAIL"
        assert "name ['k'], which the commit's schema fixes" in errors(result)

    def test_a_record_without_the_contracts_any_size_axes_fails(self, tmp_path: Path) -> None:
        """A report an earlier AKLR wrote does not say which axes are free; nothing else may."""
        run = self.gdn_prefill(tmp_path)
        run.edit(lambda report: [r.pop("any_size_axes") for r in report["validators"][0]["records"]])
        assert "the record's any_size_axes None are not a list of axes" in errors(run.verify())

    def test_the_points_of_one_shape_do_not_stand_in_for_another_downstream(self, tmp_path: Path) -> None:
        """Handed on as the run recorded them, the 2048-token point is not served by a trace of the 1024-token one."""
        handed = bench_gate.served_targets(self.gdn_prefill(tmp_path).verify())
        first, second = handed["mandatory"]
        assert first["point"] != second["point"]
        only_first = [
            (
                f"[aklr op] pid=101 contract=gdn_prefill@1.0 scenario={first['scenario']} point={first['point']} "
                f"result=served kernel={first['kernel_refs'][0]} reason=-"
            )
        ]
        result = serve(engines(*only_first), targets=handed)
        assert result["verdict"] == "FAIL"
        assert [t["pass"] for t in result["targets"]] == [True, False]
        other_slots = only_first[0].replace("n_slots=3", "n_slots=4096")
        assert [t["pass"] for t in serve(engines(other_slots), targets=handed)["targets"]] == [True, False]

    @pytest.mark.parametrize("reason", [None, "", " ", 0, False, ["Qwen3.8"]])
    def test_a_registration_without_a_reason_lets_off_no_point(self, tmp_path: Path, reason) -> None:
        """Registered as another model's, every new point would be looked for in no scheduler: a registration
        that does not say why lets off nothing, and the points stay mandatory."""
        run = self.gdn_prefill(tmp_path)
        keys = [bench_gate.workload_key(record["workload"]["axes"]) for record in run.records]
        path = run.records[0]["schema_path"]
        registered = [{"schema_path": path, "workload_key": key, "reason": reason} for key in keys]
        result = run.verify(uncovered=registered)
        assert result["verdict"] == "FAIL"
        assert result["counts"] == {"mandatory": 2, "uncovered": 0, "renewal": 0}
        assert "an UNCOVERED point needs its reason, a non-empty string" in errors(result)

    def test_the_schemas_of_a_directory_are_read_once_however_many_workloads(self, tmp_path: Path) -> None:
        """Every passing point asks which names its kernel is traced under: the op's impls/ directory is read once
        for the commit, not once per point and file."""
        reads = {}
        for n in (1, 40):
            neighbours = {
                f"{GEMM.rsplit('/', 1)[0]}/gemm_n16_k{4096 + i}/{i:0>16}.json": schema(
                    OLD_KERNEL + f"# {i}\n", workload({"m": 1}), name=f"gemm_n16_k{4096 + i}"
                )
                for i in range(1, 30)
            }
            path = f"{GEMM}/{'2':0>16}.json"
            tree = neighbours | {path: schema(NEW_KERNEL, *(workload({"m": m}) for m in range(1, n + 1)))}
            run = Run(tmp_path / str(n), Repo(dict(neighbours), tree))
            for m in range(1, n + 1):
                run.measure(path, f"m={m}", 1.08)
            run.write()
            result = run.verify()
            assert (result["verdict"], result["counts"]["mandatory"]) == ("PASS", n)
            reads[n] = dict(run.repo.reads)
        assert reads[40] == reads[1]
        assert reads[1]["texts_at"] <= 2 and reads[1]["text_at"] <= 2

    def test_the_kernel_hash_is_aklrs(self) -> None:
        """Pinned against AKLR's KernelSpec.content_hash (20c56897f) for this kernel: only the entry point and the
        sources count, as json with sorted keys and no ASCII escapes."""
        kernel = {
            "language": "triton",
            "targets": [{"arch": "gfx950", "hardware": "MI355X"}],
            "requires": {"triton": ">=3.8"},
            "author": "someone",
            "entry_point": "kernel.py::run",
            "sources": [
                {"path": "helper.py", "content": "X = 1\n"},
                {
                    "path": "kernel.py",
                    "content": "def run(*, a, b, out, **_):\n    out.copy_(a @ b.mT)\n# café\n",
                },
            ],
        }
        aklrs = "38f52330ea103b0349dc346b261581c491ad1b545c8208096b9d5c8da9e33a55"
        assert bench_gate.kernel_hash(kernel) == aklrs
        assert bench_gate.kernel_hash(kernel | {"author": "another", "requires": {}}) == aklrs

    def test_a_measurement_said_to_be_due_and_no_report_fails(self, tmp_path: Path) -> None:
        """has_bench_paths=true without report.json: nothing says what was measured, whatever the diff holds."""
        tree = {f"{GEMM}/{'1':0>16}.json": schema(OLD_KERNEL, workload({"m": 1}, speedup=1.2))}
        for mode, expected in (("pr", {"expect_base": BASE}), ("full", {})):
            result = bench_gate.verify(
                repo=Repo(tree, dict(tree)),
                report=None,
                mode=mode,
                has_bench_paths=True,
                expect_tested=TESTED,
                **expected,
            )
            assert result["verdict"] == "FAIL", mode
            assert "has_bench_paths=true and no report.json" in errors(result)

    def test_a_report_is_not_taken_at_its_own_word_for_the_commits(self, tmp_path: Path) -> None:
        """Without the commits this stage runs, a run measured on any commit and base would pass."""
        run = new_kernel_over_the_baseline(tmp_path, 1.08)
        for missing in ("expect_tested", "expect_base"):
            result = run.verify(**{missing: None})
            assert result["verdict"] == "FAIL", missing
            assert f"[INVALID CONFIG] --{missing.replace('_', '-')} is required" in errors(result)

    def test_the_pull_requests_head_is_the_commit_measured_unless_another_is_named(
        self, tmp_path: Path
    ) -> None:
        """--pr-head is for a run of the merge commit. Left out, the run was of the head itself, and the next gate
        reads the targets the same way; a head that was named has to be named to the next gate too."""
        run = new_kernel_over_the_baseline(tmp_path, 1.08)
        plain = run.verify(expect_pr_head=None)
        assert (plain["verdict"], plain["errors"]) == ("PASS", [])
        assert plain["shas"] == {"pr_head_sha": TESTED, "tested_sha": TESTED, "base_sha": BASE}
        handed = bench_gate.served_targets(plain)
        assert targets_contract.problems(handed, expect_tested=TESTED, expect_base=BASE) == []
        assert (
            targets_contract.problems(handed, expect_tested=TESTED, expect_base=BASE, expect_pr_head=TESTED)
            == []
        )
        merged = bench_gate.served_targets(run.verify())  # measured on the merge commit of PR_HEAD
        assert merged["shas"]["pr_head_sha"] == PR_HEAD
        assert (
            targets_contract.problems(merged, expect_tested=TESTED, expect_base=BASE, expect_pr_head=PR_HEAD)
            == []
        )
        unsaid = targets_contract.problems(merged, expect_tested=TESTED, expect_base=BASE)
        assert len(unsaid) == 1 and "say so with --expect-pr-head" in unsaid[0]
        assert "is not the commit measured" in errors(run.verify(expect_pr_head="d" * 40))

    def test_a_pull_requests_points_cannot_be_narrowed_to_some_schemas(self, tmp_path: Path) -> None:
        """--target-path is for a run without a base; on a pull request it would let a slow point out."""
        old = {
            f"{NORM}/{'9':0>16}.json": schema(
                OLD_KERNEL, workload({"n": 1}, speedup=1.3), contract="rmsnorm@1.0"
            )
        }
        fast, slow = f"{GEMM}/{'2':0>16}.json", f"{GEMM}/{'3':0>16}.json"
        new = old | {
            fast: schema(NEW_KERNEL, workload({"m": 1})),
            slow: schema(NEW_KERNEL + "# again\n", workload({"m": 1})),
        }
        run = Run(tmp_path, Repo(old, new))
        run.measure(fast, "m=1", 1.2)
        run.measure(slow, "m=1", 1.01)
        run.write()
        assert run.verify()["verdict"] == "FAIL"
        narrowed = run.verify(target_paths=[fast])
        assert narrowed["verdict"] == "FAIL"
        assert "[INVALID CONFIG] --target-path is for a run without a base" in errors(narrowed)
        assert [p["pass"] for p in narrowed["points"]["mandatory"]] == [True, False]

    def test_a_target_path_that_names_nothing_benched_fails(self, tmp_path: Path) -> None:
        path = f"{GEMM}/{'2':0>16}.json"
        run = Run(tmp_path, Repo(None, {path: schema(NEW_KERNEL, workload({"m": 1}))}), base=None)
        run.measure(path, "m=1", 1.08, threshold="retain", is_released=False)
        run.write()
        assert run.verify(mode="full", target_paths=[path])["verdict"] == "PASS"
        result = run.verify(mode="full", target_paths=[f"{GEMM}/{'7':0>16}.json"])
        assert result["verdict"] == "FAIL"
        assert "--target-path names no benched kernel schema" in errors(result)

    def test_a_commit_the_checkout_does_not_have_fails(self, tmp_path: Path) -> None:
        run = new_kernel_over_the_baseline(tmp_path, 1.08)
        run.write(tested="d" * 40)
        result = run.verify(expect_tested="d" * 40)
        assert result["verdict"] == "FAIL"
        assert "this checkout has no commit dddddddddddd" in errors(result)

    def test_a_benched_schema_the_commit_does_not_hold_fails(self, tmp_path: Path) -> None:
        """A file the checkout cannot show is not a file the change deleted."""
        run = new_kernel_over_the_baseline(tmp_path, 1.01)
        del run.repo.trees[TESTED][f"{GEMM}/{'2':0>16}.json"]
        result = run.verify()
        assert result["verdict"] == "FAIL"
        assert "which the commit cccccccccccc does not hold" in errors(result)

    @pytest.mark.parametrize(
        "moved",
        [
            {"language": "hip"},
            {"targets": [{"arch": "gfx942", "hardware": "MI300X"}]},
            {"requires": {"triton": ">=9"}},
        ],
        ids=["language", "targets", "requires"],
    )
    def test_the_same_sources_as_another_kernel_spec_are_a_new_kernel(
        self, tmp_path: Path, moved: dict
    ) -> None:
        """validation's test of an unchanged kernel is its whole spec but the author: the same sources for another
        language, device or toolchain are planned as new, at Hard Entry, and are held to 5% here."""
        path = f"{GEMM}/{'1':0>16}.json"
        held = schema(OLD_KERNEL, workload({"m": 1}, speedup=1.2))
        held["kernel"] |= moved
        run = Run(tmp_path, Repo({path: held}, {path: schema(OLD_KERNEL, workload({"m": 1}, speedup=1.2))}))
        run.measure(path, "m=1", 1.01)
        run.write()
        result = run.verify()
        assert result["verdict"] == "FAIL"
        assert result["points"]["mandatory"][0]["change"] == "new_kernel"

    def test_an_author_alone_does_not_make_a_new_kernel(self, tmp_path: Path) -> None:
        path = f"{GEMM}/{'1':0>16}.json"
        held = schema(OLD_KERNEL, workload({"m": 1}, speedup=1.2))
        held["kernel"]["author"] = "someone"
        run = Run(tmp_path, Repo({path: held}, {path: schema(OLD_KERNEL, workload({"m": 1}, speedup=1.2))}))
        run.measure(path, "m=1", 1.0, threshold="retain", defends=True, holds=True)
        run.write()
        result = run.verify()
        assert (result["verdict"], result["counts"]["renewal"]) == ("PASS", 1)

    def test_an_unchanged_point_validation_does_not_hold_is_judged_as_new(self, tmp_path: Path) -> None:
        """The base's kernel does not run on this device or toolchain: the run planned the point as new."""
        path = f"{GEMM}/{'1':0>16}.json"
        tree = {path: schema(OLD_KERNEL, workload({"m": 1}, speedup=1.2), workload({"m": 2}))}
        run = Run(tmp_path, Repo({path: schema(OLD_KERNEL, workload({"m": 1}, speedup=1.2))}, tree))
        run.measure(path, "m=1", 1.01, threshold="hard_entry", defends=False, holds=False)
        run.measure(path, "m=2", 1.2, threshold="hard_entry", defends=False, holds=False)
        run.write()
        result = run.verify()
        assert result["verdict"] == "FAIL"
        changes = {p["workload_key"]: p["change"] for p in result["points"]["mandatory"]}
        assert changes == {"m=1": "unchanged_not_held", "m=2": "new_point"}

    def test_the_real_checkout_is_read_through_git(self, tmp_path: Path) -> None:
        """GitRepo against a repository of two commits: what changed, what a directory held, a file's text."""
        import subprocess

        def git(*args: str) -> str:
            argv = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(tmp_path), *args]
            return subprocess.run(argv, check=True, capture_output=True, text=True).stdout.strip()

        old, new = f"{GEMM}/{'1':0>16}.json", f"{GEMM}/{'2':0>16}.json"
        git("init", "-q")
        (tmp_path / old).parent.mkdir(parents=True)
        (tmp_path / old).write_text(json.dumps(schema(OLD_KERNEL, workload({"m": 1}, speedup=1.2))))
        git("add", "-A")
        git("commit", "-q", "-m", "base")
        base = git("rev-parse", "HEAD")
        (tmp_path / new).write_text(json.dumps(schema(NEW_KERNEL, workload({"m": 1}))))
        git("add", "-A")
        git("commit", "-q", "-m", "change")
        tested = git("rev-parse", "HEAD")
        repo = bench_gate.GitRepo(tmp_path)
        assert repo.changed_paths(base, tested) == [new]
        assert repo.paths_at(base, GEMM.rsplit("/", 2)[0]) == [old]
        assert repo.text_at(base, new) is None
        assert repo.is_ancestor(base, tested) and not repo.is_ancestor(tested, base)
        assert not repo.is_ancestor("f" * 40, tested)
        assert repo.is_commit(base) and not repo.is_commit("f" * 40)
        with pytest.raises(
            ValueError, match="git show ffffffffffff"
        ):  # a commit git does not have: not a deletion
            repo.text_at("f" * 40, old)
        (target,) = bench_gate.derive_targets(repo, base, tested, [])
        assert (target["schema_path"], target["change"]) == (new, "new_kernel")


BOOT = "g3-on-20261217"
SGLANG = "1.0.1.dev99"
K2048 = {
    "schema_path": f"{GEMM}/{'2':0>16}.json",
    "workload_key": "m=1,k=2048",
    "contract_id": "gemm@1.0",
    "scenario": "gemm_n16",
    "point": "m=1,k=2048",
    "any_size_axes": ["m"],
    "kernel_refs": ["triton:gemm_n16_k2048:aaaaaaaaaaaa"],
    "kernel_hash": "a" * 64,
}
OLD_REF = "triton:gemm_n16_k4096:bbbbbbbbbbbb"
GDN = {
    "schema_path": "aklr/plugins/sglang/models/qwen3_5/impls/triton/gdn_prefill_n_v_heads32/0000000000000007.json",
    "workload_key": "n_v_heads=32,prefill_len=4096",
    "contract_id": "gdn_prefill@1.0",
    "scenario": "gdn_prefill_n_v_heads32",
    "point": "n_v_heads=32,prefill_len=4096",
    "any_size_axes": [],
    "kernel_refs": ["triton:gdn_prefill_n_v_heads32:cccccccccccc"],
    "kernel_hash": "c" * 64,
}


def applied(role: str, pid: int, *, routes=served_gate.REQUIRED_ROUTES, of: int | None = None) -> str:
    total = len(routes) if of is None else of
    return (
        f"[2026-12-17 10:00:00] WARNING aklr applied {len(routes)}/{total} sglang hooks on sglang {SGLANG}; "
        f"role={role} pid={pid} targets={','.join(routes)}"
    )


def op(
    pid: int, target: dict, *, point: str | None = None, kernel: str | None = None, reason: str = "-"
) -> str:
    """An `[aklr op]` line of the target's contract: served by `kernel` (default the target's), a fallback for
    `reason`, unkeyed when `point` is `-`."""
    unkeyed = point == "-"
    result = "served" if reason == "-" else "fallback"
    return (
        f"[aklr op] pid={pid} contract={target['contract_id']} scenario={'-' if unkeyed else target['scenario']} "
        f"point={point or target['point']} result={result} "
        f"kernel={'-' if result == 'fallback' else kernel or target['kernel_refs'][0]} reason={reason}"
    )


def engine(*lines: str, scheduler: int = 101, roles=("engine", "scheduler", "detokenizer")) -> str:
    """An engine's log: its processes' confirmations (the scheduler at pid `scheduler`), then `lines`."""
    pids = {"engine": scheduler - 1, "scheduler": scheduler, "detokenizer": scheduler + 1}
    return "\n".join([*(applied(role, pids[role]) for role in roles), *lines])


def engines(*lines: str, count: int = 4) -> dict[str, str]:
    """`count` engines, each with the same lines under its own scheduler's pid (written for pid 101)."""
    logs = {}
    for index in range(count):
        pid = 101 + 10 * index
        logs[f"engine_{index}"] = engine(
            *(line.replace("pid=101 ", f"pid={pid} ") for line in lines), scheduler=pid
        )
    return logs


def handed_on(*targets: dict, uncovered: tuple = (), renewals: int = 0) -> dict:
    """The targets as gates/verify_bench_contract.py hands them on once it passed, for a pull request."""
    mandatory, uncovered = json.loads(json.dumps(targets)), json.loads(json.dumps(uncovered))
    has_bench_paths = bool(mandatory or uncovered or renewals)
    reason = None
    if not mandatory:
        reason = "all_uncovered" if uncovered else "all_renewal" if renewals else "route_only"
    return seal(
        {
            "targets_version": targets_contract.TARGETS_VERSION,
            "shas": {"pr_head_sha": PR_HEAD, "tested_sha": TESTED, "base_sha": BASE},
            "mode": "pr",
            "has_bench_paths": has_bench_paths,
            "measurement_artifact": "required" if has_bench_paths else "not_required (has_bench_paths=false)",
            "bench_contract_verdict": "PASS",
            "counts": {"mandatory": len(mandatory), "uncovered": len(uncovered), "renewal": renewals},
            "no_mandatory_reason": reason,
            "mandatory": mandatory,
            "uncovered": uncovered,
        }
    )


def seal(targets: dict) -> dict:
    """The file with its digest taken again, as one rewritten whole would be."""
    return targets | {"targets_sha256": targets_contract.digest(targets)}


def serve(logs: dict[str, str], *targets: dict, **options) -> dict:
    options.setdefault("expected_engines", 4)
    options.setdefault("targets", handed_on(*targets))
    options.setdefault("expect_tested", TESTED)
    options.setdefault("expect_base", BASE)
    options.setdefault("expect_pr_head", PR_HEAD)
    options.setdefault("aiter_mode", "image")
    return served_gate.verify(logs, **options)


def states(result: dict, target: int = 0) -> dict[str, str]:
    return {label: answer["state"] for label, answer in result["targets"][target]["engines"].items()}


class TestTargetServed:
    def test_a_target_served_by_its_kernel_in_every_scheduler_passes(self) -> None:
        result = serve(engines(op(101, K2048)), K2048)
        assert (result["verdict"], result["errors"]) == ("PASS", [])
        assert [e["schedulers"] for e in result["engines"].values()] == [
            ["engine_0 pid=101"],
            ["engine_1 pid=111"],
            ["engine_2 pid=121"],
            ["engine_3 pid=131"],
        ]
        assert set(states(result).values()) == {"served"}

    def test_an_any_size_axis_is_the_calls_own_size(self) -> None:
        """The line of a served call carries the call's m; the target's m=1 is the size it was measured at."""
        assert serve(engines(op(101, K2048, point="m=37,k=2048")), K2048)["verdict"] == "PASS"
        assert serve(engines(op(101, K2048, point="m=37,k=4096")), K2048)["verdict"] == "FAIL"

    def test_a_line_and_a_schema_are_compared_on_the_axes_both_name(self) -> None:
        """AKLR's fused_moe as its schemas and its traces write it: the schema file states sizes the contract's
        domain derives from others (gate_up_rows), which no line carries, and leaves out an axis the contract fills
        with a default (global_experts=1), which every line carries."""
        moe = {
            "schema_path": "aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_model_dim4096/0000000000000009.json",
            "workload_key": "n_tokens=8",
            "contract_id": "fused_moe@1.0",
            "scenario": "fused_moe_model_dim4096",
            "point": "n_tokens=8,model_dim=4096,inter_dim=256,gate_up_rows=512",
            "any_size_axes": [],
            "kernel_refs": ["flydsl:fused_moe_model_dim4096:dddddddddddd"],
            "kernel_hash": "d" * 64,
        }
        traced = "n_tokens=8,model_dim=4096,inter_dim=256,global_experts=1"
        assert serve(engines(op(101, moe, point=traced)), moe)["verdict"] == "PASS"
        # an axis both name, at another value: another point of the contract
        for other in ("n_tokens=16,model_dim=4096,inter_dim=256,global_experts=1",
                      "n_tokens=8,model_dim=4096,inter_dim=512,global_experts=1"):  # fmt: skip
            result = serve(engines(op(101, moe, point=other)), moe)
            assert result["verdict"] == "FAIL" and set(states(result).values()) == {"other_point_only"}
        # the workload's own axis is not in the line: nothing says the line is of this workload
        result = serve(engines(op(101, moe, point="model_dim=4096,inter_dim=256,global_experts=1")), moe)
        assert result["verdict"] == "FAIL"
        # another scenario's line, the same axes: the schema's name spells the sizes it fixes
        other = op(101, moe, point=traced).replace(
            "scenario=fused_moe_model_dim4096", "scenario=fused_moe_model_dim4096_global_experts257"
        )
        assert serve(engines(other), moe)["verdict"] == "FAIL"

    def test_the_old_kernel_serving_another_point_of_the_contract_does_not_stand_in(self) -> None:
        """Case 7: gemm@1.0 is served at k=4096 by the kernel the base had; the change's k=2048 never is."""
        result = serve(engines(op(101, K2048, point="m=8,k=4096", kernel=OLD_REF)), K2048)
        assert result["verdict"] == "FAIL"
        assert set(states(result).values()) == {"other_point_only"}
        assert f"m=8,k=4096 by {OLD_REF}" in errors(result)

    def test_the_old_kernel_serving_the_targets_own_point_fails(self) -> None:
        result = serve(engines(op(101, K2048, kernel=OLD_REF)), K2048)
        assert result["verdict"] == "FAIL"
        assert set(states(result).values()) == {"other_kernel"}

    def test_a_target_that_falls_back_keyed_fails_with_its_reason(self) -> None:
        result = serve(engines(op(101, K2048, reason="not_qualified")), K2048)
        assert result["verdict"] == "FAIL"
        assert "fallback: its point falls back: ['not_qualified']" in errors(result)

    def test_only_an_unkeyed_fallback_of_the_targets_contract_fails(self) -> None:
        """Case 8: gdn_prefill logs `scenario=- point=-` (out_of_contract) and nothing else: the call may have been
        the target's and may not; it is not moved to UNCOVERED."""
        result = serve(engines(op(101, GDN, point="-", reason="out_of_contract")), GDN)
        assert result["verdict"] == "FAIL"
        assert set(states(result).values()) == {"unkeyed_only"}
        assert result["uncovered"] == []

    def test_an_unkeyed_fallback_beside_the_served_target_is_listed_and_fails_nothing(self) -> None:
        """Case 8, the other way: the target is served; another shape of its contract falls back unkeyed."""
        result = serve(engines(op(101, GDN), op(101, GDN, point="-", reason="out_of_contract")), GDN)
        assert (result["verdict"], result["errors"]) == ("PASS", [])
        warnings = result["unkeyed_fallback_warnings"]
        assert len(warnings) == 4
        assert (warnings[0]["contract"], warnings[0]["reason"]) == ("gdn_prefill@1.0", "out_of_contract")
        assert warnings[0]["is_a_targets_contract"] is True

    def test_a_target_that_only_falls_back_unkeyed_is_not_served(self) -> None:
        unkeyed = op(101, GDN, point="-", reason="out_of_contract")
        failed = serve(engines(unkeyed), GDN)
        assert failed["verdict"] == "FAIL"
        assert "its contract only falls back unkeyed (out_of_contract)" in errors(failed)

    def test_a_detokenizer_that_hooked_everything_does_not_stand_in_for_the_scheduler(self) -> None:
        """Case 9: three engines are whole; one logged its engine's and its detokenizer's confirmation only."""
        logs = engines(op(101, K2048))
        logs["engine_3"] = engine(op(131, K2048), scheduler=131, roles=("engine", "detokenizer"))
        result = serve(logs, K2048)
        assert result["verdict"] == "FAIL"
        assert "[engine_3] no `aklr applied` line of role scheduler" in errors(result)
        assert "which does not stand in for it" in errors(result)
        # the op line of pid 131 is of no bound scheduler: it is not read
        assert "engine_3 pid=131" not in states(result)

    def test_a_list_of_roles_without_the_scheduler_is_refused(self) -> None:
        result = serve(engines(op(101, K2048)), K2048, required_roles=("detokenizer",))
        assert result["verdict"] == "FAIL"
        assert errors(result).startswith("[INVALID CONFIG] required_roles=['detokenizer']")

    def test_a_scheduler_without_one_of_the_required_routes_fails(self) -> None:
        logs = engines(op(101, K2048))
        seven = served_gate.REQUIRED_ROUTES[:-1]
        logs["engine_1"] = "\n".join(
            [
                applied("engine", 110),
                applied("scheduler", 111, routes=seven),
                applied("detokenizer", 112),
                op(111, K2048),
            ]
        )
        result = serve(logs, K2048)
        assert result["verdict"] == "FAIL"
        assert "[engine_1 pid=111] applied 7/7 hooks and names 7, without" in errors(result)
        assert served_gate.REQUIRED_ROUTES[-1] in errors(result)

    @pytest.mark.parametrize(("count", "error"), [(5, "[UNEXPECTED ENGINES]"), (3, "[MISSING ENGINES]")])
    def test_the_engines_are_the_ones_expected_no_more_no_fewer(self, count: int, error: str) -> None:
        result = serve(engines(op(101, K2048), count=count), K2048)
        assert result["verdict"] == "FAIL"
        assert error in errors(result)

    def test_engines_named_beforehand_are_checked_by_name(self) -> None:
        logs = engines(op(101, K2048))
        named = serve(logs, K2048, expected_engines=["engine_0", "engine_1", "engine_2", "engine_9"])
        assert "[MISSING ENGINES] no log of ['engine_9']" in errors(named)
        assert "[UNEXPECTED ENGINES] logs of engines outside the expected set: ['engine_3']" in errors(named)

    @pytest.mark.parametrize(
        "line",
        [
            "ERROR Failed to load plugin aklr from group sglang.srt.plugins",
            "ERROR Failed to execute general plugin: aklr",
            "ERROR Failed to apply hooks to sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet.forward",
            "aklr: sglang applied 7 of the 8 hooks AKLR registered, not sglang.srt.models.qwen2_moe...",
        ],
    )
    def test_a_plugin_that_did_not_load_or_apply_fails_the_engine(self, line: str) -> None:
        logs = engines(op(101, K2048))
        logs["engine_2"] += "\n" + line
        result = serve(logs, K2048)
        assert result["verdict"] == "FAIL"
        assert f"[engine_2] {line}" in errors(result)

    def test_a_confirmation_without_its_identity_fails(self) -> None:
        logs = engines(op(101, K2048))
        logs["engine_0"] += "\nWARNING aklr applied 8/8 sglang hooks on sglang 1.0.1.dev99"
        assert "without role and pid" in errors(serve(logs, K2048))

    def provider(
        self,
        pid: int,
        *,
        role: str = "scheduler",
        mode: str = "1",
        enabled: str = "aklr",
        asks: str = "true",
        kill: str = "false",
        source: str = "x",
    ) -> str:
        return (
            f"WARNING aklr aiter_provider status; role={role} pid={pid} aiter_plugin={mode} "
            f"enabled={enabled} asks_aklr={asks} kill_switch={kill} config_source={source} "
            "eligible_ops=gemm_a16w16:1,fused_moe:2"
        )

    def test_on_the_stacks_aiter_the_scheduler_must_say_aiter_asks_aklr(self) -> None:
        asking = engines(op(101, K2048), self.provider(101))
        assert serve(asking, K2048, aiter_mode="stack")["verdict"] == "PASS"
        assert serve(engines(op(101, K2048)), K2048, aiter_mode="image")["verdict"] == "PASS"

    def test_which_aiter_the_engines_were_started_on_is_the_callers_to_say(self) -> None:
        result = serve(engines(op(101, K2048)), K2048, aiter_mode=None)
        assert result["verdict"] == "FAIL"
        assert "[INVALID CONFIG] aiter_mode=None" in errors(result)

    @pytest.mark.parametrize(
        "line",
        [{}, {"asks": "false", "kill": "true"}, {"mode": "capture", "enabled": "none", "asks": "false"}],
        ids=["asking", "kill_switch", "capture"],
    )
    def test_a_start_that_asked_for_the_provider_is_not_passed_as_the_images_own_aiter(
        self, line: dict
    ) -> None:
        """The scheduler logged its provider line, so AKLR_AITER_PLUGIN was set for this start: a gate told
        `image` would never look at it, and a scheduler behind aiter's kill switch would pass."""
        result = serve(engines(op(101, K2048), self.provider(101, **line)), K2048, aiter_mode="image")
        assert result["verdict"] == "FAIL"
        assert "[AITER PROVIDER UNEXPECTED]" in errors(result)

    def test_a_provider_line_of_another_role_under_the_schedulers_pid_fails(self) -> None:
        """A healthy line that says `role=detokenizer` and carries the scheduler's pid is not the scheduler's."""
        result = serve(
            engines(op(101, K2048), self.provider(101, role="detokenizer")), K2048, aiter_mode="stack"
        )
        assert result["verdict"] == "FAIL"
        assert "its provider line says role=detokenizer, its confirmation ['scheduler']" in errors(result)
        assert "aiter does not ask AKLR in the scheduler" in errors(result)

    def test_under_capture_the_scheduler_confirms_aiter_is_there_and_not_killed(self) -> None:
        capture = {"mode": "capture", "enabled": "none", "asks": "false"}
        assert (
            serve(engines(op(101, K2048), self.provider(101, **capture)), K2048, aiter_mode="capture")[
                "verdict"
            ]
            == "PASS"
        )
        killed = capture | {"kill": "true"}
        result = serve(engines(op(101, K2048), self.provider(101, **killed)), K2048, aiter_mode="capture")
        assert "[AITER PROVIDER UNCONFIRMED]" in errors(result)
        stack = serve(engines(op(101, K2048), self.provider(101)), K2048, aiter_mode="capture")
        assert "[AITER PROVIDER UNCONFIRMED]" in errors(stack)

    @pytest.mark.parametrize(
        "line",
        [
            None,
            {"enabled": "none", "asks": "false", "source": "default-deny"},
            {"asks": "false", "kill": "true"},
            {"enabled": "none", "asks": "false", "kill": "-", "source": "absent"},
        ],
        ids=["no_line", "default_deny", "kill_switch", "no_plugin_interface"],
    )
    def test_on_the_stacks_aiter_a_scheduler_aiter_does_not_ask_aklr_in_fails(self, line) -> None:
        """AKLR_AITER_PLUGIN did not reach the scheduler (no line), or aiter will not ask AKLR."""
        lines = [op(101, K2048)] + ([] if line is None else [self.provider(101, **line)])
        result = serve(engines(*lines), K2048, aiter_mode="stack")
        assert result["verdict"] == "FAIL"
        assert "[AITER PROVIDER UNCONFIRMED]" in errors(result)

    def test_the_detokenizers_provider_line_does_not_stand_in_for_the_schedulers(self) -> None:
        logs = engines(op(101, K2048), self.provider(102))
        assert "[AITER PROVIDER UNCONFIRMED]" in errors(serve(logs, K2048, aiter_mode="stack"))

    def test_a_change_without_a_kernel_needs_the_routes_applied_and_the_weight_epoch_moving(self) -> None:
        epochs = [
            f"aklr weight epoch {n} (end_weight_update): 0 callbacks, weight_loader on 700 of 700 parameters"
            for n in (1, 2, 3)
        ]
        result = serve(engines(*epochs), expect_weight_epochs=3)
        assert (result["verdict"], result["targets"]) == ("PASS", [])
        assert result["measurement_artifact"] == "not_required (has_bench_paths=false)"
        short = serve(engines(*epochs[:2]), expect_weight_epochs=3)
        assert "weight epochs [1, 2], expected 1..3" in errors(short)

    def test_a_registered_uncovered_point_is_reported_and_never_required(self) -> None:
        targets = handed_on(K2048, uncovered=[GDN | {"reason": "Qwen3.8's shape"}])
        result = serve(engines(op(101, K2048)), targets=targets)
        assert result["verdict"] == "PASS"
        assert set(result["uncovered"][0]["engines"].values()) == {"absent"}

    def test_one_engine_that_never_served_the_target_fails_unless_any_engine_is_enough(self) -> None:
        logs = engines(op(101, K2048))
        logs["engine_3"] = engine(scheduler=131)
        assert "[engine_3 pid=131] target not served" in errors(serve(logs, K2048))
        assert serve(logs, K2048, require="any")["verdict"] == "PASS"

    def test_the_baseline_arm_has_every_engine_and_nothing_of_aklr(self) -> None:
        native = {f"engine_{i}": "INFO server ready\nINFO Loaded plugin sgl_amd_mono" for i in range(4)}
        off = {"aklr_enabled": False, "expected_engines": 4}
        assert served_gate.verify(native, **off)["verdict"] == "PASS"
        leaked = dict(native) | {"engine_2": engine(op(101, K2048))}
        result = served_gate.verify(leaked, **off)
        assert result["verdict"] == "FAIL"
        assert "[engine_2] AKLR is off and the log has 3 aklr applied lines" in errors(result)
        assert "[engine_2] AKLR is off and the log has 1 [aklr op] lines" in errors(result)
        assert "[MISSING ENGINES]" in errors(
            served_gate.verify(native, aklr_enabled=False, expected_engines=5)
        )

    @pytest.mark.parametrize(
        "kernel",
        [
            "hip:another_name:aaaaaaaaaaaa",
            "triton:gemm_n16_k4096:aaaaaaaaaaaa",
            "triton:gemm_n16_k2048:aaaaaaaaaaab",
        ],
    )
    def test_a_kernel_is_the_targets_by_its_whole_name(self, kernel: str) -> None:
        """Another language or schema name before the same hash prefix is not one of the names the commit's
        schemas give the kernel."""
        result = serve(engines(op(101, K2048, kernel=kernel)), K2048)
        assert result["verdict"] == "FAIL"
        assert set(states(result).values()) == {"other_kernel"}

    @pytest.mark.parametrize(
        ("change", "problem"),
        [
            (lambda t: [t.pop(k) for k in ("mandatory", "uncovered", "counts")], "are missing"),
            (lambda t: t.pop("mode"), "['mode'] are missing"),
            (lambda t: t["shas"].pop("pr_head_sha"), "not pr_head_sha, tested_sha and base_sha"),
            (lambda t: t["shas"].update(base_sha=None), "mode pr without a base commit"),
            (lambda t: t["shas"].update(pr_head_sha="d" * 40), "--expect-pr-head"),
            (lambda t: t["shas"].update(base_sha="e" * 40), "--expect-base"),
            (lambda t: t["shas"].update(tested_sha="d" * 40), "the targets are of dddd"),
            (lambda t: t.update(mode="nightly"), "mode 'nightly' is not one of"),
            (lambda t: t["counts"].pop("renewal"), "are not the mandatory, uncovered and renewal counts"),
            (
                lambda t: t["counts"].update(renewal=True),
                "are not the mandatory, uncovered and renewal counts",
            ),
            (lambda t: t.update(mandatory=[]), "0 mandatory targets, counted 1"),
            (
                lambda t: t["mandatory"][0].update(kernel_refs=["triton:old:bbbbbbbbbbbb"]),
                "not names of its kernel_hash",
            ),
            (lambda t: t["mandatory"][0].pop("scenario"), "['scenario'] missing, empty or of another type"),
            (
                lambda t: t["mandatory"][0].update(any_size_axes=["m", "x"]),
                "any_size_axes are not axes of its point",
            ),
            (
                lambda t: t["mandatory"][0].update(any_size_axes=["m", "k"]),
                "every axis of its point is any size",
            ),
            (lambda t: t.update(targets_version=1), "targets_version 1"),
            (lambda t: t.update(has_bench_paths=False), "no bench paths, and 1 targets"),
            (
                lambda t: t.update(no_mandatory_reason="route_only"),
                "1 mandatory targets and a reason for none",
            ),
            (lambda t: t.update(extra=1), "fields ['extra'] this gate does not read"),
        ],
        ids=[
            "cut_short",
            "no_mode",
            "no_pr_head",
            "pr_without_base",
            "another_pr_head",
            "another_base",
            "another_commit",
            "unknown_mode",
            "no_renewal_count",
            "renewal_count_not_int",
            "emptied",
            "another_kernel",
            "no_scenario",
            "free_axes",
            "every_axis_free",
            "version",
            "no_bench_paths",
            "reason_beside_targets",
            "unknown_field",
        ],
    )
    def test_a_targets_file_that_is_not_whole_or_not_this_runs_fails(self, change, problem: str) -> None:
        """Each change made and the digest taken again, as a file rewritten whole would be: the digest shows a
        file cut short, the fields themselves what was rewritten."""
        targets = handed_on(K2048)
        change(targets)
        result = serve(engines(), targets=seal(targets))
        assert result["verdict"] == "FAIL"
        assert "[INVALID TARGETS]" in errors(result)
        assert problem in errors(result)

    @pytest.mark.parametrize(
        "field", ["mode", "shas", "counts", "no_mandatory_reason", "mandatory", "has_bench_paths"]
    )
    def test_a_targets_file_changed_after_its_digest_fails(self, field: str) -> None:
        targets = handed_on(K2048)
        targets[field] = {
            "mode": "full",
            "shas": {},
            "counts": {},
            "mandatory": [],
            "has_bench_paths": False,
        }.get(field, "route_only")
        assert "the file is not the one its digest was taken of" in errors(serve(engines(), targets=targets))

    @pytest.mark.parametrize(
        ("reason", "renewals", "uncovered", "accepted"),
        [
            ("all_renewal", 3, (), True),
            ("all_renewal", 0, (), False),
            ("route_only", 0, (), True),
            ("route_only", 2, (), True),
            ("all_uncovered", 0, ("gdn",), True),
            ("all_uncovered", 3, (), False),
            ("no_kernel_points", 0, (), True),
            ("no_kernel_points", 3, (), False),
            (None, 3, (), False),
            ("the targets were lost", 3, (), False),
        ],
    )
    def test_no_target_needs_a_reason_the_file_bears_out(
        self, reason, renewals: int, uncovered: tuple, accepted: bool
    ) -> None:
        listed = tuple(GDN | {"reason": "Qwen3.8's shape"} for _ in uncovered)
        targets = handed_on(uncovered=listed, renewals=renewals)
        has_bench_paths = reason != "route_only"
        targets.update(
            no_mandatory_reason=reason,
            has_bench_paths=has_bench_paths,
            measurement_artifact="required" if has_bench_paths else "not_required (has_bench_paths=false)",
        )
        result = serve(engines(), targets=seal(targets))
        assert (result["verdict"] == "PASS") is accepted, errors(result)

    def test_a_full_run_without_a_base_needs_no_base(self) -> None:
        targets = handed_on(K2048)
        targets["mode"] = "full_no_base"
        targets["shas"]["base_sha"] = None
        logs = engines(op(101, K2048))
        assert (
            serve(logs, K2048, targets=seal(targets), expect_base=None, expect_pr_head=None)["verdict"]
            == "PASS"
        )
        targets["shas"]["base_sha"] = BASE
        assert "mode full_no_base with base_sha" in errors(serve(logs, K2048, targets=seal(targets)))

    def test_an_all_renewal_file_of_another_commit_fails_though_rewritten_for_this_one(self) -> None:
        """Last week's file of a change that only carried points over, its tested commit rewritten to this run's:
        the base and the pull request's head it names are still last week's."""
        old = handed_on(renewals=3)
        old["shas"] = {"pr_head_sha": "1" * 40, "tested_sha": TESTED, "base_sha": "2" * 40}
        result = serve(engines(), targets=seal(old))
        assert result["verdict"] == "FAIL"
        assert "--expect-base" in errors(result) and "--expect-pr-head" in errors(result)

    @pytest.mark.parametrize("reason", [None, "", "  ", 3, True, ["Qwen3.8"], {"model": "Qwen3.8"}])
    def test_an_uncovered_target_without_a_reason_fails(self, reason) -> None:
        targets = handed_on(uncovered=(GDN | {"reason": reason},))
        result = serve(engines(), targets=seal(targets))
        assert result["verdict"] == "FAIL"
        assert "[INVALID TARGETS] uncovered target 0" in errors(result)

    def test_no_target_needs_its_reason(self) -> None:
        carried = handed_on(renewals=3)
        assert serve(engines(), targets=carried)["verdict"] == "PASS"
        result = serve(engines(), targets=seal(carried | {"no_mandatory_reason": None}))
        assert "no mandatory target and no reason why" in errors(result)
        assert "the commit the run's AKLR is at was not given" in errors(serve(engines(), expect_tested=None))
        assert "a pull request's targets need --expect-base" in errors(serve(engines(), expect_base=None))

    def test_one_log_under_four_names_is_one_engine(self) -> None:
        one = engine(op(101, K2048))
        result = serve({f"engine_{i}": one for i in range(4)}, K2048)
        assert result["verdict"] == "FAIL"
        assert "[DUPLICATE LOGS] [engine_1] is the same log as [engine_0]" in errors(result)
        assert "[DUPLICATE LOGS] pid=101 confirmed in [engine_0] and in [engine_1]" in errors(result)

    def test_one_scheduler_cannot_answer_for_two_engines(self) -> None:
        logs = engines(op(101, K2048))
        logs["engine_3"] = engine(op(121, K2048), scheduler=121) + "\nanother line"
        assert "[DUPLICATE LOGS] pid=121 confirmed in [engine_2] and in [engine_3]" in errors(
            serve(logs, K2048)
        )

    @pytest.mark.parametrize(
        ("line", "said"),
        [
            (
                lambda: applied("scheduler", 101).replace("aklr applied 8/8", "aklr applied 0/0"),
                "applied 0/0 hooks and names 8",
            ),
            (
                lambda: applied("scheduler", 101).replace("aklr applied 8/8", "aklr applied 7/8"),
                "applied 7/8 hooks and names 8",
            ),
            (
                lambda: applied(
                    "scheduler", 101, routes=(*served_gate.REQUIRED_ROUTES, served_gate.REQUIRED_ROUTES[0])
                ),
                "applied 9/9 hooks and names 8",
            ),
            (lambda: applied("scheduler", 101, routes=()), "applied 0/0 hooks and names 0"),
        ],
        ids=["none_applied", "one_short", "one_named_twice", "nothing"],
    )
    def test_a_confirmation_counts_what_it_names(self, line, said: str) -> None:
        log = "\n".join([applied("engine", 100), line(), applied("detokenizer", 102), op(101, K2048)])
        result = serve({"engine_0": log}, K2048, expected_engines=1)
        assert result["verdict"] == "FAIL"
        assert f"[engine_0 pid=101] {said}" in errors(result)

    def test_every_process_confirms_all_it_registered_not_the_scheduler_alone(self) -> None:
        log = "\n".join(
            [
                applied("engine", 100, routes=served_gate.REQUIRED_ROUTES[:1], of=8),
                applied("scheduler", 101),
                applied("detokenizer", 102),
                op(101, K2048),
            ]
        )
        result = serve({"engine_0": log}, K2048, expected_engines=1, required_roles=("engine", "scheduler"))
        assert result["verdict"] == "FAIL"
        assert "[engine_0 engine pid=100] applied 1/8 hooks and names 1, without" in errors(result)

    def test_every_scheduler_answers_for_itself(self) -> None:
        """Two schedulers under one engine (two tensor-parallel ranks, or a restart within the start): the one that
        serves the target does not cover the one that falls back."""
        one = {
            "engine_0": engine(
                op(101, K2048), applied("scheduler", 105), op(105, K2048, reason="no_workload")
            )
        }
        result = serve(one, K2048, schedulers_per_engine=2, expected_engines=["engine_0"])
        assert states(result) == {"engine_0 pid=101": "served", "engine_0 pid=105": "fallback"}
        assert "[engine_0 pid=105] target not served" in errors(result)
        both = {"engine_0": engine(op(101, K2048), applied("scheduler", 105), op(105, K2048))}
        assert serve(both, K2048, schedulers_per_engine=2, expected_engines=["engine_0"])["verdict"] == "PASS"
        unexpected = serve(both, K2048, expected_engines=["engine_0"])
        assert "[UNEXPECTED ENGINES] [engine_0] 2 schedulers" in errors(unexpected)

    def test_an_op_line_before_a_pid_confirms_does_not_count(self) -> None:
        """An `[aklr op]` line logged before a pid's `aklr applied` confirmation is ignored."""
        logs = {"engine_0": op(101, K2048) + "\n" + engine(op(101, K2048, reason="not_qualified"))}
        result = serve(logs, K2048, expected_engines=1)
        assert result["verdict"] == "FAIL"
        assert states(result) == {"engine_0 pid=101": "fallback"}
        silent = {"engine_0": op(101, K2048) + "\n" + engine()}
        assert states(serve(silent, K2048, expected_engines=1)) == {"engine_0 pid=101": "absent"}

    def test_a_process_confirmed_under_two_roles_fails(self) -> None:
        logs = engines(op(101, K2048))
        logs["engine_0"] += "\n" + applied("detokenizer", 101)
        assert "[engine_0] pid=101 confirmed as ['scheduler', 'detokenizer']" in errors(serve(logs, K2048))

    def test_aklr_on_without_the_targets_is_refused(self) -> None:
        result = serve(engines(op(101, K2048)), targets=None)
        assert result["verdict"] == "FAIL"
        assert "[INVALID CONFIG] the targets are required with AKLR on" in errors(result)

    @pytest.mark.parametrize("verdict", ["FAIL", None])
    def test_targets_from_a_bench_contract_gate_that_did_not_pass_fail(self, verdict) -> None:
        targets = handed_on(K2048) | {"bench_contract_verdict": verdict}
        result = serve(engines(op(101, K2048)), targets=targets)
        assert result["verdict"] == "FAIL"
        assert "[INVALID TARGETS]" in errors(result)
        assert ("nothing proves the targets faster" in errors(result)) is (verdict == "FAIL")

    def test_a_weight_epoch_is_the_schedulers_that_logged_it(self) -> None:
        """Epochs logged by an unbound pid do not count toward the scheduler's epochs."""

        def epoch(pid: int, n: int) -> str:
            return (
                f"[2026-12-17 10:05:0{n} PID{pid}] aklr weight epoch {n} (end_weight_update): 0 callbacks, "
                "weight_loader on 784 of 966 parameters"
            )

        stray = "\n".join(epoch(999, n) for n in (1, 2, 3))
        logs = {"engine_0": stray + "\n" + engine(epoch(101, 1))}
        result = serve(logs, expected_engines=1, expect_weight_epochs=3)
        assert "[engine_0 pid=101] weight epochs [1], expected 1..3" in errors(result)
        whole = {"engine_0": stray + "\n" + engine(*(epoch(101, n) for n in (1, 2, 3)))}
        assert serve(whole, expected_engines=1, expect_weight_epochs=3)["verdict"] == "PASS"

    def run_log(self, schedulers: tuple[int, ...], *, serving: tuple[int, ...] | None = None) -> str:
        """Miles's one log of a run, as Ray writes it: a coloured actor prefix on most lines, none on a line that
        follows a progress bar, the router as one more actor of the engines' class, the trainer's lines between."""
        actor = "\x1b[36m(CommandActor pid={})\x1b[0m "
        lines = [actor.format(9000) + "[2026-12-17 10:00:00] INFO router listening on :3000"]
        for index, pid in enumerate(schedulers):
            lines.append(actor.format(8000 + index) + applied("engine", pid - 1))
            lines.append(actor.format(8000 + index) + applied("scheduler", pid))
            lines.append(actor.format(8000 + index) + applied("detokenizer", pid + 1))
        for pid in schedulers if serving is None else serving:
            bar = "Capturing batches (bs=128 avail_mem=76.74 GB):   0%|          | 0/20 [00:00<?, ?it/s]"
            lines.append(f"{bar}[2026-12-17 10:03:35 PID{pid}] " + op(pid, K2048, point="m=128,k=2048"))
        lines.append("\x1b[36m(MegatronTrainRayActor pid=7000)\x1b[0m step 3: loss 0.12")
        return "\n".join(lines)

    def test_a_runs_one_log_is_read_by_the_pids_in_its_lines(self) -> None:
        pids = (4101, 4111, 4121, 4131)
        result = serve({"run": self.run_log(pids)}, K2048, pooled=True)
        assert (result["verdict"], result["errors"]) == ("PASS", [])
        assert result["engines"]["run"]["schedulers"] == [f"scheduler pid={pid}" for pid in pids]
        assert set(states(result).values()) == {"served"}

    def test_a_runs_one_log_counts_its_engines_by_their_schedulers(self) -> None:
        three = serve({"run": self.run_log((4101, 4111, 4121))}, K2048, pooled=True)
        assert "[MISSING ENGINES] [run] 3 schedulers, 4 expected" in errors(three)
        five = serve({"run": self.run_log((4101, 4111, 4121, 4131, 4141))}, K2048, pooled=True)
        assert "[UNEXPECTED ENGINES] [run] 5 schedulers" in errors(five)
        pids = (4101, 4111, 4121, 4131)
        quiet = serve({"run": self.run_log(pids, serving=pids[:3])}, K2048, pooled=True)
        assert "[scheduler pid=4131] target not served" in errors(quiet)

    def test_a_runs_one_log_of_the_baseline_arm_is_checked_for_leaks_only(self) -> None:
        off = {"aklr_enabled": False, "expected_engines": 4, "pooled": True}
        native = "\x1b[36m(CommandActor pid=8000)\x1b[0m INFO server ready"
        result = served_gate.verify({"run": native}, **off)
        assert (result["verdict"], result["engines_counted"]) == ("PASS", False)
        assert served_gate.verify({"run": self.run_log((4101,))}, **off)["verdict"] == "FAIL"
