import fnmatch
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

REPOSITORY = Path(__file__).resolve().parents[3]
WORKFLOWS_DIR = REPOSITORY / ".github/workflows"


STACKS = ("aiter", "sglang", "vllm")
PREPARE_JOBS = tuple(f"{stack}-prepare" for stack in STACKS)
GPU_VALIDATION_JOBS = tuple(f"{stack}-test" for stack in STACKS)
CONTAINER_JOBS = (*PREPARE_JOBS, "static-validation", *GPU_VALIDATION_JOBS)
STAGING = "aklr-ci-staging"


def ci_jobs():
    return yaml.safe_load((WORKFLOWS_DIR / "ci.yaml").read_text())["jobs"]


def ci_step(job, name):
    return next(step for step in ci_jobs()[job]["steps"] if step.get("name") == name)


def run_step(step, cwd, **env):
    """A step's run script as GitHub Actions runs a bash step, with the given environment added."""
    return subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", step["run"]],
        cwd=cwd,
        env={**os.environ, **env},
        capture_output=True,
        text=True,
    )


def outputs_of(path):
    return dict(line.split("=", 1) for line in path.read_text().splitlines()) if path.exists() else {}


def test_validation_jobs_run_in_their_stack_image_on_scale_set_runners_without_credentials():
    workflow = yaml.safe_load((WORKFLOWS_DIR / "ci.yaml").read_text())
    jobs = workflow["jobs"]
    assert workflow["permissions"] == {"contents": "read"}
    for name in CONTAINER_JOBS:
        job = jobs[name]
        device = "gpu" if name in GPU_VALIDATION_JOBS else "cpu"
        assert job["runs-on"] == f"aklr-validation-{device}" + "${{ needs.code-lint.outputs.runner_suffix }}"
        # The scale set's job pod template gives the container its devices, shared memory and init.
        assert set(job["container"]) == {"image"}, name
        assert job["container"]["image"] == job["env"]["IMAGE"], name
        assert not {"permissions", "environment", "secrets"} & set(job), name
        assert "secrets." not in json.dumps(job), name
        (checkout,) = [step for step in job["steps"] if step["name"] == "Checkout source"]
        assert checkout["with"]["persist-credentials"] is False
    for stack in STACKS:
        image = "${{ needs.code-lint.outputs." + stack + "_image }}"
        for name in (f"{stack}-prepare", f"{stack}-test"):
            assert (jobs[name]["env"]["STACK"], jobs[name]["container"]["image"]) == (stack, image)


def test_each_gpu_job_needs_code_lint_its_own_prepare_job_and_every_static_shard_and_benches_its_planned_stack():
    jobs = ci_jobs()
    assert [jobs[name]["env"]["TESTS"] for name in PREPARE_JOBS] == [
        "tests/core tests/plugins/aiter tests/benchmarks",
        "tests/plugins/sglang",
        "tests/plugins/vllm",
    ]
    for stack in STACKS:
        prepare, test = jobs[f"{stack}-prepare"], jobs[f"{stack}-test"]
        assert prepare["needs"] == "code-lint"
        assert prepare["if"] == "needs.code-lint.outputs.gpu_enabled == 'true'"
        assert (prepare["steps"], prepare["outputs"]) == (
            jobs["aiter-prepare"]["steps"],
            jobs["aiter-prepare"]["outputs"],
        )
        assert prepare["env"]["VALIDATE"] == "${{ needs.code-lint.outputs." + stack + "_bench }}"
        # A GPU job starts only once every static shard succeeded: each shard's Triton cache is final then.
        assert test["needs"] == ["code-lint", f"{stack}-prepare", "static-validation"]
        assert test["if"] == (
            f"needs.code-lint.outputs.gpu_enabled == 'true' && needs.code-lint.outputs.{stack}_bench == 'true'"
        )
        assert (
            test["env"]["CACHE_ARTIFACT_ID"] == "${{ needs." + stack + "-prepare.outputs.cache_artifact_id }}"
        )
        assert test["steps"] == jobs["aiter-test"]["steps"]
        # The cache is bound to AKLR_BASELINE_AITER: the prepare job and its GPU job set the same one.
        assert prepare["env"].get("AKLR_BASELINE_AITER") == test["env"].get("AKLR_BASELINE_AITER")
    assert jobs["aiter-test"]["env"]["AKLR_BASELINE_AITER"] == "${{ needs.code-lint.outputs.aiter }}"
    static = jobs["static-validation"]
    assert static["needs"] == "code-lint"
    assert static["strategy"] == {
        "fail-fast": False,
        "matrix": "${{ fromJSON(needs.code-lint.outputs.static_matrix) }}",
    }
    # validation_job.sh knows each job by its device and, on a CPU, by whether it has a shard.
    steps = {
        "aiter-prepare": ("Run unit tests and the CPU precompile", "cpu", None),
        "static-validation": (
            "Sanitize and verify the shard",
            "cpu",
            "${{ matrix.index }}/${{ matrix.count }}",
        ),
        "aiter-test": ("Bench (gpu)", "gpu", None),
    }
    for job, (name, device, shard) in steps.items():
        step_env = ci_step(job, name)["env"]
        assert (step_env["JOB_DEVICE"], step_env.get("SHARD")) == (device, shard), job
        assert "STAGE" not in step_env and "STAGE" not in jobs[job]["env"], job
    assert not {"SHARD_INDEX", "SHARD_COUNT"} & set(static["env"])


def test_ci_is_dispatched_with_a_priority_and_a_pull_request_validates_with_ci_gpu_or_its_alias():
    workflow = yaml.safe_load((WORKFLOWS_DIR / "ci.yaml").read_text())
    inputs = workflow[True]["workflow_dispatch"]["inputs"]
    assert set(inputs) == {"gpu_priority", "full_lint"}
    assert inputs["gpu_priority"]["options"] == ["medium", "high"]
    assert "ci:priority-high" in workflow["env"]["AKLR_GPU_PRIORITY"]
    code_lint = workflow["jobs"]["code-lint"]
    for label in ("'ci:gpu'", "'ci:gpu-direct'"):
        assert (
            f"contains(github.event.pull_request.labels.*.name, {label})" in code_lint["env"]["GPU_ENABLED"]
        )
    assert code_lint["outputs"]["runner_suffix"] == "${{ env.AKLR_GPU_PRIORITY == 'high' && '-high' || '' }}"


def test_only_code_lints_audit_takes_the_bots_measured_edits():
    jobs = ci_jobs()
    audit = ci_step("code-lint", "Audit gate")
    assert audit["env"]["MEASURED_BY_BOT"] == "${{ steps.lint.outputs.measured_by_bot }}"
    assert "--allow-measured-edits" in audit["run"]
    assert "measured_by_bot" not in jobs["code-lint"]["outputs"]
    for name in CONTAINER_JOBS:
        assert "measured" not in json.dumps(jobs[name]).lower(), name


def test_after_validation_every_step_runs_unless_the_job_is_cancelled_or_staging_was_refused():
    jobs = ci_jobs()
    for name in CONTAINER_JOBS:
        steps = jobs[name]["steps"]
        staged = next(index for index, step in enumerate(steps) if step["name"].startswith("Stage the"))
        assert all("if" not in step for step in steps[:staged]), name
        assert (steps[staged]["id"], steps[staged]["if"]) == ("stage", "${{ !cancelled() }}"), name
        # A refused staging path, such as a PR's symlink, is never summarized or uploaded.
        after = "${{ !cancelled() && steps.stage.outcome == 'success'"
        assert all(step["if"].startswith(after) for step in steps[staged + 1 :]), name
    assert jobs["coverage-report"]["if"] == "${{ !cancelled() }}"


def test_a_validation_job_uploads_from_the_staging_directory_and_fails_without_its_files():
    jobs = ci_jobs()
    for name in CONTAINER_JOBS:
        for step in jobs[name]["steps"]:
            if "upload-artifact" in step.get("uses", ""):
                # upload-artifact v4 leaves out hidden files: the staging directory's name has no leading dot.
                assert step["with"]["path"].startswith(f"{STAGING}/"), step["name"]
                expected = "warn" if step["with"]["name"].startswith("unittest-") else "error"
                assert step["with"]["if-no-files-found"] == expected, step["name"]


GATE_PASSES = {
    "LINT": "success",
    "GPU_ENABLED": "true",
    "HAS_BENCH_PATHS": "true",
    "AITER_BENCH": "true",
    "SGLANG_BENCH": "true",
    "VLLM_BENCH": "true",
    "AITER_PREPARE": "success",
    "SGLANG_PREPARE": "success",
    "VLLM_PREPARE": "success",
    "STATIC_RESULT": "success",
    "COVERAGE": "aiter-prepare=coverage-aiter-cpu-1 sglang-prepare=coverage-sglang-cpu-2 vllm-prepare=coverage-vllm-cpu-1",
    "CACHES": "aiter-prepare=11 sglang-prepare=12 vllm-prepare=13",
    "AITER_TEST": "success",
    "SGLANG_TEST": "success",
    "VLLM_TEST": "success",
}
SGLANG_ONLY = {
    "AITER_BENCH": "false",
    "VLLM_BENCH": "false",
    "AITER_TEST": "skipped",
    "VLLM_TEST": "skipped",
    "CACHES": "aiter-prepare= sglang-prepare=12 vllm-prepare=",
}
NO_BENCH = {
    "HAS_BENCH_PATHS": "false",
    "AITER_BENCH": "false",
    "SGLANG_BENCH": "false",
    "VLLM_BENCH": "false",
    "STATIC_RESULT": "skipped",
    "AITER_TEST": "skipped",
    "SGLANG_TEST": "skipped",
    "VLLM_TEST": "skipped",
    "CACHES": "aiter-prepare= sglang-prepare= vllm-prepare=",
}
NO_GPU = NO_BENCH | {
    "GPU_ENABLED": "false",
    "AITER_PREPARE": "skipped",
    "SGLANG_PREPARE": "skipped",
    "VLLM_PREPARE": "skipped",
    "COVERAGE": "aiter-prepare= sglang-prepare= vllm-prepare=",
}


@pytest.mark.parametrize(
    ("change", "passes", "error"),
    [
        ({}, True, None),
        ({"SGLANG_PREPARE": "failure"}, False, "sglang-prepare: failed"),
        ({"STATIC_RESULT": "failure"}, False, "static-validation: failed"),
        ({"VLLM_TEST": "cancelled"}, False, "vllm-test: cancelled"),
        (SGLANG_ONLY, True, None),
        (SGLANG_ONLY | {"AITER_TEST": "success"}, False, "aiter-test: ran, not planned"),
        ({"VLLM_TEST": "skipped"}, False, "vllm-test: skipped, not planned"),
        (NO_BENCH, True, None),
        ({"STATIC_RESULT": "skipped"}, False, "static-validation: skipped, not planned"),
        (NO_GPU, True, None),
        (
            {
                "COVERAGE": "aiter-prepare=coverage-aiter-cpu-1 sglang-prepare=coverage-sglang-cpu-2 vllm-prepare="
            },
            False,
            "vllm-prepare uploaded no coverage",
        ),
        (
            {"CACHES": "aiter-prepare=11 sglang-prepare= vllm-prepare=13"},
            False,
            "sglang-prepare uploaded no bench cache",
        ),
        ({"LINT": "failure"}, False, "code-lint: failed"),
    ],
    ids=[
        "all_passed",
        "prepare_failed",
        "static_failed",
        "gpu_cancelled",
        "one_stack_benched",
        "unplanned_stack_benched",
        "gpu_skipped_unplanned",
        "nothing_to_bench",
        "static_skipped_unplanned",
        "validation_disabled",
        "prepare_without_coverage",
        "benched_stack_without_cache",
        "lint_failed",
    ],
)
def test_the_overall_ci_gate_tells_failures_planned_skips_and_cancellations_apart(
    tmp_path, change, passes, error
):
    coverage = ci_jobs()["coverage-report"]
    assert set(coverage["needs"]) == {"code-lint", *PREPARE_JOBS, "static-validation", *GPU_VALIDATION_JOBS}
    gate = next(step for step in coverage["steps"] if step.get("name") == "Enforce the overall CI result")
    assert gate["env"]["STATIC_RESULT"] == "${{ needs.static-validation.result }}"
    done = run_step(
        gate, tmp_path, **(GATE_PASSES | change), GITHUB_STEP_SUMMARY=str(tmp_path / "summary.md")
    )
    assert (done.returncode == 0) is passes, done.stdout + done.stderr
    assert (error is None and "::error::" not in done.stdout) or f"::error::{error}" in done.stdout


def test_coverage_report_downloads_only_the_coverage_each_prepare_job_uploaded():
    steps = ci_jobs()["coverage-report"]["steps"]
    downloads = [step for step in steps if "download-artifact" in step.get("uses", "")]
    assert len(downloads) == len(PREPARE_JOBS)
    for job, step in zip(PREPARE_JOBS, downloads, strict=True):
        output = f"needs.{job}.outputs.coverage"
        assert step["if"].endswith(f"&& {output} != ''")
        assert step["with"] == {"name": f"${{{{ {output} }}}}", "path": "coverage-artifacts"}
    (upload,) = [step for step in steps if step.get("id") == "upload_combined"]
    assert upload["with"]["name"] == "visual-coverage-${{ github.run_attempt }}"


def shard(stack, index, count):
    return {"stack": stack, "index": index, "count": count}


@pytest.mark.parametrize(
    ("has_bench_paths", "plan", "benched", "error"),
    [
        ("true", {"include": [shard("sglang", 0, 2), shard("sglang", 1, 2)]}, {"sglang"}, None),
        ("true", {"include": [shard("aiter", 0, 1), shard("vllm", 0, 1)]}, {"aiter", "vllm"}, None),
        ("false", None, set(), None),
        ("true", {"include": []}, None, "The validation plan has no shard or names an unknown stack"),
        (
            "true",
            {"include": [shard("rocm", 0, 1)]},
            None,
            "The validation plan has no shard or names an unknown stack",
        ),
    ],
    ids=["one_stack", "two_stacks", "nothing_to_bench", "empty_plan", "unknown_stack"],
)
def test_code_lint_plans_the_shards_and_the_stacks_that_bench(
    tmp_path, has_bench_paths, plan, benched, error
):
    scripts = tmp_path / ".github/scripts"
    scripts.mkdir(parents=True)
    # Without bench paths the step must not plan: a call would fail. The planner takes the audit report alone
    # and imports aklr from the checkout.
    body = (
        "import os, sys\n"
        "assert sys.argv[1:] == ['--report', 'report.json'], sys.argv\n"
        "assert os.environ.get('PYTHONPATH') == '.', os.environ.get('PYTHONPATH')\n"
        f"print({json.dumps(json.dumps(plan))})\n"
        if plan
        else "raise SystemExit(1)\n"
    )
    (scripts / "validation_shards.py").write_text(body)
    outputs = tmp_path / "outputs"
    done = run_step(
        ci_step("code-lint", "Plan validation"),
        tmp_path,
        HAS_BENCH_PATHS=has_bench_paths,
        AUDIT_REPORT="report.json",
        GITHUB_OUTPUT=str(outputs),
        GITHUB_STEP_SUMMARY=str(tmp_path / "summary.md"),
    )
    if error:
        assert done.returncode != 0 and f"::error::{error}" in done.stdout
        return
    assert done.returncode == 0, done.stdout + done.stderr
    planned = outputs_of(outputs)
    assert json.loads(planned["static_matrix"]) == (plan or {"include": []})
    assert {stack for stack in STACKS if planned[f"{stack}_bench"] == "true"} == benched
    assert {stack for stack in STACKS if planned[f"{stack}_bench"] == "false"} == set(STACKS) - benched


def pinned(repository, tag, digest):
    return f"{repository}:{tag}@sha256:{digest * 64}"


BASE_STACK = {
    "sglang_image": pinned("lmsysorg/sglang", "v1", "a"),
    "vllm_image": pinned("vllm/vllm-openai-rocm", "v1", "b"),
    "aiter_image": pinned("lmsysorg/sglang", "v1", "a"),
    "aiter": "c" * 40,
}


@pytest.mark.parametrize(
    ("change", "pull_request", "error"),
    [
        ({"sglang_image": pinned("lmsysorg/sglang", "v2", "d")}, True, None),
        ({"sglang_image": pinned("example/sglang", "v1", "d")}, False, None),
        (
            {"sglang_image": pinned("example/sglang", "v1", "d")},
            True,
            "stack.json sglang_image: example/sglang is not",
        ),
        ({"vllm_image": "vllm/vllm-openai-rocm:v2"}, True, "stack.json vllm_image"),
        ({"aiter_image": "lmsysorg/sglang@sha256:" + "a" * 64}, False, "stack.json aiter_image"),
    ],
    ids=["upgrade_in_a_known_repository", "push_of_a_new_repository", "new_repository", "tag_only", "no_tag"],
)
def test_a_pull_request_runs_only_digest_pinned_images_of_repositories_its_base_names(
    tmp_path, change, pull_request, error
):
    def git(*args):
        return subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True, text=True).stdout

    git("init", "-q")
    (tmp_path / "stack.json").write_text(json.dumps(BASE_STACK))
    git("add", "stack.json")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "base")
    base = git("rev-parse", "HEAD").strip()
    (tmp_path / "stack.json").write_text(json.dumps(BASE_STACK | change))
    outputs = tmp_path / "outputs"
    done = run_step(
        ci_step("code-lint", "Read stack.json"),
        tmp_path,
        TRUSTED_REF=base if pull_request else "",
        GITHUB_OUTPUT=str(outputs),
        GITHUB_STEP_SUMMARY=str(tmp_path / "summary.md"),
    )
    if error:
        assert done.returncode != 0 and f"::error::{error}" in done.stdout, done.stdout + done.stderr
        return
    assert done.returncode == 0, done.stdout + done.stderr
    stack = BASE_STACK | change
    assert outputs_of(outputs) == {
        key: stack[key] for key in ("sglang_image", "vllm_image", "aiter_image", "aiter")
    }


STAGING_STEPS = (
    ("aiter-prepare", "Stage the reports and the bench cache for upload"),
    ("static-validation", "Stage the reports and the static Triton cache for upload"),
    ("aiter-test", "Stage the reports for upload"),
)


@pytest.mark.parametrize(("job", "name"), STAGING_STEPS, ids=["prepare", "static", "gpu"])
@pytest.mark.parametrize("held", ["directory", "symlink"])
def test_staging_refuses_a_path_the_checkout_already_holds(tmp_path, job, name, held):
    checkout, temp, outside = tmp_path / "checkout", tmp_path / "temp", tmp_path / "outside"
    for directory in (checkout, temp / "gpu-reports", outside):
        directory.mkdir(parents=True)
    if held == "symlink":
        (checkout / STAGING).symlink_to(outside)
    else:
        (checkout / STAGING).mkdir()
    done = run_step(ci_step(job, name), checkout, RUNNER_TEMP=str(temp))
    assert done.returncode != 0 and f"::error::The checkout already holds {STAGING}" in done.stdout
    assert (temp / "gpu-reports").is_dir() and not any(outside.iterdir())


@pytest.mark.parametrize(("job", "name"), STAGING_STEPS, ids=["prepare", "static", "gpu"])
def test_staging_moves_the_reports_a_prepare_jobs_bench_cache_and_a_static_shards_triton_cache(
    tmp_path, job, name
):
    checkout, temp = tmp_path / "checkout", tmp_path / "temp"
    checkout.mkdir()
    (temp / "gpu-reports").mkdir(parents=True)
    (temp / "gpu-reports/summary.md").write_text("summary\n")
    for cache in ("precompile", "static-triton"):
        (temp / cache).mkdir()
        (temp / cache / "manifest.json").write_text("{}")
    done = run_step(ci_step(job, name), checkout, RUNNER_TEMP=str(temp), VALIDATION="success")
    assert done.returncode == 0, done.stdout + done.stderr
    assert (checkout / STAGING / "reports/summary.md").read_text() == "summary\n"
    assert (checkout / STAGING / "precompile/manifest.json").exists() is (job == "aiter-prepare")
    assert (checkout / STAGING / "static-triton/manifest.json").exists() is (job == "static-validation")


@pytest.mark.parametrize("outcome", ["failure", "cancelled", ""])
def test_a_static_shard_stages_its_reports_but_not_its_triton_cache_unless_validation_succeeded(
    tmp_path, outcome
):
    checkout, temp = tmp_path / "checkout", tmp_path / "temp"
    checkout.mkdir()
    (temp / "gpu-reports/report").mkdir(parents=True)
    (temp / "static-triton").mkdir()
    (temp / "static-triton/manifest.json").write_text("{}")
    step = ci_step("static-validation", "Stage the reports and the static Triton cache for upload")
    assert step["env"] == {"VALIDATION": "${{ steps.validate.outcome }}"}
    done = run_step(step, checkout, RUNNER_TEMP=str(temp), VALIDATION=outcome)
    assert done.returncode == 0, done.stdout + done.stderr
    assert (checkout / STAGING / "reports/report").is_dir()
    assert not (checkout / STAGING / "static-triton").exists()


def test_a_static_shard_hands_validation_its_triton_cache_directory_outside_the_checkout(tmp_path):
    checkout, temp = tmp_path / "checkout", tmp_path / "temp"
    (checkout / ".github/scripts").mkdir(parents=True)
    temp.mkdir()
    (checkout / ".github/scripts/validation_job.sh").write_text(
        'echo "$STATIC_TRITON_DIR" > "$RUNNER_TEMP/seen"\n'
    )
    step = ci_step("static-validation", "Sanitize and verify the shard")
    assert step["id"] == "validate"
    done = run_step(step, checkout, RUNNER_TEMP=str(temp))
    assert done.returncode == 0, done.stdout + done.stderr
    assert (temp / "seen").read_text() == f"{temp}/static-triton\n"


def test_a_static_shard_uploads_its_triton_cache_under_its_stack_attempt_and_shard_only_after_validation():
    step = ci_step("static-validation", "Upload the static Triton cache (${{ env.STATIC_TRITON_ARTIFACT }})")
    assert step["if"] == (
        "${{ !cancelled() && steps.stage.outcome == 'success' && steps.validate.outcome == 'success' }}"
    )
    assert step["with"] == {
        "name": "${{ env.STATIC_TRITON_ARTIFACT }}",
        "path": f"{STAGING}/static-triton/",
        "retention-days": 7,
        "if-no-files-found": "error",
    }
    assert ci_jobs()["static-validation"]["env"]["STATIC_TRITON_ARTIFACT"] == (
        "static-triton-${{ matrix.stack }}-${{ github.run_attempt }}-${{ matrix.index }}of${{ matrix.count }}"
    )


def test_a_gpu_job_downloads_every_static_triton_cache_of_its_stack_and_attempt_each_to_its_own_directory():
    steps = ci_jobs()["vllm-test"]["steps"]
    names = [step["name"] for step in steps]
    download = ci_step("vllm-test", "Download the static Triton caches")
    assert names.index("Require the prepare job's bench cache") < names.index(download["name"])
    assert names.index(download["name"]) < names.index("Bench (gpu)")
    # A pattern, with merge-multiple left false, extracts each artifact into path/<name>, and matching
    # none (a shard of an earlier attempt, kept by a partial rerun) downloads nothing and succeeds.
    assert download["with"] == {
        "pattern": "static-triton-${{ env.STACK }}-${{ github.run_attempt }}-*",
        "path": f"{STAGING}/static-triton",
    }
    pattern = download["with"]["pattern"].replace("${{ env.STACK }}", "vllm")
    pattern = pattern.replace("${{ github.run_attempt }}", "2")
    run_artifacts = {
        "static-triton-vllm-2-0of3": True,
        "static-triton-vllm-2-2of3": True,
        "static-triton-vllm-1-1of3": False,
        "static-triton-vllm-12-0of3": False,
        "static-triton-sglang-2-0of3": False,
        "bench-cache-vllm-2": False,
    }
    assert {name: fnmatch.fnmatchcase(name, pattern) for name in run_artifacts} == run_artifacts


@pytest.mark.parametrize(
    ("artifact_id", "held", "error"),
    [
        ("123", False, None),
        ("", False, "sglang-prepare uploaded no bench cache"),
        ("123", True, f"The checkout already holds {STAGING}"),
    ],
    ids=["uploaded", "no_cache", "staging_held"],
)
def test_a_gpu_job_requires_its_prepare_jobs_cache_before_any_download(tmp_path, artifact_id, held, error):
    if held:
        (tmp_path / STAGING).mkdir()
    done = run_step(
        ci_step("sglang-test", "Require the prepare job's bench cache"),
        tmp_path,
        CACHE_ARTIFACT_ID=artifact_id,
        STACK="sglang",
    )
    assert (done.returncode == 0) is (error is None), done.stdout + done.stderr
    assert error is None or f"::error::{error}" in done.stdout
    download = ci_step("sglang-test", "Download the bench cache")
    # An ID download extracts into a directory named after the artifact unless merge-multiple is set.
    assert download["with"] == {
        "artifact-ids": "${{ env.CACHE_ARTIFACT_ID }}",
        "merge-multiple": True,
        "path": f"{STAGING}/precompile",
    }


@pytest.mark.parametrize("shards", [("static-triton-vllm-1-0of2", "static-triton-vllm-1-1of2"), ()])
def test_a_gpu_job_hands_validation_its_caches_from_outside_the_checkout(tmp_path, shards):
    checkout, temp = tmp_path / "checkout", tmp_path / "temp"
    (checkout / ".github/scripts").mkdir(parents=True)
    temp.mkdir()
    # validation_job.sh sees no staging directory in the checkout, the cache in PRECOMPILE_DIR and each
    # static shard's Triton cache in its own directory of STATIC_TRITON_DIR, absent when none was downloaded.
    (checkout / ".github/scripts/validation_job.sh").write_text(
        f'set -e\n[[ ! -e {STAGING} ]]\nls "$PRECOMPILE_DIR" > "$RUNNER_TEMP/seen"\n'
        '[[ $STATIC_TRITON_DIR == "$RUNNER_TEMP/static-triton" ]]\n'
        '[[ ! -e $STATIC_TRITON_DIR ]] || find "$STATIC_TRITON_DIR" -type f | sort > "$RUNNER_TEMP/static"\n'
        'touch "$RUNNER_TEMP/static"\n'
    )
    (checkout / STAGING / "precompile").mkdir(parents=True)
    for name in ("manifest.json", "bench-cache.tar"):
        (checkout / STAGING / "precompile" / name).write_text(name)
        for shard in shards:
            (checkout / STAGING / "static-triton" / shard).mkdir(parents=True, exist_ok=True)
            (checkout / STAGING / "static-triton" / shard / name).write_text(name)
    done = run_step(ci_step("vllm-test", "Bench (gpu)"), checkout, RUNNER_TEMP=str(temp))
    assert done.returncode == 0, done.stdout + done.stderr
    assert (temp / "seen").read_text() == "bench-cache.tar\nmanifest.json\n"
    assert (temp / "static").read_text().splitlines() == [
        f"{temp}/static-triton/{shard}/{name}"
        for shard in shards
        for name in ("bench-cache.tar", "manifest.json")
    ]
    assert not (checkout / STAGING).exists()


def test_a_gpu_job_refuses_a_static_triton_directory_that_already_exists(tmp_path):
    checkout, temp = tmp_path / "checkout", tmp_path / "temp"
    (checkout / ".github/scripts").mkdir(parents=True)
    (checkout / ".github/scripts/validation_job.sh").write_text('touch "$RUNNER_TEMP/ran"\n')
    (checkout / STAGING / "precompile").mkdir(parents=True)
    (checkout / STAGING / "static-triton/static-triton-vllm-1-0of1").mkdir(parents=True)
    (temp / "static-triton").mkdir(parents=True)
    done = run_step(ci_step("vllm-test", "Bench (gpu)"), checkout, RUNNER_TEMP=str(temp))
    assert done.returncode != 0 and f"::error::{temp}/static-triton already exists" in done.stdout
    assert not (temp / "ran").exists()


@pytest.mark.parametrize(
    ("benched", "published"),
    [(("sglang",), True), (STACKS, True), ((), False)],
    ids=["one_stack", "every_stack", "nothing_to_bench"],
)
def test_only_planned_stacks_bench_and_main_publishes_what_they_measured(benched, published):
    jobs = ci_jobs()
    outputs = {
        "code-lint": {"gpu_enabled": "true"}
        | {f"{stack}_bench": str(stack in benched).lower() for stack in STACKS}
    }
    results = {"code-lint": "success"} | dict.fromkeys(PREPARE_JOBS, "success")
    results["static-validation"] = "failure"
    assert not any(job_runs(jobs[name], results, outputs) for name in GPU_VALIDATION_JOBS)
    results["static-validation"] = "success" if benched else "skipped"
    for name in GPU_VALIDATION_JOBS:
        results[name] = "success" if job_runs(jobs[name], results, outputs) else "skipped"
    assert [name for name in GPU_VALIDATION_JOBS if results[name] == "success"] == [
        f"{s}-test" for s in benched
    ]
    main_push = "github.event_name == 'push' && github.ref == 'refs/heads/main' && vars.AKLR_BOT_LOGIN != ''"
    for name in ("publish-measurement", "publish-kernels"):
        job = jobs[name]
        assert main_push in job["if"], name
        runs = job_runs(job | {"if": job["if"].replace(main_push, "!cancelled()")}, results, outputs)
        results[name] = "success" if runs else "skipped"
    assert (results["publish-measurement"] == "success") is published
    assert results["publish-kernels"] == "success"


def test_publish_measurement_downloads_the_report_each_gpu_job_says_it_uploaded():
    publish = ci_jobs()["publish-measurement"]
    downloads = [step for step in publish["steps"] if "download-artifact" in step.get("uses", "")]
    for job, step in zip(GPU_VALIDATION_JOBS, downloads, strict=True):
        output = f"needs.{job}.outputs.report_artifact"
        assert step["if"] == f"{output} != ''" and step["continue-on-error"] is True
        assert step["with"]["name"] == f"${{{{ {output} }}}}"


def write_report(directory, conclusion, validators):
    directory.mkdir(parents=True)
    (directory / "report.md").write_text(f"## AKLR validation: {conclusion}\n\n" + "| row |\n" * 200_000)
    (directory / "report.json").write_text(json.dumps({"head_sha": "a" * 40, "validators": validators}))


def summarize(tmp_path, report, artifact):
    """validation_job.sh's summarize on one report directory: its exit code, its output and the summary lines."""
    body = (REPOSITORY / ".github/scripts/validation_job.sh").read_text()
    function = re.search(r"\n(summarize\(\) \{\n.*?\n\}\n)", body, re.DOTALL)[1]
    reports = tmp_path / "reports"
    reports.mkdir(exist_ok=True)
    done = subprocess.run(
        ["bash", "-c", function + 'summarize "$@"', "summarize", str(report), artifact],
        env={**os.environ, "reports": str(reports)},
        capture_output=True,
        text=True,
    )
    return done.returncode, done.stdout, (reports / "summary.md").read_text()


def test_the_job_summary_shows_each_reports_conclusion_validators_and_artifact(tmp_path):
    report = tmp_path / "report"
    bench = {
        "name": "bench",
        "status": "failed",
        "findings": [{}, {}],
        "elapsed_secs": 2469.94,
        "gpu_utilization": {"window_secs": 2400.0, "samples": 160, "busy_percent": {"0": 60.0, "1": 70.0}},
    }
    write_report(report, "failed", [bench, {"name": "sanitize", "status": "skipped", "findings": []}])
    code, _, shown = summarize(tmp_path, report, "validation-report-aiter-test-2")
    assert code == 0
    assert len(shown) < 2000
    assert (
        "**AKLR validation: failed** · artifact `validation-report-aiter-test-2` · head `aaaaaaaaaaaa`"
        in shown
    )
    assert "| bench | failed | 2 | 2469.9 |" in shown.splitlines()
    assert "| sanitize | skipped | 0 | - |" in shown.splitlines()
    assert "GPU busy 65.0% on average over 2 devices" in shown


@pytest.mark.parametrize("lost", ["report.md", "report.json", "the directory"])
def test_a_validation_that_left_an_incomplete_report_fails_with_an_error(tmp_path, lost):
    report = tmp_path / "report"
    write_report(report, "passed", [])
    if lost == "the directory":
        shutil.rmtree(report)
    else:
        (report / lost).unlink()
    code, output, shown = summarize(tmp_path, report, "validation-check-cpu-sglang-2")
    assert code != 0
    assert "::error::validation-check-cpu-sglang-2" in output
    assert "`validation-check-cpu-sglang-2`: no complete report" in shown


def test_the_summarize_step_copies_the_short_summary_only(tmp_path):
    step = ci_step("static-validation", "Summarize")
    reports = tmp_path / STAGING / "reports"
    write_report(reports / "report", "passed", [])
    (reports / "summary.md").write_text("**AKLR validation: passed** · artifact `x`\n")
    summary = tmp_path / "summary.md"
    done = run_step(step, tmp_path, GITHUB_STEP_SUMMARY=str(summary), PR_HEAD="b" * 40)
    assert done.returncode == 0, done.stdout + done.stderr
    assert summary.read_text() == f"PR head: `{'b' * 40}`\n**AKLR validation: passed** · artifact `x`\n"


STATUS_FUNCTIONS = re.compile(r"\b(?:always|success|failure|cancelled)\(\)")


def job_runs(job, results, outputs):
    """Whether GitHub Actions starts `job` given its needs' results and outputs: an `if` with no status function
    holds only when every need succeeded."""
    needs = job.get("needs") or []
    needs = [needs] if isinstance(needs, str) else needs
    expression = str(job.get("if") or "").strip().removeprefix("${{").removesuffix("}}")
    if not STATUS_FUNCTIONS.search(expression) and any(results[name] != "success" for name in needs):
        return False
    if not expression:
        return True
    python = re.sub(r"needs\.\*\.result", "ALL", expression)
    python = re.sub(r"needs\.([\w-]+)\.result", r"R('\1')", python)
    python = re.sub(r"needs\.([\w-]+)\.outputs\.(\w+)", r"O('\1', '\2')", python)
    python = python.replace("!cancelled()", "True").replace("always()", "True")
    python = python.replace("&&", " and ").replace("||", " or ")
    scope = {
        "R": lambda name: results[name],
        "O": lambda name, key: outputs.get(name, {}).get(key, ""),
        "ALL": [results[name] for name in needs],
        "contains": lambda haystack, needle: needle in haystack,
        "fromJSON": json.loads,
        "True": True,
    }
    return bool(eval(python, {"__builtins__": {}}, scope))  # noqa: S307 - the lock's own expressions
