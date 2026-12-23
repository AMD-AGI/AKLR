import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts/book_verify.py"
PAGE = "gemm/small_m.md"
OLD, NEW = "The split recovers little.", "The split recovers 12% at m 8 *(field, E9)*."


@pytest.fixture
def bv():
    spec = importlib.util.spec_from_file_location("book_verify", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def book(tmp_path):
    root = tmp_path / "book"
    (root / "gemm").mkdir(parents=True)
    (root / PAGE).write_text(f"# Small m\n\n{NEW}\n")
    return root


def claim(cid="c1", **more):
    return {
        "id": cid,
        "page": PAGE,
        "old": OLD,
        "new": NEW,
        "test": {"kind": "script", "file": f"{cid}.py"},
        "expect": [{"value": "ratio", "op": ">=", "bound": 1.05}],
        **more,
    }


def write_manifest(folder, claims, scripts=("c1",)):
    folder.mkdir(parents=True, exist_ok=True)
    for name in scripts:
        (folder / f"{name}.py").write_text('print("BOOK_VERIFY " + \'{"values": {"ratio": 1.1}}\')\n')
    path = folder / "manifest.json"
    path.write_text(json.dumps({"claims": claims}))
    return path


def test_a_well_formed_manifest_has_no_problem(bv, book, tmp_path):
    assert bv.check(write_manifest(tmp_path / "v", [claim()]), book) == []


def test_check_names_each_malformed_part(bv, book, tmp_path):
    bad = [
        claim("C 1"),
        claim("c2", page="../etc/passwd.md"),
        claim("c3", new="not on the page"),
        claim("c4", test={"kind": "shell", "file": "x.sh"}),
        claim("c5", expect=[{"value": "ratio", "op": "~", "bound": 1}]),
        claim("c6", test={"kind": "validate", "under": "/etc"}),
        claim("c7", expect=[{"value": "ratio", "op": "within", "bound": 1.0}]),
        claim("c1"),
        claim("c1"),
    ]
    problems = bv.check(write_manifest(tmp_path / "v", bad), book)
    text = "\n".join(problems)
    assert "id 'C 1' is not [a-z0-9-]" in text
    assert "claim c2: page '../etc/passwd.md' is not a page of the book" in text
    assert "claim c3: its new text is not in gemm/small_m.md" in text
    assert "claim c4: test.kind is not one of validate, script" in text
    assert "claim c5: expect" in text and "needs value and op" in text
    assert "claim c6: test.under '/etc' is not a folder under aklr/plugins/" in text
    assert "claim c7: expect ratio: within takes [low, high]" in text
    assert "id c1 twice" in text


def test_a_test_that_does_not_compile_is_refused_before_a_gpu(bv, book, tmp_path):
    path = write_manifest(tmp_path / "v", [claim()], scripts=())
    (path.parent / "c1.py").write_text("def broken(:\n")
    (problem,) = bv.check(path, book)
    assert problem.startswith("claim c1: test.file c1.py does not compile")


def test_more_claims_than_a_week_holds_are_refused(bv, book, tmp_path):
    claims = [claim(f"c{i}") for i in range(bv.MAX_CLAIMS + 1)]
    problems = bv.check(
        write_manifest(tmp_path / "v", claims, [f"c{i}" for i in range(bv.MAX_CLAIMS + 1)]), book
    )
    assert problems[0] == f"{bv.MAX_CLAIMS + 1} claims: at most {bv.MAX_CLAIMS} a week"


@pytest.mark.parametrize(
    ("value", "op", "bound", "expected"),
    [
        (1.06, ">=", 1.05, True),
        ([1.06, 1.04], ">=", 1.05, False),
        ([1.06, 1.07], ">=", 1.05, True),
        ([], ">=", 1.05, False),
        (float("nan"), "<=", 1.0, False),
        (0.99, "within", [0.98, 1.02], True),
        (1.03, "within", [0.98, 1.02], False),
        (0, "==", 0, True),
    ],
)
def test_an_expect_holds_for_every_value_of_a_list(bv, value, op, bound, expected):
    assert bv.holds(value, op, bound) is expected


def test_a_claim_passes_only_when_both_gpus_meet_every_expect(bv):
    c = claim()
    good, bad = {"gpu": 0, "values": {"ratio": 1.1}}, {"gpu": 1, "values": {"ratio": 1.0}}
    assert bv.judge(c, [good, {**good, "gpu": 1}])[0] == "PASS"
    assert bv.judge(c, [{**bad, "gpu": 0}, bad]) == ("FAIL", "both GPUs miss ratio >= 1.05: GPU 0 1, GPU 1 1")
    assert bv.judge(c, [good, bad])[0] == "NOT_RUN"
    assert bv.judge(c, [good, {"gpu": 1, "error": "no result in 60 s"}]) == (
        "NOT_RUN",
        "GPU 1: no result in 60 s",
    )
    assert bv.judge(c, []) == ("NOT_RUN", "left unstarted by the time limit")
    # a value the runs do not give is a test that did not measure the claim, not a claim refuted
    assert bv.judge(c, [{"gpu": 0, "values": {}}, {"gpu": 1, "values": {}}]) == (
        "NOT_RUN",
        "GPU 0 gave no finite value for ratio >= 1.05",
    )
    nan = {"gpu": 0, "values": {"ratio": float("nan")}}
    assert bv.judge(c, [nan, {**nan, "gpu": 1}])[0] == "NOT_RUN"


def test_a_validate_run_gives_the_matching_workloads_values(bv):
    record = {
        "schema_path": "aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n6016_k7168/x.json",
        "workload": {"axes": {"m": 8}},
        "comparison": {"candidate_ms": [1.0, 1.2, 1.1], "opponent_ms": [2.0, 2.2, 2.1], "speedup": 1.9},
    }
    report = {
        "validators": [
            {"name": "audit", "records": []},
            {
                "name": "bench",
                "records": [
                    record,
                    {**record, "workload": {"axes": {"m": 64}}},
                    {**record, "schema_path": "aklr/plugins/aiter/provider/gemm/impls/flydsl/other/y.json"},
                ],
            },
        ]
    }
    under = "aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n6016_k7168"
    assert bv.validate_values(report, under, {"m": [8, 16]}) == {
        "speedup": [1.9],
        "candidate_ms": [1.1],
        "opponent_ms": [2.1],
        "workload": [{"m": 8}],
    }
    assert len(bv.validate_values(report, under, {})["speedup"]) == 2


def test_a_size_the_two_gpus_put_on_both_sides_of_a_bound_is_a_tie(bv):
    runs = [
        {
            "gpu": 0,
            "values": {"speedup": [0.993, 1.20, 1.04], "workload": [{"m": 176}, {"m": 192}, {"m": 255}]},
        },
        {
            "gpu": 1,
            "values": {"speedup": [1.016, 1.22, 1.06], "workload": [{"m": 176}, {"m": 192}, {"m": 255}]},
        },
    ]
    assert bv.ties(runs) == [
        {"size": 0, "workload": {"m": 176}, "speedup": [0.993, 1.016], "bound": 1.0},
        {"size": 2, "workload": {"m": 255}, "speedup": [1.04, 1.06], "bound": 1.05},
    ]
    assert bv.ties(runs[:1]) == [] and bv.ties([runs[0], {"gpu": 1, "error": "timed out"}]) == []


def test_a_script_gives_its_last_book_verify_line(bv):
    out = 'warming up\nBOOK_VERIFY {"values": {"ratio": 1.0}}\nBOOK_VERIFY {"values": {"ratio": 1.2}}\n'
    assert bv.script_values(out) == {"ratio": 1.2}
    with pytest.raises(ValueError, match="printed no BOOK_VERIFY line"):
        bv.script_values("nothing\n")


def test_a_script_runs_on_its_gpu_and_its_values_are_read(bv, tmp_path):
    path = write_manifest(tmp_path / "v", [claim()])
    (path.parent / "c1.py").write_text(
        'import json, os\nprint("BOOK_VERIFY " + json.dumps({"values": {"gpu": int(os.environ["HIP_VISIBLE_DEVICES"])}}))\n'
    )
    out = tmp_path / "out"
    out.mkdir()
    result = bv.run_one(claim(), 3, path.parent, out, 60)
    assert result["gpu"] == 3 and result["values"] == {"gpu": 3}
    assert (out / "c1.gpu3.log").read_text().startswith("BOOK_VERIFY")


def test_every_claim_runs_on_a_pair_until_the_time_limit(bv, tmp_path):
    claims = [claim(f"c{i}") for i in range(3)]
    path = write_manifest(tmp_path / "v", claims, [f"c{i}" for i in range(3)])
    now = [0.0]

    def runner(c, gpu, folder, out, seconds):
        now[0] += 3000  # each run takes 50 minutes of the clock
        return {"gpu": gpu, "values": {"ratio": 1.1 if c["id"] != "c1" else 1.0}}

    results = bv.run(
        path,
        tmp_path / "out",
        [0, 1],
        120,
        30,
        runner=runner,
        clock=lambda: now[0],
        platform=lambda gpu: {"gpu": "x"},
    )
    statuses = {cid: entry["status"] for cid, entry in results["claims"].items()}
    assert statuses == {"c0": "PASS", "c1": "FAIL", "c2": "NOT_RUN"}
    assert results["claims"]["c2"]["reason"] == "left unstarted by the time limit"
    assert json.loads((tmp_path / "out/results.json").read_text())["claims"]["c0"]["status"] == "PASS"


def test_a_claim_not_confirmed_may_not_be_left_in_the_book(bv, book, tmp_path):
    path = write_manifest(tmp_path / "v", [claim("c1"), claim("c2", new="Kept.")], ["c1", "c2"])
    results = tmp_path / "results.json"
    results.write_text(json.dumps({"claims": {"c1": {"status": "FAIL"}, "c2": {"status": "PASS"}}}))
    assert bv.residue(path, results, book) == ["c1 (FAIL): its new text is still in gemm/small_m.md"]
    (book / PAGE).write_text(f"# Small m\n\n{OLD}\n")
    assert bv.residue(path, results, book) == []


def test_a_claim_with_no_result_counts_as_not_run(bv, book, tmp_path):
    path = write_manifest(tmp_path / "v", [claim()])
    results = tmp_path / "results.json"
    results.write_text(json.dumps({"claims": {}}))
    assert bv.residue(path, results, book) == ["c1 (NOT_RUN): its new text is still in gemm/small_m.md"]


def test_a_residue_takes_a_malformed_manifest_as_nothing_passed_and_counts_text_the_base_had(
    bv, book, tmp_path
):
    results = tmp_path / "results.json"
    results.write_text(json.dumps({"claims": {}}))
    broken = tmp_path / "broken.json"
    broken.write_text('{"claims": [,]}')
    (line,) = bv.residue(broken, results, book)
    assert line.startswith("the manifest cannot be read")
    # a copy that is no object and a claim with no id are passed over, not a crash
    odd = write_manifest(tmp_path / "v", [claim(copies=["patterns/x.md"]), {"page": PAGE, "new": "absent"}])
    assert bv.residue(odd, results, book) == ["c1 (NOT_RUN): its new text is still in gemm/small_m.md"]


def test_the_command_exits_one_on_problems(bv, book, tmp_path, capsys):
    path = write_manifest(tmp_path / "v", [claim(new="absent")])
    assert bv.main(["check", "--manifest", str(path), "--book", str(book)]) == 1
    assert "its new text is not in" in capsys.readouterr().out
    assert subprocess.run(["python3", str(SCRIPT), "--help"], capture_output=True).returncode == 0


def test_a_change_may_add_no_line_naming_a_test_a_run_or_a_definition_file(bv, monkeypatch):
    diff = (
        "diff --git a/x b/x\n+++ b/harness/skills/kernel-optimization-book/gemm/small_m.md\n"
        "@@ -1 +1,7 @@\n"
        "+- E9 [2026-12, gfx950 (MI355X), N=2 GPUs, aklr validate bench] 1.12, 1.13\n"
        "+- E10 [2026-12, gfx950] 1.0; check: checks/gemm__small_m__02/check_1.py\n"
        "+The tensor-bounds check: a mask on each load.\n"
        "+see https://github.com/o/r/actions/runs/123456\n"
        "+impls/flydsl/some_schema/0123456789abcdef.json\n"
        "+measured by /tmp/gh-aw/agent/book-weekly/verify/c1.py\n"
        "-check: checks/old/check_1.py\n"
    )

    class Done:
        stdout = diff

    monkeypatch.setattr(bv.subprocess, "run", lambda *a, **k: Done())
    found = bv.forbidden("origin/main")
    assert [line.split(": ")[1] for line in found] == [
        "cites a test case",
        "names a test case's folder",
        "names a CI run",
        "names a kernel definition file",
        "names the run's scratch or its tests",
    ]
    assert all(line.startswith("harness/skills/kernel-optimization-book/gemm/small_m.md: ") for line in found)


def test_forbidden_reads_the_case_mappings_and_the_points_too(bv, monkeypatch):
    calls = []

    class Done:
        stdout = ""

    monkeypatch.setattr(bv.subprocess, "run", lambda args, **k: calls.append(args) or Done())
    bv.forbidden("origin/main")
    assert calls[0][-3:] == [
        "harness/skills/kernel-optimization-book",
        "harness/scripts/kernel_book/cases",
        "harness/scripts/kernel_book/points.jsonl",
    ]


def test_outside_sees_a_file_moved_into_the_book_from_where_it_was(bv, monkeypatch):
    calls = []

    class Done:
        stdout = "harness/skills/kernel-optimization-book/maintenance/redirects.tsv\n"

    monkeypatch.setattr(bv.subprocess, "run", lambda args, **k: calls.append(args) or Done())
    assert bv.outside("origin/main") == [
        "harness/skills/kernel-optimization-book/maintenance/redirects.tsv: outside the book's pages and its case mappings"
    ]
    assert "--no-renames" in calls[0]


def test_a_manifest_named_from_the_checkout_runs_its_scripts_from_their_folder(bv, tmp_path, monkeypatch):
    folder = tmp_path / "checkout" / ".book-verify"
    write_manifest(folder, [claim()])
    (folder / "c1.py").write_text('print("BOOK_VERIFY " + \'{"values": {"ratio": 1.1}}\')\n')
    monkeypatch.chdir(tmp_path / "checkout")
    results = bv.run(Path(".book-verify/manifest.json"), Path("out"), [0, 1], 10, 1, platform=lambda gpu: {})
    assert results["claims"]["c1"]["status"] == "PASS", results["claims"]["c1"]


def test_a_claims_copies_are_checked_and_stand_or_fall_with_it(bv, book, tmp_path):
    (book / "patterns").mkdir()
    (book / "patterns/x.md").write_text("| row | 1.2 |\n")
    copy = {"page": "patterns/x.md", "old": "| row | 1.1 |", "new": "| row | 1.2 |"}
    path = write_manifest(tmp_path / "v", [claim(copies=[copy, {"page": "patterns/x.md", "new": "absent"}])])
    assert bv.check(path, book) == ["claim c1 copy 2: its new text is not in patterns/x.md"]
    path = write_manifest(tmp_path / "w", [claim(copies=[copy])])
    results = tmp_path / "results.json"
    results.write_text(json.dumps({"claims": {"c1": {"status": "FAIL"}}}))
    (book / PAGE).write_text(f"# Small m\n\n{OLD}\n")
    assert bv.residue(path, results, book) == ["c1 (FAIL): its new text is still in patterns/x.md"]


def test_the_results_hold_the_platform_the_date_and_the_ruler_of_the_runs(bv, tmp_path):
    path = write_manifest(tmp_path / "v", [claim()])
    results = bv.run(
        path,
        tmp_path / "out",
        [0, 1],
        10,
        1,
        runner=lambda c, gpu, folder, out, seconds: {"gpu": gpu, "values": {"ratio": 1.1}},
        platform=lambda gpu: {"gpu": "AMD Instinct MI355X", "rocm": "7.1"},
    )
    assert results["platform"] == {"gpu": "AMD Instinct MI355X", "rocm": "7.1"}
    assert len(results["date"]) == 10 and "L2 cache flushed" in results["ruler"]["validate"]


T2_C1 = [1.351, 1.333, 1.223, 1.153, 1.139, 1.148, 1.134, 1.254, 1.289, 1.312]  # 12-11, GPU 1 of v3-115


def range_claim(stated, old):
    return claim(
        expect=[{"value": "speedup", "op": "range", "bound": stated}],
        old_expect=[{"value": "speedup", "op": "range", "bound": old}],
    )


def test_a_stated_range_passes_only_when_the_values_span_it(bv):
    runs = [{"gpu": 0, "values": {"speedup": T2_C1}}, {"gpu": 1, "values": {"speedup": T2_C1}}]
    assert bv.judge(range_claim([1.134, 1.351], [1.074, 1.285]), runs)[0] == "PASS"
    # a wrong new number a few percent off: the loose `within` passed it, a range does not
    assert bv.judge(range_claim([1.20, 1.36], [1.074, 1.285]), runs) == (
        "FAIL",
        "both GPUs miss speedup range [1.2, 1.36]: GPU 0 1.134 to 1.351, GPU 1 1.134 to 1.351",
    )
    loose = claim(expect=[{"value": "speedup", "op": "within", "bound": [1.07, 1.43]}])
    assert bv.judge(loose, runs)[0] == "PASS"


def test_an_expect_at_one_size_is_checked_at_that_size_alone(bv):
    values = {"speedup": [1.585, 1.559, 2.3], "workload": [{"m": 1}, {"m": 64}, {"m": 512}]}
    runs = [{"gpu": 0, "values": values}, {"gpu": 1, "values": values}]
    at_m1 = [{"value": "speedup", "op": "range", "bound": [1.514, 1.514], "at": {"m": 1}}]
    # the sentence's 1.514 at m 1: 1.585 is 4.7% off, though m 64's 1.559 would have met a range over all sizes
    assert bv.judge(claim(expect=at_m1), runs)[0] == "FAIL"
    assert bv.judge(claim(expect=[{**at_m1[0], "bound": [1.58, 1.58]}]), runs)[0] == "PASS"
    # a workload no run gave is not run: the check cannot say what the GPUs read there
    assert bv.judge(claim(expect=[{**at_m1[0], "at": {"m": 2}}]), runs) == (
        "NOT_RUN",
        'GPU 0 gave no finite value for speedup range [1.514, 1.514] at {"m": 2}',
    )
    # each GPU misses another size: no size is refuted on both, so the check is not run
    other = {"speedup": [1.514, 1.7, 2.3], "workload": values["workload"]}
    at_m64 = {"value": "speedup", "op": "range", "bound": [1.559, 1.559], "at": {"m": 64}}
    assert bv.judge(claim(expect=[*at_m1, at_m64]), [runs[0], {"gpu": 1, "values": other}]) == (
        "NOT_RUN",
        'the two GPUs disagree on speedup range [1.514, 1.514] at {"m": 1}: GPU 0 1.585, GPU 1 1.514',
    )


def test_at_is_for_a_validate_claims_workloads(bv, book, tmp_path):
    scripted = claim(expect=[{"value": "ratio", "op": ">=", "bound": 1.0, "at": {"m": 1}}])
    problems = bv.check(write_manifest(tmp_path / "v", [scripted]), book)
    assert "claim c1: expect ratio: `at` needs a validate test" in problems


def test_a_validate_claims_expects_name_its_values_and_take_sizes_it_runs(bv, book, tmp_path):
    validate = {"kind": "validate", "under": "aklr/plugins", "where": {"m": [8, 16]}}
    expect = [
        {"value": "speedup", "op": "range", "bound": [1.1, 1.1], "at": {"m": 1}},
        {"value": "ratio", "op": ">=", "bound": 1.0},
    ]
    problems = bv.check(
        write_manifest(tmp_path / "v", [claim(test=validate, expect=expect)], scripts=()), book
    )
    assert "claim c1: expect speedup: `at` takes m outside test.where" in problems
    assert "claim c1: expect 'ratio': a validate run gives speedup, candidate_ms, opponent_ms" in problems


def test_a_run_that_raises_is_a_failed_run_and_a_value_that_is_no_number_ties_nothing(bv, tmp_path):
    path = write_manifest(tmp_path / "v", [claim(), claim("c2")], scripts=("c1", "c2"))

    def runner(c, gpu, folder, out, seconds):
        if c["id"] == "c1":
            raise AttributeError("'list' object has no attribute 'get'")
        return {"gpu": gpu, "values": {"ratio": 1.1, "speedup": [1.1, None]}}

    results = bv.run(path, tmp_path / "out", [0, 1], 10, 1, runner=runner, platform=lambda gpu: {})
    assert (
        results["claims"]["c1"]["status"] == "NOT_RUN"
        and "AttributeError" in results["claims"]["c1"]["reason"]
    )
    assert results["claims"]["c2"]["status"] == "PASS" and results["claims"]["c2"]["ties"] == []


def test_a_check_that_cannot_tell_the_old_text_from_the_new_is_not_run(bv):
    runs = [{"gpu": 0, "values": {"speedup": T2_C1}}, {"gpu": 1, "values": {"speedup": T2_C1}}]
    status, reason = bv.judge(range_claim([1.134, 1.351], [1.13, 1.35]), runs)
    assert status == "NOT_RUN" and "cannot tell the old from the new" in reason


def test_a_claim_that_changes_a_number_must_say_what_the_old_number_would_show(bv, book, tmp_path):
    problems = bv.check(write_manifest(tmp_path / "v", [claim(old="The split recovers 9% at m 8.")]), book)
    assert problems == [
        "claim c1: its new text changes a number: give old_expect, what the old numbers would show"
    ]
    ok = claim(
        old="The split recovers 9% at m 8.",
        old_expect=[{"value": "ratio", "op": "range", "bound": [1.08, 1.1]}],
    )
    assert bv.check(write_manifest(tmp_path / "w", [ok]), book) == []
    wide = claim(tolerance=0.5)
    assert bv.check(write_manifest(tmp_path / "x", [wide]), book) == [
        "claim c1: tolerance 0.5 is not above 0 and at most 0.1"
    ]


def test_a_run_that_outlives_its_time_takes_what_it_started_with_it(bv, tmp_path):
    pid_file = tmp_path / "child.pid"
    script = tmp_path / "slow.py"
    script.write_text(
        "import subprocess, sys, time\n"
        f"child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"open({str(pid_file)!r}, 'w').write(str(child.pid))\n"
        "time.sleep(60)\n"
    )
    done = bv.run_group([sys.executable, str(script)], tmp_path, dict(os.environ), 2)
    assert done.returncode is None
    child = int(pid_file.read_text())
    time.sleep(0.2)
    assert not Path(f"/proc/{child}").exists() or "Z" in Path(f"/proc/{child}/stat").read_text().split()[2]


def test_the_results_are_written_after_every_run(bv, tmp_path):
    path = write_manifest(tmp_path / "v", [claim("c1"), claim("c2")], ["c1", "c2"])
    seen = []

    def runner(c, gpu, folder, out, seconds):
        results = out / "results.json"
        seen.append(json.loads(results.read_text())["complete"] if results.exists() else None)
        return {"gpu": gpu, "values": {"ratio": 1.1}}

    results = bv.run(path, tmp_path / "out", [0, 1], 10, 1, runner=runner, platform=lambda gpu: {})
    assert results["complete"] is True and False in seen


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("harness/skills/kernel-optimization-book/SKILL.md", True),
        ("harness/skills/kernel-optimization-book/gemm/small_m.md", True),
        ("harness/skills/kernel-optimization-book/cases/bf16_glm52_wide_n.md", True),
        ("harness/scripts/kernel_book/cases/a.json", True),
        ("harness/scripts/kernel_book/cases/deep/a.json", False),
        ("harness/scripts/kernel_book/points.jsonl", True),
        ("harness/scripts/kernel_book/advise.py", False),
        ("harness/scripts/kernel_book/sources/x/kernel_1.py", False),
        ("harness/skills/kernel-optimization-book/analysis/budget.py", False),
        ("harness/skills/kernel-optimization-book/maintenance/book_lint.py", False),
        ("harness/skills/kernel-optimization-book/CONTRIBUTING.md", False),
        (".github/workflows/x.yml", False),
    ],
)
def test_a_weekly_change_touches_the_books_pages_and_analysis_data_alone(bv, path, expected):
    assert bv.allowed(path) is expected


def test_a_removed_page_may_not_leave_a_delivered_kernel_it_covered_without_a_page(bv, tmp_path, monkeypatch):
    for name in ("gemm_n512_k7168", "gemm_n64_k7168", "gemm_n6144_k7168"):
        folder = tmp_path / "aklr/plugins/aiter/provider/gemm/impls/flydsl" / name
        folder.mkdir(parents=True)
        (folder / "0123456789abcdef.json").write_text(json.dumps({"name": name}))
    whole = {"sources": {"kernel_1": {"kernel": {"dir": "aklr/plugins/x/impls/flydsl/gemm_n512_k7168"}}}}
    kept = {"contracts": ["gemm"], "kernels": ["gemm_n6144_*"]}
    narrow = {"contracts": ["gemm"], "kernels": ["gemm_n64_k7168"]}
    at_base = {"narrow_n.json": whole, "wide_n.json": kept, "short_k.json": narrow}
    cases = tmp_path / bv.KERNEL_BOOK / "cases"
    cases.mkdir(parents=True)
    (cases / "wide_n.json").write_text(json.dumps({**kept, "kernels": ["gemm_n6144_*", "gemm_n64_*"]}))

    def git(*args):
        if args[0] == "merge-base":
            return "fork\n"
        if args[0] == "ls-tree":
            return "".join(f"{bv.KERNEL_BOOK}/cases/{name}\n" for name in at_base)
        return json.dumps(at_base[args[1].rsplit("/", 1)[1]])

    monkeypatch.setattr(bv, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(bv, "_git", git)
    # short_k's kernel moved to wide_n; narrow_n's went with its page
    assert bv.uncovered("origin/main") == ["gemm_n512_k7168: a delivered kernel no case page covers any more"]


def test_a_measured_number_the_change_adds_is_in_a_claim(bv, tmp_path, monkeypatch):
    """The opening run's claims are its output: a number a page gains is a claim's, or the run is refused."""
    root = tmp_path / "repo"
    book = root / "harness/skills/kernel-optimization-book"
    for folder in ("cases", "gemm"):
        (book / folder).mkdir(parents=True)

    def git(*args):
        subprocess.run(
            ["git", "-C", str(root), "-c", "user.name=a", "-c", "user.email=a@b", *args], check=True
        )

    (book / "cases/a.md").write_text("- E1 [m 1, 8]: 1.20 (10.0), 1.31 (12.5)\n")
    (book / "gemm/b.md").write_text("The fold saves 12% at m 8.\n")
    (book / "gemm/c.md").write_text("# C\n")
    (book / "INDEX.md").write_text("| a | 1.20 (10.0) |\n")
    git("init", "-q")
    git("add", ".")
    git("commit", "-q", "-m", "base")
    # a refresh of a.md, the 12% moved from b.md to c.md with its line and once more in a line of c.md's own, the
    # index row that repeats the refresh, and one new ratio
    (book / "cases/a.md").write_text(
        "- E1 [m 1, 8]: 1.20 (10.0), 1.31 (12.5)\n- E2 [m 1, 8]: 1.35 (9.1), 1.42 (11.0)\n"
    )
    (book / "gemm/b.md").write_text("The fold saves time at m 8.\n")
    (book / "gemm/c.md").write_text(
        "# C\n\nThe fold saves 12% at m 8.\nIt saves 12% with 8x8 tiles of FlyDSL 0.5.3.\n"
        "A move of 8% or more is refreshed, a speedup of at least 1.05x counts as won.\n"
    )
    (book / "INDEX.md").write_text("| a | 1.35 (9.1) |\n\nThe fold is 1.4x faster at m 64.\n")
    monkeypatch.setattr(bv, "REPO_ROOT", root)
    refresh = {"id": "c1", "page": "cases/a.md", "new": "- E2 [m 1, 8]: 1.35 (9.1), 1.42 (11.0)"}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"claims": [refresh]}))
    assert bv.unclaimed(manifest, "HEAD") == [
        "INDEX.md: 1.4x in no claim's new text there: The fold is 1.4x faster at m 64.",
        "gemm/c.md: 12% in no claim's new text there: It saves 12% with 8x8 tiles of FlyDSL 0.5.3.",
    ]
    # no manifest: no claim, and the refresh is refused too
    pages = sorted(line.split(":")[0] for line in bv.unclaimed(tmp_path / "none.json", "HEAD"))
    assert pages == ["INDEX.md", "INDEX.md", "cases/a.md", "gemm/c.md"]
    assert bv.main(["unclaimed", "--manifest", str(manifest), "--base", "HEAD"]) == 1
    manifest.write_text("{")
    [line] = bv.unclaimed(manifest, "HEAD")
    assert line.startswith(f"{manifest}: ")
    # both ends of a range, a decimal after "speedup", an upper-case x, a time in the parentheses
    stated = "1.07–1.35× and 10 to 20%, speedup 1.07 at m 8, 1.2X, 1.07 (48.0 µs)"
    assert bv.measured(stated) == {"1.07–1.35×", "10to20%", "1.07", "1.2X", "1.07(48.0µs)"}


def test_book_job_reads_only_the_returned_results_and_logs(tmp_path):
    import io
    import sys
    import tarfile

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))
    from safe.book import collect

    packed = io.BytesIO()
    with tarfile.open(fileobj=packed, mode="w") as archive:
        for name in ("results.json", "test.log", "../outside.log", "manifest.json"):
            member = tarfile.TarInfo(name)
            member.size = 2
            archive.addfile(member, io.BytesIO(b"{}"))
        link = tarfile.TarInfo("escape.log")
        link.type = tarfile.SYMTYPE
        link.linkname = "../outside.log"
        archive.addfile(link)
    (tmp_path / "outside.log").write_bytes(b"ok")
    results = tmp_path / "reports"
    results.mkdir()
    collect(packed.getvalue(), results)
    assert sorted(p.name for p in results.iterdir()) == ["results.json", "test.log"]
    assert (tmp_path / "outside.log").read_bytes() == b"ok"


def handed(folder, **phase):
    (folder / "phase.json").write_text(json.dumps({"phase": "open", "round": 1, **phase}))


def test_gpus_that_cannot_be_used_measure_nothing_and_say_so_apart_from_the_claims(
    bv, tmp_path, monkeypatch, capsys
):
    path = write_manifest(tmp_path / "v", [claim("c1"), claim("c2")], ["c1", "c2"])
    handed(path.parent, attempt=2, claims_run=70)
    monkeypatch.setattr(bv, "PLATFORM_SCRIPT", 'assert False, "torch sees no GPU"')
    monkeypatch.setattr(bv, "run_one", lambda *args: pytest.fail("a claim ran on a GPU that does not work"))
    assert bv.main(["run", "--manifest", str(path), "--out", str(tmp_path / "out"), "--gpus", "0-3"]) == 1
    assert "no claim was measured: infrastructure" in capsys.readouterr().err
    results = json.loads((tmp_path / "out/results.json").read_text())
    assert (results["outcome"], results["attempt"], results["claims_run"]) == ("infrastructure", 2, 70)
    assert results["complete"] and results["platform"] == {}
    for entry in results["claims"].values():
        assert (entry["status"], entry["cause"], entry["runs"]) == ("NOT_RUN", "infrastructure", [])
        assert "GPU 3: AssertionError: torch sees no GPU" in entry["reason"]


def test_a_gpu_that_stops_working_takes_no_more_claims_and_the_others_go_on(bv, tmp_path):
    claims = [claim(f"c{n}") for n in range(4)]
    path = write_manifest(tmp_path / "v", claims, [f"c{n}" for n in range(4)])
    down, ran = set(), []

    def runner(c, gpu, folder, out, seconds):
        ran.append((c["id"], gpu))
        if gpu == 3:
            down.add(gpu)
            return {"gpu": gpu, "error": "exited -6"}
        time.sleep(0.05)
        return {"gpu": gpu, "values": {"ratio": 1.1}}

    def platform(gpu):
        return {"error": "HSA_STATUS_ERROR"} if gpu in down | {4} else {"gpu": f"card {gpu}"}

    results = bv.run(path, tmp_path / "out", [0, 1, 2, 3, 4, 5], 10, 1, runner=runner, platform=platform)
    # GPU 4 never worked, so 5 waits for a partner: 2, once 3 stopped under a claim, the one claim not measured
    assert {gpu for _, gpu in ran} <= {0, 1, 2, 3, 5} and sum(gpu == 3 for _, gpu in ran) == 1
    causes = [entry["cause"] for entry in results["claims"].values()]
    assert sorted(causes, key=str) == [None, None, None, "infrastructure"]
    assert results["outcome"] == "measured" and results["broken"].keys() == {3, 4}


def test_a_claim_not_run_says_why_and_only_a_measured_one_counts_as_measured(bv, tmp_path):
    good, bad = {"gpu": 0, "values": {"ratio": 1.1}}, {"gpu": 1, "values": {"ratio": 1.0}}
    failed = {"gpu": 1, "error": "exited 1"}
    assert bv.cause(claim(), [good, good]) is None and bv.cause(claim(), [bad, bad]) is None
    assert bv.cause(claim(), [good, bad]) == "undecided"  # both GPUs measured it, and disagree
    assert bv.cause({**claim(), "old_expect": claim()["expect"]}, [good, good]) == "undecided"
    assert bv.cause(claim(), [good, failed]) == "run-failed"
    assert bv.cause(claim(), [good, {"gpu": 1, "values": {}}]) == "run-failed"
    assert bv.cause(claim(), []) == bv.cause(claim(), [good]) == "time-limit"
    assert bv.cause(claim(), [], dead=True) == "infrastructure"

    # working GPUs and tests that all fail: a second try would fail as the first, so it is not the infrastructure
    path = write_manifest(tmp_path / "v", [claim()])
    results = bv.run(
        path,
        tmp_path / "out",
        [0, 1],
        10,
        1,
        runner=lambda c, gpu, *_: {**failed, "gpu": gpu},
        platform=lambda gpu: {},
    )
    assert results["outcome"] == "unmeasured" and results["attempt"] == 1
    assert bv.outcome([]) == "none"


def test_a_validate_run_that_leaves_no_report_gives_its_own_last_word(bv, tmp_path, monkeypatch):
    done = subprocess.CompletedProcess([], 2, "", "usage: aklr\naklr validate: error: no visible device\n")
    monkeypatch.setattr(bv, "run_group", lambda *args: done)
    test = {"kind": "validate", "under": "aklr/plugins/x"}
    run = bv.run_one({"id": "c1", "test": test}, 0, tmp_path, tmp_path, 60)
    assert run["error"] == "exited 2: aklr validate: error: no visible device"


def test_a_probe_says_what_stopped_it_and_does_not_wait_for_ever(bv, monkeypatch):
    monkeypatch.setattr(
        bv, "PLATFORM_SCRIPT", 'import os; print(\'{"gpu": "\' + os.environ["HIP_VISIBLE_DEVICES"] + \'"}\')'
    )
    assert bv.probe_platform(5) == {"gpu": "5"}
    monkeypatch.setattr(bv, "PLATFORM_SCRIPT", "raise SystemExit(3)")
    assert bv.probe_platform(5) == {"error": "exited 3 and said nothing"}
    monkeypatch.setattr(bv, "PLATFORM_SCRIPT", "import time; time.sleep(60)")
    monkeypatch.setattr(bv, "PROBE_SECONDS", 0.3)
    assert bv.probe_platform(5) == {"error": "no answer in 0.3 s"}


def test_the_gpus_left_of_two_pairs_go_on_as_one(bv, tmp_path):
    claims = [claim(f"c{n}") for n in range(5)]
    path = write_manifest(tmp_path / "v", claims, [f"c{n}" for n in range(5)])
    down, ran = set(), []

    def runner(c, gpu, folder, out, seconds):
        ran.append((c["id"], gpu))
        if gpu in (0, 3):  # one of each pair stops under its first claim, the first GPU of all among them
            down.add(gpu)
            return {"gpu": gpu, "error": "exited -6"}
        return {"gpu": gpu, "values": {"ratio": 1.1}}

    def platform(gpu):
        return {"error": "HSA_STATUS_ERROR"} if gpu in down else {"gpu": f"card {gpu}", "rocm": "10.0"}

    results = bv.run(path, tmp_path / "out", [0, 1, 2, 3], 10, 1, runner=runner, platform=platform)
    causes = [entry["cause"] for entry in results["claims"].values()]
    assert sorted(causes, key=str) == [None, None, None, "infrastructure", "infrastructure"]
    assert {gpu for name, gpu in ran if results["claims"][name]["status"] == "PASS"} == {1, 2}
    # what passed keeps the machine it passed on, though the GPU asked first stopped later
    assert results["outcome"] == "measured" and results["platform"] == {"gpu": "card 0", "rocm": "10.0"}


def distributed_claim():
    return claim(
        test={"kind": "validate", "under": "aklr/plugins/fixture"},
        expect=[{"value": "speedup", "op": ">=", "bound": 1.05}],
    )


def test_grouped_validation_sees_every_rank_twice_and_keeps_the_pair_workers_separate(
    bv, tmp_path, monkeypatch
):
    path = write_manifest(tmp_path / "v", [claim("small"), distributed_claim()], ["small"])
    monkeypatch.setattr(bv, "validation_ranks", lambda under: 8)
    monkeypatch.setattr(bv, "REPO_ROOT", tmp_path)
    schema = Path("aklr/plugins/fixture/impls/hip/example/kernel.json")
    (tmp_path / schema).parent.mkdir(parents=True)
    (tmp_path / schema).write_text(
        json.dumps({"kernel": {"sources": ["kernel"]}, "workloads": [{"axes": {}}]})
    )
    launches = []
    expected = [7, 0, 3, 5, 2, 6, 4, 1]

    def launch(command, cwd, env, seconds):
        devices = [int(value) for value in env["HIP_VISIBLE_DEVICES"].split(",")]
        launches.append(devices)
        if "validate" in command:
            folder = Path(command[command.index("--out") + 1])
            folder.mkdir()
            row = {
                "schema_path": schema.as_posix(),
                "comparison": {"speedup": 1.2, "candidate_ms": [1], "opponent_ms": [1.2]},
            }
            report = {"validators": [{"name": "bench", "records": [row]}]}
            (folder / "report.json").write_text(json.dumps(report))
        return subprocess.CompletedProcess(command, 0, 'BOOK_VERIFY {"values": {"ratio": 1.1}}', "")

    monkeypatch.setattr(bv, "run_group", launch)
    out = tmp_path / "out"
    results = bv.run(path, out, expected, 10, 1, platform=lambda gpu: {})
    assert launches[2:] == [expected, expected]
    assert len(launches) == 4 and all(len(devices) == 1 for devices in launches[:2])
    assert launches[0] != launches[1]
    entry = results["claims"]["c1"]
    assert entry["status"] == results["claims"]["small"]["status"] == "PASS"
    assert "same" in entry["reason"] and "8" in entry["reason"]
    assert [r["gpus"] for r in entry["runs"]] == [expected, expected]
    assert len(list(out.glob("c1.*.log"))) == len(list(out.glob("c1.*.validation"))) == 2


def test_too_few_devices_never_starts_partial_groups_or_blocks_single_gpu_checks(bv, tmp_path, monkeypatch):
    path = write_manifest(tmp_path / "v", [distributed_claim(), claim("small")], ["small"])
    monkeypatch.setattr(bv, "validation_ranks", lambda under: 8)
    ran = []

    def runner(c, gpu, *_):
        ran.append(c["id"])
        return {"gpu": gpu, "values": {"ratio": 1.1}}

    results = bv.run(
        path,
        tmp_path / "out",
        list(range(8)),
        10,
        1,
        runner=runner,
        platform=lambda gpu: {"error": "offline"} if gpu == 4 else {},
    )
    entry = results["claims"]["c1"]
    assert (entry["status"], entry["cause"], entry["runs"]) == ("NOT_RUN", "infrastructure", [])
    assert "8" in entry["reason"] and "7" in entry["reason"]
    assert ran == ["small", "small"] and results["claims"]["small"]["status"] == "PASS"


def test_unfinished_snapshots_do_not_report_a_timeout_before_the_deadline(bv, tmp_path, monkeypatch):
    path = write_manifest(tmp_path / "v", [distributed_claim()], [])
    monkeypatch.setattr(bv, "validation_ranks", lambda _: 8)
    out = tmp_path / "out"
    snapshots = []

    def runner(*_):
        snapshots.append(json.loads((out / "results.json").read_text()))
        return {"values": {"speedup": [1.2]}}

    after = bv.run(path, out, list(range(8)), 10, 1, runner=runner, platform=lambda gpu: {})
    assert len(snapshots) == 2
    for n, snapshot in enumerate(snapshots):
        entry = snapshot["claims"]["c1"]
        assert not snapshot["complete"] and len(entry["runs"]) == n
        assert entry["cause"] == "incomplete" and "time limit" not in entry["reason"]
        assert f"{n} of 2" in entry["reason"]
    assert after["complete"] and after["claims"]["c1"]["status"] == "PASS"
    assert after["claims"]["c1"]["cause"] is None


def test_group_repetitions_share_one_deadline(bv, tmp_path, monkeypatch):
    path = write_manifest(tmp_path / "v", [distributed_claim()], [])
    monkeypatch.setattr(bv, "validation_ranks", lambda under: 8)
    now = [0]

    def runner(c, group, *_):
        now[0] += 100
        return {"values": {"speedup": [1.2]}}

    entry = bv.run(
        path,
        tmp_path / "out",
        list(range(8)),
        2,
        2,
        runner=runner,
        clock=lambda: now[0],
        platform=lambda gpu: {},
    )["claims"]["c1"]
    assert len(entry["runs"]) == 1
    assert (entry["status"], entry["cause"]) == ("NOT_RUN", "time-limit")


def test_group_width_comes_from_every_contract_and_unknown_width_never_falls_back_to_one(
    bv, tmp_path, monkeypatch
):
    root = tmp_path / "aklr/plugins/fixture"
    schemas = root / "impls/hip/example"
    schemas.mkdir(parents=True)
    (root / "notes.json").write_text("{}")
    for n in (1, 4):
        data = {"attrs": {"peers": n}, "workloads": [{"axes": {"rows": 3}}]}
        (schemas / f"{n}.json").write_text(json.dumps(data))
    contract = SimpleNamespace(
        point_from_json=lambda data, axes: data["attrs"], ranks_at=lambda point: point["peers"]
    )
    registry = SimpleNamespace(for_schema_json=lambda data: contract)
    module = SimpleNamespace(ContractRegistry=SimpleNamespace(default=lambda: registry))
    monkeypatch.setitem(sys.modules, "aklr.core.contract.registry", module)
    monkeypatch.setattr(bv, "REPO_ROOT", tmp_path)
    path = write_manifest(tmp_path / "v", [distributed_claim()], [])
    devices = []

    def runner(c, group, *_):
        devices.append(group.devices)
        return {"values": {"speedup": [1.2]}}

    def run():
        return bv.run(path, tmp_path / "out", list(range(8)), 10, 1, runner=runner, platform=lambda _: {})[
            "claims"
        ]["c1"]

    entry = run()
    assert entry["status"] == "PASS" and "disjoint groups" in entry["reason"]
    assert devices == [(0, 1, 2, 3), (4, 5, 6, 7)]
    (schemas / "4.json").write_text("{}")
    blocked = run()
    assert (blocked["status"], blocked["cause"], blocked["runs"]) == ("NOT_RUN", "run-failed", [])
    assert len(devices) == 2


def test_midrun_device_fault_stops_a_same_group_repeat(bv, tmp_path, monkeypatch):
    path = write_manifest(tmp_path / "v", [distributed_claim(), claim("small")], ["small"])
    monkeypatch.setattr(bv, "validation_ranks", lambda _: 8)
    launched = []

    def runner(c, device, *_):
        if c["id"] == "c1":
            launched.append(device)
            return {"error": "collective failed"}
        return {"gpu": device, "values": {"ratio": 1.1}}

    results = bv.run(
        path,
        tmp_path / "out",
        list(range(8)),
        10,
        1,
        runner=runner,
        platform=lambda g: {"error": "offline"} if launched and g == 2 else {},
    )
    entry = results["claims"]["c1"]
    assert len(launched) == 1 and entry["cause"] == "infrastructure"
    assert "GPU 2" in entry["reason"] and entry["status"] == "NOT_RUN"
    assert results["claims"]["small"]["status"] == "PASS"


def test_single_gpu_results_survive_a_failed_group_and_probes_run_together(bv, tmp_path, monkeypatch):
    path = write_manifest(tmp_path / "v", [distributed_claim(), claim("small")], ["small"])
    monkeypatch.setattr(bv, "validation_ranks", lambda _: 8)
    launched = []
    probes = threading.Barrier(8, timeout=3)

    def probe(gpu):
        if launched:
            probes.wait()
        return {}

    def runner(c, devices, folder, out, seconds):
        if c["id"] == "small":
            return {"gpu": devices, "values": {"ratio": 1.2}}
        launched.append(json.loads((out / "results.json").read_text())["claims"]["small"]["status"])
        return {"error": "collective timed out"}

    result = bv.run(path, tmp_path / "out", list(range(8)), 10, 1, runner=runner, platform=probe)
    assert launched == ["PASS"] and probes.n_waiting == 0
    entry = result["claims"]["c1"]
    assert (entry["status"], entry["cause"], entry["reason"]) == (
        "NOT_RUN",
        "run-failed",
        "collective timed out",
    )
    assert result["claims"]["small"]["status"] == "PASS"


def test_script_can_request_a_full_group_without_overriding_contracts(bv, tmp_path):
    spec = {"kind": "script", "file": "c1.py", "ranks": 8}
    path = write_manifest(tmp_path / "v", [claim(test=spec)])
    assert bv.check_test(spec, path.parent) == []
    for bad in (0, -1, True, "8", 1.5):
        assert bv.check_test(dict(spec, ranks=bad), path.parent)
    script = path.parent / "c1.py"
    script.write_text(
        'import os,json\nprint("BOOK_VERIFY "+json.dumps({"values":{"ratio":len(os.environ["HIP_VISIBLE_DEVICES"].split(","))}}))\n'
    )
    result = bv.run(path, tmp_path / "out", list(range(8)), 10, 1, platform=lambda _: {})
    assert [r["values"]["ratio"] for r in result["claims"]["c1"]["runs"]] == [8, 8]


def test_a_validate_failure_names_the_resource_shortage_not_the_footer(bv, tmp_path, monkeypatch):
    done = subprocess.CompletedProcess(
        [],
        3,
        "",
        "bench: platform_fault "
        + "x" * 400
        + ": cannot supply 8 resources for task a1\nbench: workloads: 8, demoted: 0",
    )
    monkeypatch.setattr(bv, "run_group", lambda *_: done)
    result = bv.run_one(distributed_claim(), 0, tmp_path, tmp_path, 60)
    assert "cannot supply 8 resources" in result["error"]


def test_failed_cleanup_quarantines_the_group_instead_of_polluting_the_next_claim(bv, tmp_path, monkeypatch):
    specs = [claim(i, test={"kind": "script", "file": f"{i}.py", "ranks": 8}) for i in ("c1", "c2")]
    path = write_manifest(tmp_path / "v", specs, ["c1", "c2"])
    calls = []

    class Stuck:
        pid = 123
        stdout = stderr = SimpleNamespace(close=lambda: None)

        def communicate(self, timeout):
            calls.append(timeout)
            raise subprocess.TimeoutExpired([], timeout, output=b"started", stderr=b"rank 3 stalled")

        def wait(self, timeout):
            return 0

    monkeypatch.setattr(bv.subprocess, "Popen", lambda *args, **kwargs: Stuck())
    monkeypatch.setattr(bv.os, "killpg", lambda *args: None)
    result = bv.run(path, tmp_path / "out", list(range(8)), 30, 1, platform=lambda g: {})
    assert calls == [60, 60]
    assert (tmp_path / "out/c1.group1.log").read_text() == "started\n--- stderr\nrank 3 stalled"
    assert result["claims"]["c1"]["cause"] == "infrastructure"
    assert result["claims"]["c2"]["runs"] == []
    assert result["claims"]["c2"]["cause"] == "infrastructure"
    assert len(result["broken"]) == 8


def test_deadline_does_not_turn_a_short_probe_into_an_outage(bv, tmp_path):
    path = write_manifest(tmp_path / "v", [claim(test={"kind": "script", "file": "c1.py", "ranks": 8})])
    now = [0]

    def runner(*args):
        now[0] = 599.4
        return {"error": "no result in 599 s"}

    def platform(gpu):
        return {"error": "probe had no time"} if now[0] else {}

    result = bv.run(
        path, tmp_path / "out", list(range(8)), 10, 30, runner=runner, platform=platform, clock=lambda: now[0]
    )
    assert result["broken"] == {}
    assert result["claims"]["c1"]["cause"] == "run-failed"


@pytest.mark.parametrize(
    "gap",
    [
        "unmeasured",
        "absent",
        "duplicate",
        "wrong-file",
        "extra-duplicate",
        "extra-file",
        "aborted",
        "not-declared",
        "changed-coverage",
    ],
)
def test_partial_measurement_cannot_certify_a_multi_size_claim(bv, tmp_path, monkeypatch, gap):
    monkeypatch.setattr(bv, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(bv, "validation_ranks", lambda _: 4)
    c = distributed_claim()
    c["test"]["where"] = {"rows": [1, 2]}
    folder = tmp_path / c["test"]["under"] / "impls/hip/example"
    folder.mkdir(parents=True)

    def schema(name, sizes):
        path = folder / name
        data = {"kernel": {"sources": ["kernel"]}, "workloads": [{"axes": {"rows": n}} for n in sizes]}
        path.write_text(json.dumps(data))
        return path.relative_to(tmp_path).as_posix()

    a = schema("a.json", [1, 2, 3] if gap != "not-declared" else [1, 3])
    b = schema("b.json", [1])
    other = schema("other-arch.json", [1])

    def row(s, n):
        return {
            "schema_path": s,
            "workload": {"axes": {"rows": n}},
            "comparison": {"speedup": 1.2, "candidate_ms": [1], "opponent_ms": [1.2]},
        }

    def run(complete):
        def launch(command, *_):
            records = [row(a, 1), row(a, 2), row(b, 1), dict(row(a, 3), comparison=None)]
            if not complete:
                if gap == "unmeasured":
                    records[1]["comparison"] = None
                if gap in {"absent", "not-declared"}:
                    records.pop(1)
                if gap == "duplicate":
                    records[1] = row(a, 1)
                if gap == "wrong-file":
                    records[2] = row(other, 1)
                if gap == "extra-duplicate":
                    records.append(row(a, 1))
                if gap == "extra-file":
                    records.append(row(other, 1))
                if gap == "aborted":
                    records[1]["comparison"] = None
            bench = {"name": "bench", "records": records, "skipped_schemas": {other: "unsupported device"}}
            out = Path(command[command.index("--out") + 1])
            out.mkdir()
            if not complete and gap == "changed-coverage" and "group2" in out.name:
                # Same axes on a different implementation. Each run is complete on its own.
                records[2] = row(other, 1)
                bench["skipped_schemas"] = {b: "unsupported device"}
            code = 0
            if not complete and gap == "aborted":
                code = 3
                bench.update(
                    status="aborted",
                    findings=[
                        {"code": "platform_fault", "schema_path": a, "workload": {"axes": {"rows": 2}}}
                    ],
                )
            (out / "report.json").write_text(json.dumps({"validators": [bench]}))
            return subprocess.CompletedProcess(command, code, "", "")

        monkeypatch.setattr(bv, "run_group", launch)
        path = write_manifest(tmp_path / "v", [c], [])
        return bv.run(path, tmp_path / str(complete), list(range(8)), 5, 1, platform=lambda _: {})["claims"][
            "c1"
        ]

    failed = run(False)
    assert (failed["status"], failed["cause"]) == ("NOT_RUN", "run-failed")
    if gap != "not-declared":
        good = run(True)
        assert good["status"] == "PASS"
        assert [r["skipped_schemas"] for r in good["runs"]] == [{other: "unsupported device"}] * 2


@pytest.mark.parametrize("audit_failed", [False, True])
@pytest.mark.parametrize("missing_selected", [False, True])
def test_fault_outside_claim_preserves_the_selected_result(
    bv, tmp_path, monkeypatch, audit_failed, missing_selected
):
    monkeypatch.setattr(bv, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(bv, "validation_ranks", lambda _: 4)
    c = distributed_claim()
    c["test"]["where"] = {"rows": 1}
    schema = Path(c["test"]["under"]) / "impls/hip/example/a.json"
    (tmp_path / schema.parent).mkdir(parents=True)
    small = {"axes": {"rows": 1}}
    large = {"axes": {"rows": 1024}}
    (tmp_path / schema).write_text(
        json.dumps({"kernel": {"sources": ["kernel"]}, "workloads": [small, large]})
    )

    def launch(command, *_):
        records = [
            {
                "schema_path": schema.as_posix(),
                "workload": small,
                "comparison": {"speedup": 1.2, "candidate_ms": [1], "opponent_ms": [1.2]},
            },
            {"schema_path": schema.as_posix(), "workload": large, "comparison": None},
        ]
        finding = {"code": "platform_fault", "schema_path": schema.as_posix(), "workload": large}
        bench = {"name": "bench", "status": "aborted", "findings": [finding], "records": records}
        if missing_selected:
            records[0]["comparison"] = None
            bench["status"] = "failed"
            bench["findings"].append(
                {"code": "numeric_mismatch", "workload": small, "schema_path": schema.as_posix()}
            )
        audit = {"name": "audit", "status": "failed" if audit_failed else "passed"}
        out = Path(command[command.index("--out") + 1])
        out.mkdir()
        (out / "report.json").write_text(json.dumps({"validators": [audit, bench]}))
        return subprocess.CompletedProcess(
            command, 1 if audit_failed or missing_selected else 3, "", "platform_fault rows=1024"
        )

    monkeypatch.setattr(bv, "run_group", launch)
    path = write_manifest(tmp_path / "v", [c], [])
    entry = bv.run(path, tmp_path / "out", list(range(8)), 5, 1, platform=lambda _: {})["claims"]["c1"]
    if missing_selected:
        assert entry["status"] == "NOT_RUN"
        assert "no measurement" in entry["reason"] and "1024" not in entry["reason"]
    else:
        assert entry["status"] == "PASS"
        assert [r["values"]["workload"] for r in entry["runs"]] == [[small["axes"]]] * 2


def test_another_operator_must_match_its_declared_axes_before_we_ignore_its_fault(bv):
    finding = {"code": "platform_fault", "schema_path": "other.json", "workload": {"axes": {"cols": 2}}}
    bench = {"name": "bench", "status": "aborted", "findings": [finding]}
    decl = {"workloads": [{"axes": {"cols": 2}}]}
    bv.check_validation_exit([bench], 3, {"rows": 1}, [("other.json", decl)])
    for path, data in [
        ("wrong.json", decl),
        ("other.json", {"workloads": [{"axes": {"cols": 2, "rows": 1}}]}),
    ]:
        with pytest.raises(ValueError, match="validation aborted"):
            bv.check_validation_exit([bench], 3, {"rows": 1}, [(path, data)])


@pytest.mark.parametrize(
    "code,validators",
    [
        (-9, []),
        (3, []),
        (3, [{"name": "bench", "status": "aborted"}]),
        (
            1,
            [
                {
                    "name": "bench",
                    "status": "aborted",
                    "findings": [{"code": "platform_fault", "workload": None}],
                }
            ],
        ),
        (
            3,
            [
                {
                    "name": "bench",
                    "status": "aborted",
                    "findings": [{"code": "platform_fault", "workload": {"axes": {"cols": 2}}}],
                }
            ],
        ),
    ],
)
def test_unexplained_abort_is_not_an_excluded_size(bv, code, validators):
    with pytest.raises(ValueError, match="validation aborted"):
        bv.check_validation_exit(validators, code, {"rows": [1, 2]})
