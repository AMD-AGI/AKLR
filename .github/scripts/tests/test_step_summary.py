import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path

PATH = Path(__file__).parents[1] / "step_summary.py"
SPEC = importlib.util.spec_from_file_location("step_summary", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

GITHUB_LIMIT = 1024 * 1024


def report(rows, failing=("regressed", "failed")):
    """A validation report.md as aklr validate writes one: status, validator table, a bench table a row a
    workload (every 1000th row ``failing``'s), findings, sanitize."""
    lines = [
        "## AKLR validation: failed (bench)",
        "",
        "| validator | status | findings | elapsed seconds |",
        "| --- | --- | --- | --- |",
        "| bench | failed | 2 | 4600.2 |",
        "",
        "### bench",
        "",
        "| schema | workload | verdict | versus | ratio | speedup | candidate ms | opponent ms | inputs |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for i in range(rows):
        verdict = failing[(i // 1000) % len(failing)] if i % 1000 == 999 else "passed"
        lines.append(
            f"| triton/op{i:06d}/0123abcd | n_tokens={i} | {verdict} | baseline x.Baseline | 1.1 | 1.1 | 0.6 | 0.7 | drawn |"
        )
    lines += [
        "",
        "- `no_qualifying_workload` triton/gdn_prefill/176b79e8 / -: no workload cleared Soft Entry (1.03)",
        "- `regressed` triton/op000999/0123abcd / n_tokens=999: ratio 0.968",
        "",
        "### sanitize",
        "",
        "| tool | scope | clean | rejected | unchecked |",
        "| --- | --- | --- | --- | --- |",
        "| rocjitsu | launches | 2538 | 0 | 9358 |",
    ]
    return "\n".join(lines) + "\n"


def rejections(rows):
    """Sanitize's and verify's rejection tables as their reports write them: no verdict column, a row a rejection."""
    sanitize = [
        "### sanitize: rejected",
        "",
        "| schema | workload | kernel | tool | category | detail |",
        "| --- | --- | --- | --- | --- | --- |",
    ] + [
        f"| triton/op{i:06d}/0123abcd | n_tokens={i} | k{i} | rocjitsu | out_of_bounds | read past the end |"
        for i in range(rows)
    ]
    verify = [
        "### verify: rejected",
        "",
        "| schema | workload | kernel | rule | status | detail |",
        "| --- | --- | --- | --- | --- | --- |",
    ] + [
        f"| triton/op{i:06d}/0123abcd | n_tokens={i} | k{i} | accuracy | rejected | sqnr 9.1 dB |"
        for i in range(rows)
    ]
    return "\n".join(["", *sanitize, "", *verify]) + "\n"


class StepSummaryTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.summary = self.dir / "summary.md"
        self.summary.write_text("PR head: `abc`\n")

    def write(self, name, text):
        path = self.dir / name / "report.md"
        path.parent.mkdir()
        path.write_text(text)
        return path

    def test_reports_within_the_limit_are_appended_whole(self):
        a, b = self.write("validation-report", report(100)), self.write("validation-check", report(50))
        MODULE.summarize(self.summary, [(a, "validation-report-x-1"), (b, "validation-check-x-1")])
        self.assertEqual(self.summary.read_text(), "PR head: `abc`\n" + a.read_text() + b.read_text())

    def test_reports_over_the_limit_are_summarized_under_it_their_failures_and_files_kept(self):
        big, check = (
            self.write("validation-report", report(20000)),
            self.write("validation-check", report(9000)),
        )
        self.assertGreater(len(big.read_bytes()) + len(check.read_bytes()), GITHUB_LIMIT)
        before = {p: hashlib.md5(p.read_bytes()).hexdigest() for p in (big, check)}
        MODULE.summarize(
            self.summary,
            [(big, "validation-report-sglang-test-1"), (check, "validation-check-sglang-test-1")],
        )
        out = self.summary.read_text()
        self.assertLess(len(out.encode()), GITHUB_LIMIT)
        # the reports themselves, the artifacts' content, untouched
        self.assertEqual(before, {p: hashlib.md5(p.read_bytes()).hexdigest() for p in (big, check)})
        for line in big.read_text().splitlines():
            failing = " | regressed | " in line or " | failed | " in line
            if line.startswith(("##", "- `")) or failing or "| bench | failed |" in line:
                self.assertIn(line, out)
        self.assertIn("The whole report is the artifact `validation-report-sglang-test-1`", out)
        self.assertIn("The whole report is the artifact `validation-check-sglang-test-1`", out)
        self.assertIn("passed rows left out of this summary", out)
        self.assertNotIn("| n_tokens=1 | passed |", out)

    def test_a_digest_still_over_its_share_is_cut_at_a_line_and_says_so(self):
        big = self.write(
            "validation-report", report(20000, failing=("regressed",)).replace("| passed |", "| regressed |")
        )
        MODULE.summarize(self.summary, [(big, "validation-report-x-1")], limit=200 * 1024)
        out = self.summary.read_text()
        self.assertLess(len(out.encode()), 200 * 1024)
        self.assertTrue(out.rstrip().endswith("Cut here to fit the limit."))
        self.assertIn("## AKLR validation: failed (bench)", out)

    def test_rejection_tables_without_a_verdict_column_are_kept_whole(self):
        big = self.write("validation-report", report(20000) + rejections(120))
        self.assertGreater(len(big.read_bytes()), GITHUB_LIMIT)
        MODULE.summarize(self.summary, [(big, "validation-report-x-1")])
        out = self.summary.read_text()
        self.assertLess(len(out.encode()), GITHUB_LIMIT)
        for line in rejections(120).splitlines():
            if line.startswith("| triton/"):
                self.assertIn(line, out)
        self.assertIn("passed rows left out of this summary", out)

    def test_a_digest_of_which_no_line_fits_beside_its_notes_is_left_out(self):
        self.summary.write_text("x" * (200 * 1024 - 100) + "\n")  # room for less than the notes
        big = self.write("validation-report", report(20000))
        appended = MODULE.summarize(self.summary, [(big, "validation-report-x-1")], limit=200 * 1024)
        self.assertEqual(appended, 0)
        self.assertLessEqual(len(self.summary.read_bytes()), 200 * 1024)

    def test_every_part_with_its_notes_stays_within_the_limit(self):
        self.summary.write_text("x" * (200 * 1024 - 4096) + "\n")
        reports = [
            (self.write(f"validation-{k}", report(20000)), f"validation-{k}-x-1") for k in ("report", "check")
        ]
        MODULE.summarize(self.summary, reports, limit=200 * 1024)
        self.assertLessEqual(len(self.summary.read_bytes()), 200 * 1024)


if __name__ == "__main__":
    unittest.main()
