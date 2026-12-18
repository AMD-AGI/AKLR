# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A kernel's results as they are written: the results file, and the report someone reads."""

import json

from aklr.core.kernel import KernelResults
from aklr.evaluation.report import report, write_results
from tests.fake_op.kernels import here, kernel_file, results_file, this_machine, workload


def test_a_report_has_a_line_per_workload_and_what_went_wrong_under_it(operator, tmp_path):
    data = results_file(operator, "000000a1", kernel_file([workload(4), workload(5)]), speedups=[2.0, 1.0])
    correctness = data["results"][1]["tasks"][1]
    correctness |= {"passed": False, "baseline_passed": False, "reason": "group 0: y: wrong"}
    results = KernelResults.from_json(operator, data)
    passed = "static_check pass  correctness pass  cudagraph pass  torch_compile pass  performance measured"
    assert report(results).splitlines() == [
        f"kernel 000000a1 on {here()} ({this_machine()}), seed 0, repeats 1",
        f"m=4  k=8  {passed}  2.00x  qualified",
        f"m=5  k=8  {passed.replace('correctness pass', 'correctness FAIL')}  1.00x  not qualified",
        "    correctness: group 0: y: wrong",
        "    correctness: CHECK: the baseline is wrong or raised, to be looked into",
    ]

    write_results(results, tmp_path)
    assert json.loads((tmp_path / "000000a1.results.json").read_text()) == data
    assert (tmp_path / "000000a1.report.txt").read_text() == report(results) + "\n"
