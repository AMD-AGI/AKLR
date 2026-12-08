# Tests

1. **TDD loop.** Load the `aklr:tdd` skill before writing or changing a test here, and follow its loop.
2. **Public API only.** A test touches no name that starts with `_`, ours or a dependency's. A name
   a public package's `__init__` exports is public. Private code is tested through the public API
   in front of it; if no public call reaches a behaviour, it gets no test. These are the `aklr:tdd`
   skill's pre-agreed seams: write the test at one directly; confirm with the user only an
   interface still undecided.
3. **No kernel tests.** The validation bench (`python -m aklr validate`) tests every committed
   kernel; a test here does not repeat it. A test of the machinery (builders, dispatch, the bench
   itself) uses the toy kernels in `tests/op_case.py`.
4. **No reference or baseline tests.** A contract's `reference.py` and `baseline.py` declare its
   accuracy and its performance bar. People maintain them and code owners review them; a unit test
   cannot tell a right declaration from a wrong one. When one changes, validation re-benches the
   contract's kernels.
5. **Tests are fast.** The whole of `tests/` must stay far shorter than a validation run. A test
   that takes more than a few seconds, or sweeps every contract, schema or Point on a GPU, belongs
   in validation, not here. Check with `pytest --durations=20`.
6. **No GPU.** Every test runs on a machine without a GPU. A test of the machinery replaces the
   system boundary with a mock (`monkeypatch`): the GPU and its driver (`DeviceTarget.current`),
   the compiler (`hip_compiler` in `conftest.py`), the executor's processes. What only a real GPU
   can show is validation's to show.
7. **Layout.** `tests/<path>/test_<what>.py` tests code in `aklr/<path>/`; every directory has an
   `__init__.py`. The exception: `tests/benchmarks/` tests `benchmarks/` at the repository root,
   outside `aklr/` (`test_agentx_*.py` test `benchmarks/agentx/`, `test_e2e_perf_*.py` test
   `benchmarks/e2e_perf/`, `test_accuracy_*.py` test `benchmarks/accuracy/`,
   `test_kernels_report.py` tests `benchmarks/kernels_report/`). Code
   shared by test modules that is not a fixture goes in a plain module beside
   them (`agentx_results.py`, `e2e_results.py`, `accuracy_results.py`). No module imports a
   `test_*.py` or a `conftest.py`.
8. **Fixtures.** A fixture starts in the test module that uses it. When a second module needs it,
   move it to the `conftest.py` of their nearest common directory. A `conftest.py` holds fixtures
   and hooks only.
   - Keep the default function scope. Widen it only for a value that is costly to build and that no
     test changes.
   - Tear down after `yield`.
   - `autouse` is for isolation only, as `aklr_env` is.
   - Use `tmp_path`, `monkeypatch`, `capsys` and `caplog` instead of writing your own.
9. **Test functions.** Write plain `def test_<behaviour>` functions with bare `assert`, not
   `unittest.TestCase`. One behaviour over several inputs is one test under
   `pytest.mark.parametrize`, with `ids` when the values do not read as names. Give `pytest.raises`
   a `match`. A test passes alone and in any order: it leaves no state behind in a module, a class
   or the process.
10. **Markers.** Markers are registered in `conftest.py`.
11. **Checks.** Run `pre-commit run` after changing a test. Fix what it reports in the test; do not
    add an ignore.
