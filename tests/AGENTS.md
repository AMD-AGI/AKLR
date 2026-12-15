# Tests

`pre-commit run` checks the layout and scope of tests; what it cannot check:

- Tests are fast: one that takes more than a few seconds, or sweeps every contract, schema or Point
  on a GPU, belongs in validation, not here. Check with `pytest --durations=20`.
- A test of the machinery (builders, dispatch, the bench) uses the toy kernels in `tests/op_case.py`
  and replaces the system boundary with a mock (`monkeypatch`): the GPU and its driver
  (`DeviceTarget.current`), the compiler (`hip_compiler` in `conftest.py`), the executor's processes.
- A fixture starts in the test module that uses it and moves to the nearest common `conftest.py`
  when a second module needs it. Keep function scope unless the value is costly and no test changes
  it; `autouse` is for isolation only.
- One behaviour over several inputs is one test under `pytest.mark.parametrize`; give
  `pytest.raises` a `match`.
