---
title: FlyDSL's own tests and benchmark scripts — where they live, how they run, what they measure
kind: method
lever: flydsl_repo_tests
ops: [any]
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=3 where an Evidence line ends with a check, each run again on a second GPU; the rest is source-semantics, read from FlyDSL v0.3.2"
sources:
  - ROCm/FlyDSL@dd8373349:tests/README.md
  - ROCm/FlyDSL@dd8373349:tests/pytest.ini
  - ROCm/FlyDSL@dd8373349:tests/conftest.py
  - ROCm/FlyDSL@dd8373349:tests/kernels/conftest.py
  - ROCm/FlyDSL@dd8373349:tests/language/conftest.py
  - ROCm/FlyDSL@dd8373349:tests/language/lang_utils.py
  - ROCm/FlyDSL@dd8373349:tests/arch_compat.py
  - ROCm/FlyDSL@dd8373349:tests/test_common.py
  - ROCm/FlyDSL@dd8373349:tests/utils.py
  - ROCm/FlyDSL@dd8373349:tests/kernels/benchmark_common.py
  - ROCm/FlyDSL@dd8373349:tests/kernels/test_vec_add.py
  - ROCm/FlyDSL@dd8373349:tests/kernels/test_preshuffle_gemm.py:703
  - ROCm/FlyDSL@dd8373349:tests/kernels/test_fp4_gemm_4wave.py:143
  - ROCm/FlyDSL@dd8373349:tests/python/examples/aot_example.py
  - ROCm/FlyDSL@dd8373349:scripts/run_tests.sh
  - ROCm/FlyDSL@dd8373349:scripts/run_benchmark.sh
  - ROCm/FlyDSL@dd8373349:scripts/compare_benchmark.py
  - ROCm/FlyDSL@dd8373349:scripts/dumpir.sh
  - ROCm/FlyDSL@dd8373349:python/flydsl/utils/env.py
  - ROCm/FlyDSL@dd8373349:.github/workflows/flydsl.yaml
---

# FlyDSL's own tests and benchmarks

> Paths are relative to a FlyDSL checkout at tag `v0.3.2` (`dd8373349`). Later tags move files and add
> suites: check out the tag that matches the installed `flydsl` before running anything here.

## Route here when
- You are working inside a FlyDSL checkout: changing FlyDSL itself, or reproducing an upstream test or
  benchmark number.
- You want to copy an upstream harness, reference or helper.

**Time a kernel of your own per `../gemm/measurement.md`, not with FlyDSL's `run_perftest` (`tests/test_common.py`)
or `run_benchmark.sh`.** With `FLYDSL_PERFTEST_USE_EVENTS=1`, `run_perftest` puts one event pair around 20 eager
calls, so the host's launch interval is inside the time: it read 17.0-34.9 µs for calls the flushed graph timer read
at 4.45-16.07 µs, and reversed the winner of two bf16 GEMMs (aiter 1.31x faster, the events path ranking the other
1.99x faster) *(field, E1)*. Never rank kernels with it. Its default `torch.profiler` path, the one `run_benchmark.sh`
runs, named the same winner as the flushed timer at all six places but read 2.4-5.0% high at five *(field, E1)*: its
absolute times and gaps of a few percent do not carry over; for another op, or a call that launches several kernels,
compare it with the flushed timer before using it. A kernel's source cannot import `tests.*`: the `flydsl`
wheel ships no `tests/` *(field, E1)*; copy what you need.

## 1. Environment

- Run from the repository root with the root on `PYTHONPATH` (the tests import `tests.*` and `kernels.*`). With the
  pinned wheel (`flydsl==0.3.2`), `export PYTHONPATH=$PWD` is enough. With a source build in `build-fly/` (or
  `$FLY_BUILD_DIR`):
  ```bash
  export PYTHONPATH="$PWD/build-fly/python_packages:$PWD:$PYTHONPATH"
  export LD_LIBRARY_PATH="$PWD/build-fly/python_packages/flydsl/_mlir/_mlir_libs:$LD_LIBRARY_PATH"
  ```
  `scripts/run_tests.sh` and `scripts/run_benchmark.sh` export both themselves.
- pytest takes `tests/pytest.ini` (markers, `python_files = test_*.py`) only when every path you pass is under
  `tests/`, when run from inside `tests/`, or with `-c tests/pytest.ini`; node ids are then relative to `tests/`. A bare
  `pytest` at the repository root, or a path list that mixes `tests/` with another path, takes `pyproject.toml` and the
  markers are not registered *(field, E2)*. This was read on pytest 9.0.3; confirm with the `rootdir: …, configfile: …` line of pytest's header.

## 2. Where each category lives

| Location | Contents | GPU | Run by |
|---|---|---|---|
| `tests/mlir/{Conversion,LayoutAlgebra,Transforms}/*.mlir` | FileCheck tests of `fly-opt` passes and lowering | no; needs `build-fly/bin/fly-opt` and LLVM `FileCheck` | `run_tests.sh` only |
| `tests/language/` | language conformance, traced frontend-only | no | pytest |
| `tests/unit/` | compiler, JIT cache key, control flow, layout algebra, runtime | per file (§4) | pytest |
| `tests/system/` | end-to-end control-flow kernels | mostly | pytest |
| `tests/extension/` | `coop` reduce and scan, `random` | per file | pytest |
| `tests/kernels/test_*.py` | kernel correctness + perf harnesses; most also run as scripts | yes | pytest; `run_benchmark.sh` as scripts |
| `tests/test_common.py`, `tests/utils.py`, `tests/kernels/{benchmark_common.py,test_ref.py,utils/}` | timers, comparisons, quantization and shuffle helpers, torch MoE references | — | imported |
| `tests/python/examples/aot_example.py` | precompiles preshuffle GEMM configs with `COMPILE_ONLY=1`; `--run_kernel` launches and checks them | `--run_kernel` | script; its tests run only when the file is named explicitly, since its name does not match `test_*.py`: `run_tests.sh` tests nothing in that folder *(field, E3)* |
| `examples/*.py`, `examples/extension/*/*.py` | tutorials | yes | `run_tests.sh` step 2 |

## 3. Running

### `scripts/run_tests.sh` — the whole suite
FlyDSL's CI runs `RUN_TESTS_FULL=1 bash scripts/run_tests.sh`: (1) pytest over `tests/kernels/ tests/language/
tests/unit/ tests/system/ tests/extension/ tests/python/examples/`, with `-m "not large_shape"` unless
`RUN_TESTS_FULL=1`; (2) every example as a script, failing on a non-zero exit or `Result correct: False` /
`All passed: False`; (3) every `tests/mlir/**/*.mlir` `// RUN:` line (skipped without `FileCheck`; a missing `fly-opt`
fails it). It exports `FLYDSL_AUTOTUNE=0` and `FLYDSL_RUN_QUANT=1` and, with `HIP_VISIBLE_DEVICES` unset, picks the GPU
with the most free memory.

### pytest directly
```bash
python3 -m pytest tests/kernels/test_preshuffle_gemm.py -m "not large_shape" -k fp8
python3 -m pytest tests/language/ tests/unit/ \
  -m "l0_backend_agnostic or l1a_compile_no_target_dialect or l1b_target_dialect"
```
`pytest_sessionfinish` turns exit code 5 (nothing collected) into 0, so a `-k` or `-m` that matches nothing still
passes: check the collected count.

### One MLIR test
Build `fly-opt` (`bash scripts/build.sh`), then replay the file's own `// RUN:` lines (one per `--check-prefix`).

### One kernel test as a script
```bash
python3 tests/kernels/test_preshuffle_gemm.py --in_dtype fp8 -M 16 -N 5120 -K 8192 \
  --tile_m 16 --tile_n 128 --tile_k 256 --no_aiter_bench
```
**Parsed and silently ignored:** `--lds_stage`, `--dsrd_preload`, `--dvmem_preload`, `--use_cshuffle_epilog`,
`--flyc`; `--wfp4` ignores `--in_dtype`, `--test_graph` and `--xcd_swizzle`. Other files have their own flags: read the
file's `__main__` block.

## 4. Markers and tiers

`tests/pytest.ini` registers `l0_backend_agnostic` (no backend or runtime), `l1a_compile_no_target_dialect` (Fly and
upstream dialects only), `l1b_target_dialect` (Fly→ROCDL, no GPU; pair with `rocm_lower`), `l2_device` (needs a GPU),
`rocm_lower`, `large_shape` (deselected unless `RUN_TESTS_FULL=1`), `multi_gpu` (4 or more GPUs) and `benchmark`.
The tiers are only partly applied (28 of 35 files in `tests/kernels/`, 38 of 58 in `tests/unit/`): `-m l2_device`
misses `test_pa.py` and the GPU cases of `test_flash_attn_fwd.py`, and `-m "not l2_device"` is not CPU-only; select by
directory when it matters.

## 5. Environment variables

| Variable | Effect |
|---|---|
| `COMPILE_ONLY` | compile without launching |
| `FLYDSL_RUNTIME_CACHE_DIR`, `FLYDSL_RUNTIME_ENABLE_CACHE` | disk cache (default `~/.flydsl/cache`); `0` disables it, the in-process cache stays (`debug-flydsl-kernel.md` § What the cache key sees) |
| `FLYDSL_AUTOTUNE`, `FLYDSL_AUTOTUNE_CACHE_DIR` | `1` forces the `flydsl.autotune` search; its results dir |
| `FLYDSL_RUN_QUANT` | `1` enables `tests/kernels/test_quant.py`, which skips otherwise |
| `ROCDSL_SOFTMAX_SHAPES`, `ROCDSL_LAYERNORM_SHAPES`, `ROCDSL_RMSNORM_SHAPES` | override those tests' shapes, `"M,N,dtype;M,N,dtype"` |

## 6. Adding a test

- Place it by what it depends on: a pass → `tests/mlir/`; language semantics → `tests/language/`; compiler or runtime
  → `tests/unit/`; a kernel → `tests/kernels/`. Name it `test_*.py`, or a directory run does not collect it.
- Mark the tier at module level, as the in-tree kernel tests do:
  ```python
  pytestmark = [pytest.mark.l2_device, pytest.mark.rocm_lower]

  if not torch.cuda.is_available():
      pytest.skip("CUDA/ROCm not available. Skipping GPU tests.", allow_module_level=True)
  ```
- Skip arch-specific cases on `flydsl.runtime.device.get_rocm_arch()`; mark slow shapes `large_shape`.
- A kernel test follows `tests/kernels/test_vec_add.py`: a `@flyc.kernel`, a `@flyc.jit` launcher taking
  `stream: fx.Stream = fx.Stream(None)`, a torch reference, `checkAllclose`/`verify_output` and `run_perftest`, and a
  `__main__` CLI. Writing the kernel itself: `guides.md` § flydsl-kernel-authoring.
- A test without a GPU traces frontend-only: under `tests/language/` an autouse fixture sets `COMPILE_ONLY=1`, a
  non-gfx950 `ARCH` and no cache, and `lang_utils.source_ir(body)` returns the pre-lowering MLIR:
  ```python
  from lang_utils import source_ir

  def test_store_is_emitted():
      def body():
          ...  # DSL code under test
      assert "fly.ptr.store" in source_ir(body)
  ```
- FileCheck expected-error tests wrap the tool: `// RUN: { %fly-opt --split-input-file %s 2>&1 || true; } | FileCheck %s`.
- `run_benchmark.sh` does not discover tests: a new row needs a shape list and a loop in the script, and a script that
  prints a line its parser reads (§7).

## 7. How FlyDSL measures

**`run_perftest(fn, *args, num_iters=20, num_warmup=3, testGraph=False, num_rotate_args=0)`**
(`tests/test_common.py`) returns `(last output, mean µs per iteration)`: the summed device time of every kernel the
callable launches, under `torch.profiler`, the first iteration dropped. With `num_rotate_args=0` it deep-copies every
tensor argument up to `num_iters` times, so GEMM-sized inputs read cold-cache time. `testGraph=True` times one graph of
the `num_iters` calls instead.

**Correctness helpers.** `checkAllclose(a, b, rtol=1e-2, atol=1e-2, tol_err_ratio=0.05)` returns the fraction of
elements outside `torch.isclose` (`tol_err_ratio` only picks the log message) *(field, E5)*.
`verify_output(c_out, c_ref, atol=1e-2, rtol=1e-2, logits_diff_threshold=2e-3)` passes when under 5% of the elements
mismatch **or** when 1 − 2Σxy / Σ(x² + y²) ≤ 2e-3, so a few wrong tiles pass it: 16 garbage 16×16 tiles of 512 (3.1%
of the output) passed *(field, E5)*. What to check instead: `../gemm/correctness.md`. `tests/utils.py`:
`pertoken_quant(x, quant_dtype=...)` returns `(q, per_row_fp32_scale)`; `shuffle_weight(w, layout=(16, 16))` is the B
preshuffle the preshuffle GEMMs expect.

**`scripts/run_benchmark.sh`** (`--only softmax,layernorm`, `--list`) runs each shape's test file as a script, timed
with `run_perftest`. GEMM rows take
the **last** `Throughput: … TFLOPS, BW: … TB/s` line of the log, softmax and norm rows the **first** `Bandwidth: …
GB/s`. Shape lists sit at the top of the script; only `HGEMM_SHAPES`, `FLASH_ATTN_FUNC_SHAPES`, `MLA_DECODE_SHAPES`,
`GEMM_USE_ASYNC_COPY` and `GEMM_WAVES_PER_EU` come from the environment.

## 8. IR dumps

`bash scripts/dumpir.sh python3 <script.py> [args]` runs the command with `FLYDSL_DUMP_IR=1` and `FLYDSL_DUMP_DIR`
defaulting to `/tmp/flydsl_dump_ir`. Each kernel name gets one subdirectory (`00_origin.mlir`, one `NN_<pass>.mlir`
per pipeline fragment, `NN_llvm_ir.ll`, `NN_final_isa.s`) *(field, E4)*. Specializations of one kernel share it and
overwrite each other *(field, E4)*: to dump one, run only that shape or give each run its own `FLYDSL_DUMP_DIR`. How to
read them: `../gemm/mainloop.md` §10. The dump slows the compiling first call 1.6-2.1x but not the kernel
*(field, E4)*: do not take first-call times with it on.

## Related
`../gemm/measurement.md` · `../gemm/correctness.md` · `debug-flydsl-kernel.md`
· `../profile.md` § bisect-perf-regression (an upstream test as the probe of a FlyDSL bisect)

## Unverified records

Read once from files not in this book; check before relying on them.

- §7: `test_fp4_gemm_4wave.py`'s `--vs-aiter` mode is its A/B harness (5 rotated input sets, 500 warmup calls, 3
  pairs of 500 iterations, best of each side); its `__main__` ignores every other flag and always runs 8192³ then
  16384³, so both `gemm_fp4` rows of `run_benchmark.sh` report the 16384³ result.
- §7, `tests/kernels/benchmark_common.py`: `bench_gpu_us_torch` times warm back-to-back calls in one event pair;
  `bench_kernel_us(..., flush_l2=True)` times per-call events after an L2 flush, IQR filter, median.
- §7: FlyDSL's CI compares benchmark runs with `scripts/compare_benchmark.py`, which always exits 0: a slowdown alone
  does not fail FlyDSL's CI.

## Evidence

- E1 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, against a rebuild of run_perftest's two paths (20 eager calls over 20 rotated argument copies, no flush; profiler path: summed device time per call; events path: one event pair around the 20 calls), run again on a second GPU] aiter time over the FlyDSL callable's time, flushed timer / profiler path / events path: K=7168 M=1 1.386 / 1.356 / 1.290, M=32 0.906 / 0.893 / 1.260, M=256 0.761 / 0.778 / 1.986, M=2048 1.002 / 1.008 / 1.033; K=1024 M=1 1.007 / 1.016 / 1.411, M=256 1.004 / 1.019 / 1.418 (ratios over all GPUs; under 1.02 no difference); the FlyDSL callable's own time, flushed / events path, at the same places: 4.45 / 34.12, 7.39 / 34.86, 16.07 / 22.10, 39.76 / 42.60, 4.88 / 17.26, 6.43 / 17.04 µs (first GPU); flushed time over profiler-path time of the same call 0.977, 0.967, 0.997, 0.974, 0.952, 0.976; control 1.000; `import tests.test_common` fails with the flydsl 0.5.0 wheel and no checkout, 3 of 3 runs (bf16 GEMM, N=1024: a callable of FlyDSL kernels, which hands M outside 1-128 to `torch.matmul`, against aiter's bf16 GEMM on its untuned path) check: checks/flydsl__flydsl_repo_tests__00_route_here_when/check_1.py
- E2 [2026-11, gfx950 (MI355X), pytest 9.0.3, N=3, config file, rootdir and registered markers read from pytest's header with plugin autoload off, run again on a second GPU] `tests/pytest.ini` is the config, rootdir `tests/`, for a file, a node id, the directory, an absolute path or two files under `tests/`, for `-c tests/pytest.ini`, for a bare run with cwd `tests/`, and with `--rootdir=.` (rootdir the root); `pyproject.toml` for a bare run or `pytest .` at the root and for a `tests/` file passed with a `scripts/` file, both with and without a pytest table in it (a tree of FlyDSL's layout: root `pyproject.toml`, `tests/pytest.ini` with markers, `python_files` and `addopts`) check: checks/flydsl__flydsl_repo_tests__01_1_environment/check_1.py
- E3 [2026-11, gfx950 (MI355X), pytest 9.0.3, N=3, tests collected, run again on a second GPU] 0 tests collected from `aot_example.py` with the directories `run_tests.sh` step 1 passes (with and without `-m "not large_shape"`), with `tests/` and with `tests/python/examples/`; 1 when the file, its node id `::test_aot_compile`, or the file with `-m "not large_shape"` is named (a tree of FlyDSL's layout, `python_files = test_*.py`) check: checks/flydsl__flydsl_repo_tests__02_2_where_each_category_lives/check_1.py
- E4 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed for kernel time, host clock around the first call for compile time, each arm compiled from its own module and cache directory, run again on a second GPU] with `FLYDSL_DUMP_IR=1`: 21 `NN_<stage>.mlir` files per kernel subdirectory, 2 subdirectories for 4 specializations; first-call host time dump off / on M=1 83 / 135 ms, M=8 106 / 191, M=64 120 / 241, M=128 143 / 301; kernel time dump on over dump off 1.000, 1.001, 1.000, 1.000 (4.43, 5.79, 8.56, 11.46 µs on the first GPU), control 1.000, all no difference (bf16 GEMM N=1024, K=7168: GEMV at M=1, split-K at M=8, 64, 128) check: checks/flydsl__flydsl_repo_tests__12_8_ir_dumps/check_1.py
- E5 [2026-11, gfx950 (MI355X), aiter 0.1.30, N=3, value of the helper's result, run again on a second GPU] `checkAllclose` with 3% of elements off returned 0.03 at `tol_err_ratio` 0.01, 0.05 and 0.5, and 0 with all close; `verify_output`'s acceptance rule (under 5% mismatch, or 1 − 2Σxy / Σ(x² + y²) ≤ 2e-3) passes 1, 4 and 16 garbage 16×16 tiles of 512 and fails 64 (aiter's `checkAllclose`; aiter's bf16 GEMM output N=1024, K=7168, M=128) check: checks/flydsl__flydsl_repo_tests__11_7_how_flydsl_measures/check_2.py
