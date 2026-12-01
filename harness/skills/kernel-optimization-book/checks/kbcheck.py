"""kbcheck: what a test case of the kernel optimization book runs on.

A test case measures a statement of the book on one GPU with AKLR's own ruler: the op's timing inputs as AKLR's
validate makes them, the op's baseline as AKLR calls it, the time of a call in a CUDA graph with its cache flushes
taken out. Nothing here judges a statement; a check file does, from the readings.

    import kbcheck as kb
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 896, "k": 7168}, workloads=[{"m": 1}, {"m": 64}]))
    kernel = kb.load_impl("/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json")
    for case in task.cases:
        print(case, kb.accuracy(task, kernel.run, case))
        times = kb.time_kernels(task, case, {"delivered": kernel.run}, baseline=True)   # paired rounds, microseconds
        print(kb.point(case, times["delivered"], times["baseline"], labels=("delivered", "baseline")))

    python3 /exp/kbcheck.py run /exp/checks/<order>/check_1.py --runs 3     # fresh processes, results as JSON

    python3 /exp/kbcheck.py verdict /exp/checks/<order>/check_1.py           # the runs' readings merged, per place
    python3 /exp/kbcheck.py hold -- python -m aklr validate <schema.json>    # any other measurement, card held
    python3 /exp/kbcheck.py freeze <check.py> --also <replica records>       # what the check shows, written beside it
    python3 /exp/kbcheck.py regress <check.py>                               # run it again: PASS, or what flipped

Nothing else of ours runs on the card during a reading. Two things use an idle GPU in the background: a worker
that measures delivered kernels (it stops between two measurements while a check holds the card: ``take_gpu``) and
a pad that keeps the GPU busy while everything else compiles or thinks (it stops for every timed reading:
``quiet``). Both are taken care of inside ``time_fn``. Times are microseconds.
"""

from __future__ import annotations

import argparse
import atexit
import contextlib
import gc
import hashlib
import importlib
import importlib.util
import json
import math
import os
import random
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

Q = Path(os.environ.get("KBCHECK_Q", "/exp/q"))
RESULTS = Path(os.environ.get("KBCHECK_RESULTS", "/exp/results"))
AKLR_ROOT = Path(os.environ.get("KBCHECK_AKLR", "/exp/aklr"))
# Definition files a test case was measured on and the library has since replaced or withdrawn, kept under their
# own directory and file name: a path that no longer exists in the checkout is looked up here.
DELIVERED = Path(__file__).resolve().parent / "delivered"
# A gap under 2% names no winner. Measured: of the winners two GPUs agreed on, a re-run on a third environment
# kept 81% of those with a gap of 1-2%, 97% at 2-3%, 99% at 3-10% and all above 10% (1,463 comparisons, 2026-11-26).
MIN_EFFECT = float(os.environ.get("KBCHECK_MIN_EFFECT", "0.02"))
FLIP_TOLERANCE = float(os.environ.get("KBCHECK_FLIP_TOLERANCE", "0.02"))  # see _drifted
VALUE_TOLERANCE = float(os.environ.get("KBCHECK_VALUE_TOLERANCE", "0.10"))  # see values_agree
_REGISTRY = None
_LOCK_HELD = False
_QUIET_DEPTH = 0

if not os.environ.get("KBCHECK_NO_TRACER"):
    # AKLR's kernel tracer registers with rocprofiler-sdk before the process's first kernel, or graph replays cannot
    # be attributed: importing kbcheck first is what makes a check's readings possible
    try:
        importlib.import_module("aklr.core.utils.testing")
    except ImportError:
        pass


# ---- the GPU lock -----------------------------------------------------------------------------------------------
# Files in Q (one directory per GPU):
#   BUSY.<pid>      a check holds the card: the fill worker starts no measurement
#   WORKER_RUNNING  the fill worker is inside a measurement; WORKER_ALIVE is its heartbeat
#   QUIET.<pid>     a process is taking timed readings: the pad issues no GPU work
#   PAD_ACTIVE      the pad is issuing GPU work; PAD_ALIVE is its heartbeat
#   PAD_GRANT       the pad is ahead of its share of the GPU's time (PAD_V2: a pad that grants): the fill worker
#                   starts a measurement only then; every round of readings waits for it at most 8 s.


def _fresh(path: Path, seconds: float) -> bool:
    try:
        return time.time() - path.stat().st_mtime < seconds
    except OSError:
        return False


def holders(kind: str) -> list[int]:
    """The live processes with a ``<kind>.<pid>`` file in Q; the file of a process that died is removed."""
    alive = []
    for path in Q.glob(f"{kind}.*"):
        try:
            pid = int(path.suffix[1:])
        except ValueError:
            continue
        if _running(pid):
            alive.append(pid)
        else:
            path.unlink(missing_ok=True)
    return alive


def _running(pid: int) -> bool:
    """Whether the process exists and has not exited: a zombie (exited, never reaped by its parent, as a background
    run left by a shell that is gone) still has a /proc entry and would hold its file for ever."""
    try:
        with open(f"/proc/{pid}/stat") as handle:
            return handle.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


def busy_holders() -> list[int]:
    return holders("BUSY")


def take_gpu(timeout: float = 300.0) -> None:
    """Hold the card for this process until it exits: the fill worker finishes the measurement it is in (seconds,
    a compile at most) and starts no other."""
    global _LOCK_HELD
    if _LOCK_HELD or os.environ.get("KBCHECK_IS_WORKER"):
        return
    Q.mkdir(parents=True, exist_ok=True)
    mine = Q / f"BUSY.{os.getpid()}"
    mine.write_text(" ".join(sys.argv)[:200])
    atexit.register(lambda: mine.unlink(missing_ok=True))
    time.sleep(0.1)  # a worker that looked before the file existed has put its own up by now
    deadline = time.time() + timeout
    while _fresh(Q / "WORKER_ALIVE", 60) and (Q / "WORKER_RUNNING").exists() and time.time() < deadline:
        time.sleep(0.25)
    _LOCK_HELD = True


@contextlib.contextmanager
def card():
    """The card for one measurement. A check takes it for the rest of its process (``take_gpu``). The background
    worker (KBCHECK_IS_WORKER) takes it for this block only, once no check holds it, and says so while inside."""
    if not os.environ.get("KBCHECK_IS_WORKER"):
        take_gpu()
        yield
        return
    Q.mkdir(parents=True, exist_ok=True)
    running, alive = Q / "WORKER_RUNNING", Q / "WORKER_ALIVE"
    while True:
        alive.touch()
        # the pad keeps the GPU busy a set share of the time and grants the rest (PAD_GRANT): the worker measures
        # only while the pad is ahead of its share
        if (Q / "PAD_V2").exists() and _fresh(Q / "PAD_ALIVE", 10) and not (Q / "PAD_GRANT").exists():
            time.sleep(0.5)
            continue
        running.touch()  # up before looking, so a check that arrives after the look waits for us
        if not (busy_holders() or (Q / "STOP_FILL").exists()):
            break
        running.unlink(missing_ok=True)
        time.sleep(0.5)
    try:
        yield
    finally:
        alive.touch()
        running.unlink(missing_ok=True)


@contextlib.contextmanager
def quiet(timeout: float = 30.0):
    """Nothing but the caller's work on the card inside the block: the pad stops issuing GPU work and its last
    burst has finished before the block starts."""
    global _QUIET_DEPTH
    Q.mkdir(parents=True, exist_ok=True)
    mine = Q / f"QUIET.{os.getpid()}"
    _QUIET_DEPTH += 1
    try:
        if _QUIET_DEPTH == 1:
            # A reading hardly registers as GPU use, and the machine must show 60%: the pad holds a share of the
            # GPU's time and grants the rest (PAD_GRANT). A block of readings waits for the grant, but never
            # longer than KBCHECK_GRANT_WAIT seconds (8): time_arms takes one block a round, so the pad gets its
            # turns between rounds and a long measurement cannot starve the GPU of use.
            wait_until = time.time() + float(os.environ.get("KBCHECK_GRANT_WAIT", "8"))
            while (
                (Q / "PAD_V2").exists()
                and _fresh(Q / "PAD_ALIVE", 10)
                and not (Q / "PAD_GRANT").exists()
                and time.time() < wait_until
            ):
                time.sleep(0.05)
            mine.touch()
            time.sleep(0.05)  # a pad that looked before the file existed has put PAD_ACTIVE up by now
            deadline = time.time() + timeout
            while (Q / "PAD_ACTIVE").exists() and _fresh(Q / "PAD_ALIVE", 10) and time.time() < deadline:
                time.sleep(0.01)
        yield
    finally:
        _QUIET_DEPTH -= 1
        if _QUIET_DEPTH == 0:
            mine.unlink(missing_ok=True)
            broken = Q / f"BROKEN.{os.getpid()}"
            if broken.exists():
                # the pad waits for a quiet block only so long (kbpad.QUIET_MAX): it resumed inside this one
                broken.unlink(missing_ok=True)
                if sys.exc_info()[0] is None:
                    raise RuntimeError(
                        "this quiet block lasted so long that the pad resumed inside it: its "
                        "readings are not clean. Take one block per round of readings, as "
                        "kb.time_arms does; for a long command use `kbcheck.py hold -- <command>`"
                    )


# ---- AKLR's task: schema, inputs, baseline, clock ------------------------------------------------------------------


def registry():
    global _REGISTRY
    if _REGISTRY is None:
        from aklr.core.contract.registry import ContractRegistry

        _REGISTRY = ContractRegistry.default()
    return _REGISTRY


def case_id(axes: dict) -> str:
    return ",".join(f"{name}={value}" for name, value in axes.items())


def delivered(json_path) -> Path:
    """The definition file at this path, or the copy kept in ``delivered/`` when the checkout no longer holds it."""
    path = Path(json_path)
    kept = DELIVERED / path.parent.name / path.name
    return kept if not path.exists() and kept.exists() else path


def schema_text(
    template,
    *,
    axes: dict | None = None,
    attrs: dict | None = None,
    workloads: list[dict],
    language: str = "flydsl",
) -> str:
    """A kernel-less schema of the template's contract at other constant axes, attributes and workloads, in AKLR's
    canonical text. ``template`` is a schema file of the same op (any definition under aklr/**/impls) or its JSON."""
    raw = (
        json.loads(json.dumps(template))
        if isinstance(template, dict)
        else json.loads(delivered(template).read_text())
    )
    for name, value in (axes or {}).items():
        if raw["axes"][name].get("type") != "const":
            raise ValueError(f"{name} is not a constant axis of the template: put it in the workloads")
        raw["axes"][name]["value"] = value
    for name, value in (attrs or {}).items():
        raw["attrs"][name] = value
    raw["workloads"] = [{"axes": dict(w)} for w in workloads]
    raw["kernel"] = {
        "language": language,
        "targets": raw["kernel"]["targets"],
        "entry_point": "kernel.py::run",
        "sources": [],
    }
    contract = registry().for_schema_json(raw)
    point = contract.point_from_json(raw, raw["workloads"][0]["axes"])
    return contract.narrow(point, workloads=raw["workloads"], kernel=raw["kernel"]).schema_text()


class Clock:
    """An op's timer, its baseline's ``profile``: one call's kernel time in a CUDA graph, in milliseconds, the cache
    flushed before each call and the flush taken out. A reading that fails while the call itself did not raise is
    the tracer's fault and is read once more, as AKLR's bench does."""

    def __init__(self, profile) -> None:
        self.profile = profile

    def graph_reading(self, call) -> float:
        raised = []

        def guarded():
            try:
                return call()
            except BaseException as error:
                raised.append(error)
                raise

        try:
            return self.profile(guarded)
        except Exception:
            if raised:
                raise
        return self.profile(call)


class Task:
    """One schema's workloads as AKLR's bench sees them."""

    def __init__(self, text: str, device: str = "cuda") -> None:
        from aklr.core.validation.validators.bench._measure._contract_workload import ContractWorkload

        self.text = text
        self.device = device
        self._file = Path(tempfile.mkdtemp(prefix="kbtask_")) / "schema.json"
        self._file.write_text(text)
        self.schema = registry().parse_schema(text.encode(), str(self._file))
        self.contract = registry().get(self.schema.contract_id)
        self.requests = {
            case_id(w.axes): ContractWorkload.of(self.schema, dict(w.axes)) for w in self.schema.workloads
        }
        self._clock = None

    @classmethod
    def of_file(cls, path, device: str = "cuda") -> "Task":
        return cls(Path(path).read_text(), device)

    @property
    def cases(self) -> list[str]:
        return list(self.requests)

    @property
    def name(self) -> str:
        return self.schema.name

    def clock(self):
        if self._clock is None:
            self.contract.baseline.setup()
            self._clock = Clock(self.contract.baseline.profile)
        return self._clock

    def api_call(self, case: str) -> dict:
        """The op's call on the inputs AKLR's bench draws for the first trial of ``case``, as the baseline takes it;
        new tensors each time."""
        request = self.requests[case]
        return request.assemble_call(request.draw("trial 0", self.device), self.device)

    def kernel_call(self, case: str) -> dict:
        """The same call as AKLR's builder hands it to a kernel's ``run``: the schema's call keys, the outputs the
        dispatch would allocate allocated here."""
        import torch

        from aklr.core.contract import semantics

        request = self.requests[case]
        assembled = self.api_call(case)
        call = {key: assembled[key] for key in self.schema.kernel_call_keys if key in assembled}
        for name in self.contract.allocated_outputs:
            call[name] = torch.empty(
                self.contract.storage_shape_of(name, request.point),
                dtype=semantics.torch_dtypes(request.point.dtypes[name])[0],
                device=self.device,
            )
        return call

    def output_names(self) -> list[str]:
        return list(self.schema.outputs)


# ---- kernels --------------------------------------------------------------------------------------------------------


def load_dir(path, entry: str = "kernel.py"):
    """The kernel in a folder as a module (``.run`` is its entry), imported the way AKLR's builder imports a
    FlyDSL kernel: a package over the folder (so relative imports work) under AKLR's package prefix, with AKLR's
    launch cache installed. FlyDSL 0.5 traces a @flyc.jit function again on every call; AKLR's cache launches the
    CompiledFunction of the first call instead, which is how a delivered kernel is served and reads about 0.6 us
    more than FlyDSL's own path on this ruler. A variant is measured on the path it would be served on."""
    path = Path(path).resolve()
    try:
        from aklr.core.jit import flydsl_cache

        flydsl_cache.install()
    except ImportError:
        pass
    package_name = "_aklr_flydsl_kb" + hashlib.sha1(f"{path}{time.time_ns()}".encode()).hexdigest()[:12]
    package = types.ModuleType(package_name)
    package.__path__ = [str(path)]
    sys.modules[package_name] = package
    return importlib.import_module(f"{package_name}.{Path(entry).stem}")


def impl_sources(json_path) -> dict[str, str]:
    kernel = json.loads(delivered(json_path).read_text())["kernel"]
    return {source["path"]: source["content"] for source in kernel["sources"]}


def unpack_impl(json_path, folder=None) -> Path:
    """Write a delivered definition's kernel sources into a folder (a new temporary one by default): the start of
    a variant of your own, loaded with ``load_dir``."""
    folder = Path(folder) if folder else Path(tempfile.mkdtemp(prefix="kbimpl_"))
    for name, content in impl_sources(json_path).items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(content)
    return folder


def load_impl(json_path):
    """A delivered definition's kernel as AKLR's validate and dispatch build it (its builder registry: for
    FlyDSL the kernel's own package with the launch cache installed). ``.run`` is AKLR's runnable, called with
    ``Task.kernel_call(case)``. A definition whose ``kernel.requires`` this stack does not meet is refused: AKLR
    skips it in validate and never serves it."""
    from aklr.core.platform.toolchain import unmet_requirement
    from aklr.core.runtime.builder import BuilderRegistry

    json_path = delivered(json_path)
    schema = registry().parse_schema(Path(json_path).read_bytes(), str(json_path))
    why = unmet_requirement(schema.kernel.requires)
    if why is not None:
        raise RuntimeError(f"{json_path}: kernel.requires is not met ({why}): AKLR skips it here")
    return types.SimpleNamespace(run=BuilderRegistry.get_instance().build(schema), schema=schema)


# ---- readings -------------------------------------------------------------------------------------------------------


def time_arms(
    task: Task, arms: dict, *, rounds: int = 16, seed: int = 0, warmup: int = 3
) -> dict[str, list[float]]:
    """AKLR's timing rounds on any arms. ``arms`` maps a label to a function of no arguments that makes one call.
    Each round reads every arm once, in an order shuffled per round, so drift falls on all of them alike; one
    reading is AKLR's graph timer (the kernel time of the call replayed in a CUDA graph for 20 ms, the cache
    flushed before each call and the flush's time taken out). One reading and one whole round are thrown away
    first. Returns {label: [microseconds, one per round]}: index i of every list is the same round, so the
    lists are paired."""
    names = list(arms)
    out: dict[str, list[float]] = {name: [] for name in names}
    if os.environ.get("KBCHECK_ROUNDS"):  # a screening re-run reads fewer rounds than the check asks for
        rounds = max(4, min(rounds, int(os.environ["KBCHECK_ROUNDS"])))
    was_enabled = gc.isenabled()
    with card():
        clock = task.clock()
        for name in names:  # a kernel's build happens here, with the pad still running
            for _ in range(max(1, warmup)):
                arms[name]()
        clock.synchronize()
        gc.disable()
        try:
            with quiet():
                clock.graph_reading(arms[names[0]])  # the profiler's warm-up, unrecorded
            for index in range(-1, rounds):
                with quiet():  # one block a round: every arm of a round reads under the same conditions
                    for name in random.Random(f"{seed}:{index}").sample(names, k=len(names)):
                        milliseconds = clock.graph_reading(arms[name])
                        if index >= 0:
                            out[name].append(milliseconds * 1000.0)
        finally:
            if was_enabled:
                gc.enable()
    return out


class Readings(list):
    """One arm's readings, with the axes of the case they were taken at (None when no single case)."""

    axes: dict | None = None


def _case_axes(case: str) -> dict:
    """The axes a case id names ("batch=8,n_pages=111670" -> {"batch": 8.0, "n_pages": 111670.0})."""
    axes = {}
    for part in str(case).split(","):
        name, sep, text = part.partition("=")
        if sep:
            try:
                axes[name.strip()] = float(text)
            except ValueError:
                axes[name.strip()] = text.strip()
    return axes


def _at_case(values: list[float], case: str) -> Readings:
    readings = Readings(values)
    readings.axes = _case_axes(case)
    return readings


def _same_case(place, *arms) -> None:
    """Refuse a place that names another value of an axis than the case its readings were taken at. A schema
    lists its workloads sorted, not in the order a check listed them: a check that pairs ``task.cases`` with
    its own list by position labels every place after the first out-of-order one wrong."""
    taken = [getattr(arm, "axes", None) for arm in arms]
    if not isinstance(place, dict) or not taken[0] or any(axes != taken[0] for axes in taken):
        return  # readings of no single case, or arms of different cases: the check says what the place is
    for name, at in taken[0].items():
        said = place.get(name)
        if (
            isinstance(at, float)
            and isinstance(said, (int, float))
            and not isinstance(said, bool)
            and float(said) != at
        ):
            raise ValueError(
                f"the place says {name}={said} but its readings were taken at {name}={at:g}: the "
                "schema sorts its workloads, so task.cases is not in the order the workloads were "
                "listed in; take each place's axes from the case string"
            )


def time_kernels(
    task: Task, case: str, kernels: dict, *, baseline: bool = False, rounds: int = 16, seed: int = 0
) -> dict[str, list[float]]:
    """``time_arms`` on kernels' ``run`` functions at one case. Every kernel gets the same tensors, inputs and
    outputs (as AKLR times a candidate beside the incumbent); with ``baseline=True`` the op's baseline is one more
    arm, 'baseline', on tensors of its own (as AKLR times it)."""
    call = task.kernel_call(case)
    arms = {label: (lambda run=run: run(**call)) for label, run in kernels.items()}
    if baseline:
        api_call, function = task.api_call(case), task.contract.baseline.baseline
        arms["baseline"] = lambda: function(**api_call)
    return {
        label: _at_case(values, case)
        for label, values in time_arms(task, arms, rounds=rounds, seed=seed).items()
    }


def time_fn(task: Task, fn, *, readings: int = 5, warmup: int = 3) -> list[float]:
    """``readings`` times of one call of ``fn`` alone, microseconds each. For a comparison use ``time_arms``."""
    return time_arms(task, {"fn": fn}, rounds=readings, warmup=warmup)["fn"]


def time_kernel(task: Task, run, case: str, **kwargs) -> list[float]:
    call = task.kernel_call(case)
    return _at_case(time_fn(task, lambda: run(**call), **kwargs), case)


def time_baseline(task: Task, case: str, **kwargs) -> list[float]:
    call = task.api_call(case)
    baseline = task.contract.baseline.baseline
    return _at_case(time_fn(task, lambda: baseline(**call), **kwargs), case)


def accuracy(task: Task, run, case: str) -> dict:
    """The kernel's outputs against the baseline's on the same timing inputs: per output, the largest absolute
    difference, the largest absolute baseline value and the SNR in dB (inf when equal). Not AKLR's verdict:
    ``python -m aklr validate`` gives that; this tells a wrong variant from a right one before it is timed."""
    import torch

    with card():
        reference = task.contract.baseline.baseline(**task.api_call(case))
        call = task.kernel_call(case)
        returned = run(**call)
        torch.cuda.synchronize()
    report = {}
    for name in task.output_names():
        expected = reference[name] if isinstance(reference, dict) or hasattr(reference, "keys") else reference
        got = call.get(name)
        if got is None and isinstance(returned, dict):
            got = returned.get(name)
        if got is None:
            report[name] = {"error": "the kernel left no such output"}
            continue
        a, b = got.double().flatten(), expected.double().flatten()
        if a.numel() != b.numel():
            report[name] = {"error": f"sizes differ: {tuple(got.shape)} against {tuple(expected.shape)}"}
            continue
        finite = torch.isfinite(a) & torch.isfinite(b)
        same_nonfinite = bool(((~torch.isfinite(a)) == (~torch.isfinite(b))).all())
        diff = a[finite] - b[finite]
        noise = float((diff * diff).sum())
        signal = float((b[finite] * b[finite]).sum())
        report[name] = {
            "max_abs_diff": float(diff.abs().max()) if diff.numel() else 0.0,
            "max_abs_ref": float(b[finite].abs().max()) if diff.numel() else 0.0,
            "snr_db": math.inf
            if noise == 0
            else 10 * math.log10(signal / noise)
            if signal > 0
            else -math.inf,
            "nonfinite_match": same_nonfinite,
        }
    return report


def summary(values: list[float]) -> dict:
    """Median, spread and count of a list of readings."""
    return {
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
        "n": len(values),
        "spread_pct": 100.0 * (max(values) - min(values)) / statistics.median(values) if values else 0.0,
    }


def ratio_lower_bound(log_ratios: list[float], *, alpha: float) -> float:
    """The one-sided Student-t lower bound of the mean ratio, from its rounds' log ratios."""
    n = len(log_ratios)
    df = n - 1
    lo, hi = 0.0, 1.0
    for _ in range(100):  # the 1 - alpha quantile of Student t with n - 1 degrees of freedom, by bisection
        x = (lo + hi) / 2
        lo, hi = (x, hi) if _beta_regularized(df / 2, 0.5, x) < 2 * alpha else (lo, x)
    t_quantile = math.sqrt(df * (1 - lo) / lo)
    half_width = t_quantile * statistics.stdev(log_ratios) / math.sqrt(n)
    return math.exp(statistics.fmean(log_ratios) - half_width)


def _beta_regularized(a: float, b: float, x: float) -> float:
    if x <= 0 or x >= 1:
        return float(x >= 1)
    if x > (a + 1) / (a + b + 2):
        return 1 - _beta_regularized(b, a, 1 - x)
    tiny = 1e-300
    c, d = 1.0, 1 / (1 - (a + b) * x / (a + 1))
    h = d
    for m in range(1, 400):
        even = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
        odd = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
        for numerator in (even, odd):
            d = 1 + numerator * d
            d = 1 / (d if abs(d) > tiny else tiny)
            c = 1 + numerator / c
            c = c if abs(c) > tiny else tiny
            h *= c * d
        if abs(c * d - 1) < 1e-15:
            break
    log_front = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    return math.exp(log_front + a * math.log(x) + b * math.log1p(-x)) * h / a


def ratio_bounds(a: list[float], b: list[float], alpha: float = 0.025) -> tuple[float, float, float]:
    """b over a from paired readings: the geometric mean of the rounds' ratios and its lower and upper bounds
    (Student t on the log ratios, each side at ``alpha``). Above 1: a is faster."""
    logs = [math.log(y / x) for x, y in zip(a, b, strict=True)]
    mean = math.exp(statistics.fmean(logs))
    if len(logs) < 2 or len(set(logs)) == 1:
        return mean, mean, mean
    return mean, ratio_lower_bound(logs, alpha=alpha), 1 / ratio_lower_bound([-x for x in logs], alpha=alpha)


def faster(a: list[float], b: list[float]) -> str:
    """'a', 'b' or 'tie'. Paired lists (the same rounds, from ``time_arms``): 'a' when the lower bound of b over
    a is above 1, 'b' when the upper bound is below 1, and only when the arms differ by MIN_EFFECT (2%) or more:
    the same kernel on another allocation of the same inputs, in another process or on another GPU reads up to a
    few percent differently, so a smaller gap does not survive a re-run. Lists of different lengths: one arm
    wins only when every reading of it is below every reading of the other."""
    if len(a) == len(b) and len(a) >= 4:
        mean, low, high = ratio_bounds(a, b)
        if abs(math.log(mean)) < math.log(1.0 + MIN_EFFECT):
            return (
                "tie"  # under the size two processes or two GPUs disagree by, whatever the bounds of one say
            )
        return "a" if low > 1 else "b" if high < 1 else "tie"
    return "a" if max(a) < min(b) else "b" if max(b) < min(a) else "tie"


def place_text(place) -> str:
    """A place as text: 'op=gemm n=896 k=7168 m=1' for a dict of axes, the text itself otherwise."""
    if isinstance(place, dict):
        return " ".join(f"{name}={value}" for name, value in place.items())
    return str(place)


def point(
    place,
    a: list[float],
    b: list[float],
    *,
    labels: tuple[str, str],
    claim: str | None = None,
    original: bool = False,
    **extra,
) -> dict:
    """One place of a comparison of two arms, for a check's ``points``. ``place`` is a dict: the op and the value
    of every axis that defines the place ({"op": "gemm", "n": 896, "k": 7168, "m": 1}; add what else defines it).
    A tool reads these to tell an author which measured places are nearest to a new shape. ``a`` and ``b`` are
    the arms' readings in microseconds from one ``time_arms`` call (paired by round), ``labels`` what each arm is
    (name the structure, not "old" and "new"), ``claim`` the
    arm the statement under test says is faster at this place ('a', 'b', 'tie', or None when it says nothing about
    this place), ``original`` whether this is the place the statement's evidence was measured at. For the
    ruler's floor at a place, pass the same arm twice under two labels and ``control=True``.
    ``gap_pct`` is how much slower b is than a (negative: b is faster)."""
    _same_case(place, a, b)
    paired = len(a) == len(b) and len(a) >= 2
    mean, low, high = ratio_bounds(a, b) if paired else (statistics.median(b) / statistics.median(a),) * 3
    return {
        "kind": "comparison",
        "place": place,
        "labels": list(labels),
        "a_us": list(a),
        "b_us": list(b),
        "a_median": statistics.median(a),
        "b_median": statistics.median(b),
        "paired": paired,
        "ratio": mean,
        "ratio_low": low,
        "ratio_high": high,
        "gap_pct": 100.0 * (mean - 1.0),
        "winner": faster(a, b),
        "claim": claim,
        "original": original,
        **extra,
    }


def value(
    place,
    measured: list[float],
    *,
    what: str,
    claimed: float | None = None,
    unit: str = "us",
    tolerance_pct: float = 10.0,
    original: bool = False,
    **extra,
) -> dict:
    """One place of a statement that gives a number (a time, a count, a limit), for a check's ``points``:
    the readings, the number the statement gives, and whether the median is within ``tolerance_pct`` of it."""
    _same_case(place, measured)
    median = statistics.median(measured)
    off = None if not claimed else 100.0 * (median - claimed) / claimed
    return {
        "kind": "value",
        "place": place,
        "what": what,
        "unit": unit,
        "measured": list(measured),
        "median": median,
        "claimed": claimed,
        "off_pct": off,
        "within": None if off is None else abs(off) <= tolerance_pct,
        "tolerance_pct": tolerance_pct,
        "original": original,
        **extra,
    }


_DERIVED = (
    "a_us",
    "b_us",
    "measured",
    "a_median",
    "b_median",
    "winner",
    "gap_pct",
    "median",
    "off_pct",
    "within",
    "kind",
    "place",
    "labels",
    "what",
    "paired",
    "ratio",
    "ratio_low",
    "ratio_high",
    "runs",
    "run_winners",
)


def merged_points(records: list[dict]) -> list[dict]:
    """The points of several runs of one check: the readings of the same place and arms put together, and for a
    comparison each run's own winner beside the pooled one. The pooled winner stands only if no run says the
    opposite: rounds of one process share its allocations, so runs are the independent repeats."""
    merged: dict[tuple, dict] = {}
    for record in records:
        for item in (record.get("result") or {}).get("points", []):
            key = (
                item.get("kind"),
                place_text(item.get("place")),
                tuple(item.get("labels", [])),
                item.get("what"),
            )
            into = merged.setdefault(
                key,
                {
                    **{k: v for k, v in item.items() if k not in _DERIVED},
                    "kind": item.get("kind"),
                    "place": item.get("place"),
                    "labels": item.get("labels"),
                    "what": item.get("what"),
                    "a_us": [],
                    "b_us": [],
                    "measured": [],
                    "run_winners": [],
                },
            )
            for name in ("a_us", "b_us", "measured"):
                into[name] += list(item.get(name, []))
            if item.get("kind") == "comparison":
                into["run_winners"].append(faster(item["a_us"], item["b_us"]))
    out = []
    for item in merged.values():
        keep = {k: v for k, v in item.items() if k not in _DERIVED}
        if item["kind"] == "comparison":
            pooled = point(item["place"], item["a_us"], item["b_us"], labels=tuple(item["labels"]), **keep)
            opposite = {"a": "b", "b": "a"}.get(pooled["winner"])
            if opposite in item["run_winners"]:
                pooled["winner"] = "tie"
            pooled["run_winners"] = item["run_winners"]
            out.append(pooled)
        elif item["kind"] == "value":
            out.append(value(item["place"], item["measured"], what=item["what"], **keep))
    return out


def verdict_lines(points: list[dict]) -> list[str]:
    """What the merged readings say, one line a place; the statement's claim beside it where it makes one."""
    lines = []
    for item in points:
        mark = (
            "control" if item.get("control") else "original place" if item.get("original") else "other place"
        )
        if item["kind"] == "comparison":
            a, b = item["labels"]
            says = {"a": f"{a} faster", "b": f"{b} faster", "tie": "no difference shown"}[item["winner"]]
            claim = item.get("claim")
            agree = (
                ""
                if claim is None
                else (
                    "  AGREES with the statement"
                    if claim == item["winner"]
                    else f"  DISAGREES (the statement says {claim})"
                )
            )
            runs = "" if not item.get("run_winners") else f" | runs: {'/'.join(item['run_winners'])}"
            lines.append(
                f"[{mark}] {place_text(item['place'])}: {a} {item['a_median']:.3f} us | "
                f"{b} {item['b_median']:.3f} us "
                f"| {b} over {a} = {item['ratio']:.4f} ({item['ratio_low']:.4f}-{item['ratio_high']:.4f}, "
                f"n={len(item['a_us'])}){runs} | {says}{agree}"
            )
        else:
            claimed = (
                ""
                if item.get("claimed") is None
                else (
                    f" | the statement gives {item['claimed']} ({item['off_pct']:+.1f}% off, "
                    f"{'within' if item['within'] else 'OUTSIDE'} {item['tolerance_pct']}%)"
                )
            )
            lines.append(
                f"[{mark}] {place_text(item['place'])}: {item['what']} = {item['median']:.4g} {item['unit']} "
                f"(n={len(item['measured'])}, {min(item['measured']):.4g}-{max(item['measured']):.4g})"
                f"{claimed}"
            )
    return lines


# ---- records --------------------------------------------------------------------------------------------------------


def stack() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    def of(package: str) -> str:
        try:
            return version(package)
        except PackageNotFoundError:
            return "absent"

    import torch

    return {
        "torch": torch.__version__,
        "flydsl": of("flydsl"),
        "aiter": of("amd-aiter"),
        "triton": of("triton"),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "host": os.uname().nodename,
        "lane": os.environ.get("KBCHECK_LANE", ""),
    }


def run_check(path: Path) -> dict:
    """Import a check file and call its ``run()``; the record carries the stack and the wall time."""
    spec = importlib.util.spec_from_file_location("kbcheck_case", path)
    module = importlib.util.module_from_spec(spec)
    started = time.time()
    record = {"check": str(path), "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started))}
    try:
        spec.loader.exec_module(module)
        record["meta"] = getattr(module, "META", {})
        record["result"] = module.run()
        record["ok"] = True
    except Exception as error:  # noqa: BLE001 - the record says what failed
        import traceback

        record["ok"] = False
        record["error"] = f"{type(error).__name__}: {error}"
        record["traceback"] = traceback.format_exc()[-3000:]
    record["seconds"] = round(time.time() - started, 1)
    record["stack"] = stack()
    return record


def _good_records(folder: Path) -> list[dict]:
    found = []
    for path in sorted(folder.glob("run*.json")):
        try:
            record = json.loads(path.read_text())
        except ValueError:
            continue
        if record.get("ok"):
            found.append(record)
    return found


def _point_key(item: dict) -> str:
    return json.dumps([item["kind"], place_text(item["place"]), item.get("labels"), item.get("what")])


def _outcome(item: dict):
    return item["winner"] if item["kind"] == "comparison" else item.get("within")


def expected_file(check: Path) -> Path:
    return check.with_name(check.stem + ".expected.json")


def freeze(check: Path, folders: list[Path], unstable: frozenset = frozenset()) -> dict:
    """What a check is expected to show from now on: per place the outcome over every recorded run in ``folders``
    (the author's runs and the re-runs on other GPUs). Written beside the check; ``regress`` compares with it.
    ``unstable`` holds the keys of the places where the author's GPU and the other disagreed even in full runs:
    they are frozen as 'unstable', which no page may state a winner for and no re-run is held to."""
    records = [record for folder in folders for record in _good_records(folder)]
    points = [item for item in merged_points(records) if not item.get("control")]
    expected = {
        "check": check.name,
        "frozen": time.strftime("%Y-%m-%d", time.gmtime()),
        "runs": len(records),
        "stack": (records[-1].get("stack") if records else None),
        "points": [
            {
                "key": _point_key(item),
                "kind": item["kind"],
                "place": item["place"],
                "labels": item.get("labels"),
                "what": item.get("what"),
                "unit": item.get("unit"),
                "outcome": "unstable" if _point_key(item) in unstable else _outcome(item),
                "ratio": item.get("ratio"),
                "ratio_low": item.get("ratio_low"),
                "ratio_high": item.get("ratio_high"),
                "median": item.get("median"),
            }
            for item in points
        ],
    }
    expected_file(check).write_text(json.dumps(expected, indent=1, default=str) + "\n")
    return expected


def _drifted(want: dict, got: dict) -> bool:
    """A comparison whose outcome changed only because its ratio moved a little across the tie line: the ratio is
    within FLIP_TOLERANCE of the frozen one and the two arms did not swap places. Two GPUs, or two processes on
    one, read the same pair up to 1-2% apart; a tie frozen at 1.002 that reads 0.987 is the same result."""
    if got["kind"] != "comparison" or not want.get("ratio") or not got.get("ratio"):
        return False
    swapped = {want["outcome"], _outcome(got)} == {"a", "b"}
    return not swapped and abs(math.log(got["ratio"] / want["ratio"])) <= FLIP_TOLERANCE


# How far two GPUs may read the same number apart, for a value no statement claims a number for: (relative,
# absolute), the larger allowance of the two. A difference of two times, or a gain near zero, moves by a large
# factor while moving by nothing: the absolute part is the timer's own spread.
VALUE_ALLOWANCE = {
    "": (0.02, 0.0),
    "count": (0.02, 0.0),
    "vgpr": (0.02, 0.0),
    "instructions": (0.02, 0.0),
    "AGPRs": (0.02, 0.0),
    "abs": (0.02, 0.0),
    "dB": (0.02, 0.5),  # read off the code, or one output's accuracy
    "us": (VALUE_TOLERANCE, 0.3),  # a time on the graph timer
    "TB/s": (VALUE_TOLERANCE, 0.0),
    "GB/s": (VALUE_TOLERANCE, 0.0),
    "TF/s": (VALUE_TOLERANCE, 0.0),
    "TFLOP/s": (VALUE_TOLERANCE, 0.0),
    "x": (VALUE_TOLERANCE, 0.0),  # a rate of the GPU, a speedup
    "%": (VALUE_TOLERANCE, 1.0),  # a share or a gain in percent: one point
}


def values_agree(unit: str | None, a: float, b: float) -> bool:
    """Whether two GPUs read the same number for a value no statement claims a number for. A unit listed in
    VALUE_ALLOWANCE is held to its allowance (two GPUs read 9 in 10 times within 5%); anything else (a count of
    rare events, a wall time, a result recorded without a unit) only to being zero or not."""
    if a is None or b is None:
        return a is b
    if math.isnan(a) or math.isnan(b) or math.isinf(a) or math.isinf(b):
        return (math.isnan(a) and math.isnan(b)) or a == b  # a NaN or an infinity is a result of its own
    if unit not in VALUE_ALLOWANCE:
        return (a == 0) == (b == 0)
    relative, absolute = VALUE_ALLOWANCE[unit]
    return abs(a - b) <= max(relative * max(abs(a), abs(b)), absolute)


def places_agree(a: dict, b: dict) -> bool:
    """Whether two readings of one place (merged points of two GPUs) show the same result: the same outcome, or a
    comparison that one reads as a tie and the other as a small win with the two ratios within FLIP_TOLERANCE; a
    value with no claimed number, by ``values_agree``."""
    if a["kind"] != "comparison":
        if a.get("within") is None and b.get("within") is None:
            return values_agree(a.get("unit"), a.get("median"), b.get("median"))
        return a.get("within") == b.get("within")
    if a["winner"] == b["winner"]:
        return True
    return {a["winner"], b["winner"]} != {"a", "b"} and abs(
        math.log(a["ratio"] / b["ratio"])
    ) <= FLIP_TOLERANCE


def compare_with_expected(expected: dict, records: list[dict]) -> list[str]:
    """The places whose outcome in ``records`` is not the expected one, one line each: FLIP, or DRIFT for a
    comparison that only moved across the tie line (see ``_drifted``); a DRIFT does not fail a re-run."""
    now = {_point_key(item): item for item in merged_points(records) if not item.get("control")}
    flips = []
    for want in expected["points"]:
        got = now.get(want["key"])
        if got is None:
            flips.append(f"MISSING {place_text(want['place'])} {want.get('labels') or want.get('what')}")
        elif want["outcome"] is None and got["kind"] == "value" and _outcome(got) is None:
            if not values_agree(want.get("unit"), want.get("median"), got.get("median")):
                flips.append(
                    f"FLIP {place_text(want['place'])} {want.get('what')}: {got.get('median'):.4g} "
                    f"{want.get('unit') or ''}, was {want.get('median'):.4g}"
                )
        elif want["outcome"] != "unstable" and _outcome(got) != want["outcome"] and _drifted(want, got):
            flips.append(
                f"DRIFT {place_text(want['place'])} {want.get('labels')}: expected {want['outcome']}, got "
                f"{_outcome(got)} (ratio {got['ratio']:.4f}, was {want['ratio']:.4f})"
            )
        elif want["outcome"] != "unstable" and _outcome(got) != want["outcome"]:
            detail = (
                f"ratio {got['ratio']:.4f} ({got['ratio_low']:.4f}-{got['ratio_high']:.4f}), was "
                f"{want['ratio']:.4f}"
                if got["kind"] == "comparison"
                else f"median {got['median']:.4g}"
            )
            flips.append(
                f"FLIP {place_text(want['place'])} {want.get('labels') or want.get('what')}: expected "
                f"{want['outcome']}, got {_outcome(got)} ({detail})"
            )
    return flips


def regress(check: Path, out: Path) -> int:
    """Run a frozen check again and compare: one process at 8 rounds first; if a place differs, three processes
    at the check's own rounds decide. 0: every place as expected, 2: a place flipped, 1: the check did not run."""
    expected = json.loads(expected_file(check).read_text())
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    for label, runs, env in (("screen", 1, {"KBCHECK_ROUNDS": "8"}), ("full", 3, {})):
        folder = out / "regress" / f"{stamp}_{label}"
        folder.mkdir(parents=True, exist_ok=True)
        for index in range(1, runs + 1):
            subprocess.run(
                [sys.executable, __file__, "run", str(check), "--out", str(folder)],
                env=dict(os.environ, KBCHECK_CHILD=str(index), **env),
                check=False,
                stdout=subprocess.DEVNULL,
            )
        records = _good_records(folder)
        if not records and label == "screen":
            continue  # a check that needs its own number of rounds cannot be screened: its full runs decide
        if not records:
            print(f"ERROR {check}: no run succeeded ({label})")
            return 1
        found = compare_with_expected(expected, records)
        flips = [line for line in found if not line.startswith("DRIFT ")]
        (folder / "regress.json").write_text(
            json.dumps(
                {
                    "check": str(check),
                    "stage": label,
                    "flips": flips,
                    "drifts": [line for line in found if line not in flips],
                    "stack": stack(),
                },
                indent=1,
            )
            + "\n"
        )
        if not flips:
            drifts = len(found) - len(flips)
            print(
                f"PASS {check}: {len(expected['points'])} places as expected ({label})"
                + (
                    f"; {drifts} moved across the tie line by less than {100 * FLIP_TOLERANCE:g}%"
                    if drifts
                    else ""
                )
            )
            print("\n".join(found))
            return 0
    print(f"FLIP {check}: {len(flips)} of {len(expected['points'])} places")
    print("\n".join(found))
    return 2


def main() -> int:
    parser = argparse.ArgumentParser(description="run a check of the book on this GPU")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run a check file; with --runs N, in N fresh processes")
    run.add_argument("check", type=Path)
    run.add_argument("--runs", type=int, default=1)
    run.add_argument(
        "--out", type=Path, default=None, help="where the records go (default: results/<check path>)"
    )
    hold = sub.add_parser(
        "hold", help="run a command with the card to itself: no pad, no background measurement"
    )
    hold.add_argument("argv", nargs=argparse.REMAINDER, help="-- command and its arguments")
    frz = sub.add_parser("freeze", help="write what a check is expected to show, from its recorded runs")
    frz.add_argument("check", type=Path)
    frz.add_argument("--out", type=Path, default=None)
    frz.add_argument(
        "--also", type=Path, nargs="*", default=[], help="more record folders (re-runs on other GPUs)"
    )
    reg = sub.add_parser("regress", help="run a frozen check again and say whether any place changed")
    reg.add_argument("check", type=Path)
    reg.add_argument("--out", type=Path, default=None)
    verdict = sub.add_parser("verdict", help="merge the recorded runs of a check and print each place")
    verdict.add_argument("check", type=Path)
    verdict.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.command == "hold":
        # for a measurement that is not kbcheck's own (python -m aklr validate, a profiler): the pad and the fill
        # worker stay off the card for as long as the command runs
        command = args.argv[1:] if args.argv[:1] == ["--"] else args.argv
        take_gpu()
        with quiet():
            # a hold is meant to last: keep the quiet file fresh, so the pad does not take it for a stuck block
            def beat() -> None:
                while True:
                    time.sleep(60)
                    (Q / f"QUIET.{os.getpid()}").touch()

            threading.Thread(target=beat, daemon=True).start()
            return subprocess.run(command, check=False).returncode
    check = args.check.resolve()
    out = args.out or RESULTS / "runs" / "__".join(check.with_suffix("").parts[-2:])
    if args.command == "freeze":
        expected = freeze(check, [out, *args.also])
        print(f"{expected_file(check)}: {len(expected['points'])} places from {expected['runs']} runs")
        return 0 if expected["runs"] else 1
    if args.command == "regress":
        return regress(check, out)
    if args.command == "verdict":
        records = [json.loads(path.read_text()) for path in sorted(out.glob("run*.json"))]
        good = [record for record in records if record.get("ok")]
        print(f"{check}: {len(good)} good runs of {len(records)} recorded in {out}")
        points = merged_points(good)
        for line in verdict_lines(points):
            print(line)
        (out / "merged.json").write_text(
            json.dumps({"check": str(check), "runs": len(good), "points": points}, indent=1, default=str)
            + "\n"
        )
        return 0 if good else 1
    out.mkdir(parents=True, exist_ok=True)
    if args.runs <= 1 or os.environ.get("KBCHECK_CHILD"):
        record = run_check(check)
        index = os.environ.get("KBCHECK_CHILD", "1")
        (out / f"run{index}.json").write_text(json.dumps(record, indent=1, default=str) + "\n")
        print(json.dumps({k: record[k] for k in ("ok", "seconds") if k in record}), flush=True)
        if record["ok"]:
            print(json.dumps(record["result"], indent=1, default=str)[:6000])
        else:
            print(record["error"], "\n", record["traceback"][-1500:])
        return 0 if record["ok"] else 1
    if not os.environ.get("KBCHECK_IS_WORKER"):
        take_gpu()  # held across the runs; each run's process takes it too
    status = 0
    for index in range(1, args.runs + 1):
        env = dict(os.environ, KBCHECK_CHILD=str(index))
        completed = subprocess.run([sys.executable, __file__, "run", str(check), "--out", str(out)], env=env)
        status = status or completed.returncode
    print(f"records: {out}")
    return status


if __name__ == "__main__":
    sys.exit(main())
