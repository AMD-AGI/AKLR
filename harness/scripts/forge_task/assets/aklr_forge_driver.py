# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""KernelForge driver for one AKLR schema. Correctness is what ``python -m aklr validate`` returns for the kernel's
sources (``kernel.py`` and the modules it imports relatively) published as the schema's kernel; timing is AKLR's own
graph timer on the inputs of validate's first trial, the candidate alone. ``forge_task.workspace`` fills the placeholders below.
"""

from __future__ import annotations

import argparse
import ast
import faulthandler
import functools
import hashlib
import importlib
import importlib.util
import json
import os
import signal
import statistics
import subprocess
import sys
import tempfile
import types
from pathlib import Path

AKLR_ROOT = Path("@AKLR_ROOT@")
SCHEMA_JSON = Path("@SCHEMA_JSON@")
OP_DIR = "@OP_DIR@"
LANGUAGE = "@LANGUAGE@"
# One validate run per kernel serves correctness and the baseline anchor: it also times the baseline, which takes
# longer than KernelForge allows a single benchmark, so the bench mode times the candidate alone.
VALIDATE_DIR = Path("@VALIDATE_DIR@")
SCORED_CASES = frozenset(json.loads("@SCORED_CASES@"))
WORKSPACE = Path(__file__).resolve().parent
KERNEL = WORKSPACE / "kernel.py"
# The package the candidate's sources are imported into, a package made in memory, after the prefix AKLR's builder
# gives a kernel of the language.
CANDIDATE_PACKAGE = "forge_candidate"

# Findings that mean a workload's output cannot be trusted; not_faster and regressed only grade speed.
INCORRECT_CODES = frozenset(
    {
        "schema_invalid",
        "source_rejected",
        "build_failed",
        "task_crashed",
        "task_timeout",
        "candidate_raised",
        "wrong_outputs",
        "numeric_mismatch",
    }
)
# A workload's verdicts that mean AKLR checked nothing on it.
UNCHECKED_CODES = frozenset({"platform_fault", "baseline_unbound"})
# The libraries AKLR has a kernel name in ``kernel.requires`` when it imports them.
LIBRARIES = frozenset({"aiter", "mori"})
NOT_COMPARED = "not_compared"
NOT_AUDITED = "not_audited"


def _aklr():
    sys.path.insert(0, str(AKLR_ROOT))
    from aklr.core.contract.locate import schema_relative_path, schema_uuid
    from aklr.core.contract.op import OpContract
    from aklr.core.contract.registry import ContractRegistry

    return ContractRegistry.default(), OpContract, schema_relative_path, schema_uuid


def _relative_imports(source: str) -> list[str]:
    """The file names ``source`` imports from its own package: ``x.py`` for ``from .x import y`` and for each ``x``
    of ``from . import x``. A source that does not parse imports nothing; validate reports the error.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 1:
            modules = [node.module] if node.module else [alias.name for alias in node.names]
            names += [f"{module}.py" for module in modules]
    return names


def kernel_sources() -> dict[str, str]:
    """The kernel's files by name, ascending as AKLR orders them: ``kernel.py`` and every module it imports
    relatively, transitively. A name no file carries (``from . import f`` of a function) is none, nor is a file
    ``kernel.py`` does not reach, such as an agent's probe, nor the driver."""
    sources = {}
    pending = [KERNEL.name]
    while pending:
        name = pending.pop()
        path = WORKSPACE / name
        if name in sources or path == Path(__file__).resolve() or not path.is_file():
            continue
        sources[name] = path.read_text(encoding="utf-8")
        pending += _relative_imports(sources[name])
    return dict(sorted(sources.items()))


def _imported_libraries(source: str) -> set[str]:
    """The ``LIBRARIES`` that ``source`` imports, anywhere in it. A source that does not parse imports none."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    modules = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            modules.append(node.module)
    return LIBRARIES.intersection(module.partition(".")[0] for module in modules)


def _requires(kernel: dict) -> dict[str, str]:
    """``kernel.requires`` with the installed version as the lower bound of the kernel's language and of each library
    its sources import, where the schema pins none: ``export check`` rejects a kernel that leaves one out."""
    from packaging.version import Version

    from aklr.core.platform.toolchain import toolchain_version

    requires = dict(kernel.get("requires", {}))
    imported = {library for source in kernel_sources().values() for library in _imported_libraries(source)}
    for name in (LANGUAGE, *sorted(imported)):
        if name not in requires and (version := toolchain_version(name)) is not None:
            requires[name] = f">={Version(version).base_version}"
    return requires


def _candidate_text() -> tuple[str, str]:
    """The schema text AKLR expects for this kernel, and the file name AKLR derives from it."""
    registry, op_contract, _, schema_uuid = _aklr()
    raw = json.loads(SCHEMA_JSON.read_text(encoding="utf-8"))
    raw["kernel"]["language"] = LANGUAGE
    raw["kernel"]["requires"] = _requires(raw["kernel"])
    raw["kernel"]["sources"] = [
        {"path": name, "content": content} for name, content in kernel_sources().items()
    ]
    contract = registry.for_schema_json(raw)
    point = contract.point_from_json(raw, raw["workloads"][0]["axes"])
    text = contract.narrow(point, workloads=raw["workloads"], kernel=raw["kernel"]).schema_text()
    return text, schema_uuid(raw["name"], op_contract.authored_parts(json.loads(text)))


def _publish() -> Path:
    """Write the candidate where AKLR keeps kernels; return its path relative to the checkout."""
    _, _, schema_relative_path, _ = _aklr()
    text, uuid = _candidate_text()
    raw = json.loads(text)
    base = Path(OP_DIR) if "/" in OP_DIR else Path("aklr/plugins/aiter/provider", OP_DIR)
    path = base / schema_relative_path(raw["name"], LANGUAGE, uuid)
    (AKLR_ROOT / path).parent.mkdir(parents=True, exist_ok=True)
    (AKLR_ROOT / path).write_text(text, encoding="utf-8")
    return path


def _platform_failed(report: dict) -> bool:
    return any(f["code"] == "platform_fault" for v in report["validators"] for f in v.get("findings", []))


@functools.cache
def _schema_ranks() -> int:
    registry, *_ = _aklr()
    from aklr.core.validation import OpBench

    schema = registry.parse_schema(SCHEMA_JSON.read_bytes(), str(SCHEMA_JSON))
    return OpBench.for_op(schema.op_type).ranks(schema)


def _kernel_digest() -> str:
    sources = sorted(kernel_sources().items())
    return hashlib.sha256(json.dumps(sources).encode()).hexdigest()[:16]


def _report(*, fresh: bool = False) -> dict:
    """AKLR's validation report for the current kernel, running validate once per kernel and once more when the
    platform failed the run: a tracer fault aborts every workload, and it is the platform's, not the kernel's.
    With ``fresh`` each call gets its own report directory, so benchmark observations measure again."""
    digest = _kernel_digest()
    if fresh:
        VALIDATE_DIR.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix=f"{digest}-bench-", dir=VALIDATE_DIR))
    else:
        out = VALIDATE_DIR / digest
    report = _validate(out)
    if _platform_failed(report):
        report = _validate(out.parent / f"{out.name}-rerun")
    return report


def _validate(out: Path, *, validators: str = "audit,bench", extra_args: tuple[str, ...] = ()) -> dict:
    report = out / "report.json"
    if report.is_file():
        return json.loads(report.read_text(encoding="utf-8"))
    ranks = _schema_ranks()
    # A driver killed while validate ran left its candidate in the checkout; the marker names it.
    marker = VALIDATE_DIR / "published_candidate"
    if marker.is_file():
        (AKLR_ROOT / marker.read_text(encoding="utf-8").strip()).unlink(missing_ok=True)
    path = _publish()
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(str(path), encoding="utf-8")
    # `python -m` run from the checkout's root imports that checkout's aklr.
    command = [
        sys.executable,
        "-m",
        "aklr",
        "validate",
        "--validators",
        validators,
        "--devices",
        "0" if ranks == 1 else f"0-{ranks - 1}",
        "--out",
        str(out),
        *extra_args,
    ]
    try:
        completed = subprocess.run(
            [*command, str(path)],
            cwd=AKLR_ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
    finally:
        # Another kernel's file left in the checkout would be served beside the next one.
        (AKLR_ROOT / path).unlink(missing_ok=True)
        marker.unlink(missing_ok=True)
    if not report.is_file():
        sys.stderr.write(completed.stdout[-3000:] + completed.stderr[-3000:])
        raise SystemExit(f"aklr validate wrote no report (exit {completed.returncode})")
    return json.loads(report.read_text(encoding="utf-8"))


def _validator(report: dict, name: str) -> dict:
    return next((v for v in report["validators"] if v["name"] == name), {})


def _one_line(text: object) -> str:
    return " ".join(str(text).split())[:300]


def _unaudited(report: dict) -> str | None:
    audit = next((v for v in report["validators"] if v["name"] == "audit"), None)
    if audit is None:
        return "the report has no audit"
    status = audit.get("status")
    if status == "passed":
        return None
    if status is None:
        return "audit reported no status"
    detail = _one_line(audit.get("detail") or "")
    return f"audit {status}: {detail}" if detail else f"audit {status}"


def _outcomes(report: dict) -> dict[str, dict]:
    _aklr()
    from aklr.core.validation.validators.workload_key import WorkloadKey

    workloads = json.loads(SCHEMA_JSON.read_text(encoding="utf-8"))["workloads"]
    outcomes = {
        str(WorkloadKey(w["axes"])): {"incorrect": [], "baseline_ms": None, "candidate_ms": None}
        for w in workloads
    }
    for name in ("audit", "bench"):
        found = _validator(report, name)
        for finding in (*found.get("findings", []), *found.get("demotions", [])):
            # An audit finding names no workload: it rejects the kernel everywhere.
            cases = [str(WorkloadKey(**finding["workload"]))] if finding.get("workload") else list(outcomes)
            for case_id in cases:
                if finding["code"] in INCORRECT_CODES:
                    outcomes[case_id]["incorrect"].append(finding["code"])
                else:
                    detail = _one_line(finding.get("detail", ""))
                    outcomes[case_id].setdefault("other", []).append(f"{finding['code']}: {detail}")
    for record in _validator(report, "bench").get("records", []):
        outcome = outcomes[str(WorkloadKey(**record["workload"]))]
        outcome["checked"] = record["verdict"] not in UNCHECKED_CODES
        comparison = record.get("comparison")
        if comparison and record.get("versus") == "baseline":
            outcome["baseline_ms"] = statistics.median(comparison["opponent_ms"])
        if comparison and comparison.get("candidate_ms"):
            outcome["candidate_ms"] = statistics.median(comparison["candidate_ms"])
    unaudited = _unaudited(report)
    for outcome in outcomes.values():
        rejected = bool(outcome["incorrect"])
        # An aborted run compares nothing; a workload AKLR did not compare is not shown correct.
        if not outcome.get("checked") and not rejected:
            outcome["incorrect"].append(NOT_COMPARED)
        if unaudited is not None and not rejected:
            outcome["incorrect"].append(NOT_AUDITED)
            outcome.setdefault("other", []).append(unaudited)
    return outcomes


def _run_correctness() -> int:
    """Report AKLR's findings per workload; KernelForge gates on ``allclose``, which holds only when AKLR passes
    every workload. AKLR passes or fails each output under its error bound and reports no SNR.
    """
    outcomes = _outcomes(_report())
    for case_id, outcome in outcomes.items():
        if outcome["incorrect"]:
            line = f"aklr_findings: {case_id} {' '.join(sorted(set(outcome['incorrect'])))}"
            if {NOT_COMPARED, NOT_AUDITED} & set(outcome["incorrect"]) and outcome.get("other"):
                line += f" ({'; '.join(sorted(set(outcome['other'])))})"
            print(line)
    passed = [not outcome["incorrect"] for outcome in outcomes.values()]
    print(f"allclose: {bool(passed) and all(passed)}")
    return 0


def _write_baseline(path: Path) -> int:
    """KernelForge's scoring anchor: per workload, the baseline's median graph time from AKLR's validate run, and
    the speedup AKLR serves a workload at, which KernelForge's dashboard marks each workload against.
    """
    case_times = {case_id: outcome["baseline_ms"] for case_id, outcome in _outcomes(_report()).items()}
    missing = [case_id for case_id, ms in case_times.items() if not ms]
    if missing:
        print(
            f"AKLR timed no baseline for {', '.join(missing)}: prepare with --anchor start to score against "
            "the starting kernel",
            file=sys.stderr,
        )
        return 2
    payload = {
        "wall_ms": sum(case_times.values()),
        "case_times": case_times,
        "label": "AKLR baseline",
    }
    if SCORED_CASES:
        payload["unscored"] = sorted(case_id for case_id in case_times if case_id not in SCORED_CASES)
    _aklr()
    from aklr.core.platform import env

    serving = env.AKLR_MIN_SPEEDUP
    # At or below zero AKLR serves every workload it did not fail: there is no bar to mark.
    if serving > 0:
        payload["serving_speedup"] = serving
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


def _aklr_timer():
    """AKLR's graph timer as validate's bench reads it: the profile of the contract's baseline."""
    registry, *_ = _aklr()
    return registry.get(json.loads(_candidate_text()[0])["contract_id"]).baseline.profile


def _measure_candidate(warmup: int, rounds: int) -> dict[str, float]:
    """Per workload, the candidate's median time over ``rounds`` readings of AKLR's graph timer on the call
    validate's bench times."""
    import torch

    _aklr()
    # Importing it loads AKLR's kernel tracer, which attributes graph replays only on queues created after it.
    import aklr.core.utils.testing  # noqa: F401

    profile = _aklr_timer()
    candidate = _load_candidate()
    times = {}
    for index, (case_id, call) in enumerate(_calls("cuda").items()):

        def call_once(call=call) -> None:
            candidate.run(**call)

        # At least once, as a model's warm-up does: a per-tensor cache fills here, not in a timed graph.
        for _ in range(max(1, warmup)):
            call_once()
        torch.cuda.synchronize()
        if index == 0:
            profile(call_once)  # the process's first profile, not recorded
        readings = [profile(call_once) for _ in range(rounds)]
        times[case_id] = statistics.median(readings)
    return times


def _run_bench(warmup: int, iterations: int) -> int:
    """Emit one ``case_ms`` line per workload plus the suite aggregate."""
    if _schema_ranks() > 1:
        outcomes = _outcomes(_report(fresh=True))
        failed = {
            case_id: outcome
            for case_id, outcome in outcomes.items()
            if outcome["incorrect"] or outcome["candidate_ms"] is None
        }
        for case_id, outcome in failed.items():
            found = " ".join(sorted(set(outcome["incorrect"]))) or "no candidate time"
            print(f"bench: AKLR timed no correct candidate on {case_id}: {found}", file=sys.stderr)
        if failed:
            return 1
        times = {case_id: outcome["candidate_ms"] for case_id, outcome in outcomes.items()}
    else:
        # Each reading of AKLR's graph timer already replays the workload many times. KernelForge's default
        # --iters 30 would repeat that 30 times per workload and outrun its benchmark timeout on large schemas.
        times = _measure_candidate(warmup, min(max(1, iterations), 3))
    for case_id, milliseconds in times.items():
        tag = " unscored" if SCORED_CASES and case_id not in SCORED_CASES else ""
        print(f"case_ms: {case_id} {milliseconds:.6f}{tag}")
    # A schema is served workload by workload, but the loop reads one aggregate: the whole set's time.
    print(f"median_ms: {sum(times.values()):.6f}")
    return 0


def _calls(device: str) -> dict[str, dict]:
    """Per workload, by its key's text, the call validate's bench times, on the inputs of its first trial, built
    by AKLR's own bench code: inputs from another draw describe a call nobody scores. The call holds the schema's
    call keys only, as AKLR's builder hands the kernel: an api call also carries API parameters an attr hides from
    the kernel. The outputs dispatch would allocate are allocated here, since the candidate is called directly.
    """
    import torch

    registry, *_ = _aklr()
    from aklr.core.contract import semantics
    from aklr.core.validation.validators.bench import InputSampler
    from aklr.core.validation.validators.bench._measure._contract_workload import ContractWorkload
    from aklr.core.validation.validators.workload_key import WorkloadKey

    text, _ = _candidate_text()
    schema = registry.parse_schema(text.encode(), str(SCHEMA_JSON))
    calls = {}
    for spec in schema.workloads:
        key = WorkloadKey.from_workload(spec)
        workload = ContractWorkload.of(schema, key.axes)
        assembled = workload.assemble_call(InputSampler(schema, key.axes).draw(0, 0, device), device)
        call = {name: assembled[name] for name in schema.kernel_call_keys if name in assembled}
        for name in workload.contract.allocated_outputs:
            call[name] = torch.empty(
                workload.contract.storage_shape_of(name, workload.point),
                dtype=semantics.torch_dtypes(workload.point.dtypes[name])[0],
                device=device,
            )
        calls[str(key)] = call
    return calls


def _load_candidate():
    """``kernel.py`` imported as AKLR's builder imports a kernel of the language: a module of a package over the
    workspace, so that its relative imports find the files beside it, named with the builder's prefix and, for
    FlyDSL, behind AKLR's launch cache. The candidate is then launched as validate and serving launch it: on
    FlyDSL's own path a kernel of a few microseconds reads up to 6% off validate's time, either way."""
    _aklr()
    from aklr.core.runtime.builder.builder import KERNEL_PACKAGE_PREFIX

    if LANGUAGE == "flydsl" and importlib.util.find_spec("flydsl") is not None:
        from aklr.core.jit import flydsl_cache

        flydsl_cache.install()
    package_name = f"{KERNEL_PACKAGE_PREFIX}{LANGUAGE}_{CANDIDATE_PACKAGE}"
    for name in [n for n in sys.modules if f"{n}.".startswith(f"{package_name}.")]:
        del sys.modules[name]
    package = types.ModuleType(package_name)
    package.__path__ = [str(WORKSPACE)]
    sys.modules[package_name] = package
    return importlib.import_module(f"{package_name}.{KERNEL.stem}")


def _run_profile() -> int:
    """Dispatch only the candidate on the largest workload, so a profiler sees its kernels."""
    if _schema_ranks() > 1:
        outcomes = _outcomes(_validate(VALIDATE_DIR / f"{_kernel_digest()}-profile"))
        return 1 if any(outcome["incorrect"] for outcome in outcomes.values()) else 0
    import torch

    calls = _calls("cuda")
    largest = max(
        calls,
        key=lambda case_id: sum(int(part.split("=")[1]) for part in case_id.split(",")),
    )
    candidate = _load_candidate()
    for _ in range(6):
        candidate.run(**calls[largest])
    torch.cuda.synchronize()
    return 0


# A stream limited to fewer CUs than a launch has workgroups: workgroups that wait for each other cannot all run.
STRESS_CUS = (16, 64)
STRESS_TRIES = 3
# Under bounded determinism two runs may differ in the last bits (atomics land in another order): a difference fails
# only beyond this many output ulps of the element, its row's largest and the output's mean together. A small sum keeps
# the rounding of its partial sums, which can be as large as any element of its row.
STRESS_BOUNDED_ULPS = 8
# A call under stress not finished after this long is taken as hung: its workgroups wait for each other.
STRESS_SECONDS = 60.0


class StressHang(Exception):
    """A call under stress did not finish within ``STRESS_SECONDS``."""


def _settle(streams) -> None:
    """Wait for the work queued on ``streams``, at most ``STRESS_SECONDS``: a kernel whose workgroups wait for each
    other may never finish, and a synchronize would wait with it."""
    import time

    import torch

    events = []
    for stream in streams:
        event = torch.cuda.Event()
        event.record(stream)
        events.append(event)
    deadline = time.monotonic() + STRESS_SECONDS
    while not all(event.query() for event in events):
        if time.monotonic() > deadline:
            raise StressHang
        time.sleep(0.001)


def _output_names() -> list[str]:
    registry, *_ = _aklr()
    schema = registry.parse_schema(_candidate_text()[0].encode(), str(SCHEMA_JSON))
    return list(registry.get(schema.contract_id).outputs)


def _mutable_input_names() -> list[str]:
    """The inputs the kernel writes in place (a convolution's state, a KV cache): the contract's mutable inputs."""
    registry, *_ = _aklr()
    schema = registry.parse_schema(_candidate_text()[0].encode(), str(SCHEMA_JSON))
    return list(registry.get(schema.contract_id).mutable_inputs)


def _cu_limited_stream(cus: int):
    """A stream whose kernels run on the first ``cus`` CUs only, made by the HIP runtime torch loaded: a second copy
    of the runtime makes streams torch cannot use."""
    import ctypes

    import torch

    maps = Path("/proc/self/maps").read_text().splitlines()
    hip = ctypes.CDLL(next(line.split()[-1] for line in maps if "libamdhip64.so" in line))
    total = torch.cuda.get_device_properties(0).multi_processor_count
    mask = (ctypes.c_uint32 * ((total + 31) // 32))()
    for cu in range(min(cus, total)):
        mask[cu // 32] |= 1 << (cu % 32)
    handle = ctypes.c_void_p()
    if hip.hipExtStreamCreateWithCUMask(ctypes.byref(handle), len(mask), mask):
        raise RuntimeError(f"no stream limited to {cus} CUs")
    return torch.cuda.ExternalStream(handle.value)


def _stress_conditions() -> dict:
    """Ways to call the candidate under contention, each returning the calls whose outputs it wrote: on a stream
    limited to a few CUs, and beside a second call of its own on another stream, into outputs and mutable inputs of
    its own (the second call starts from a copy of the state the first one starts from)."""
    import torch

    mutable = _mutable_input_names()

    def on(stream):
        def launch(candidate, call, outputs):
            for name in outputs:
                call[name].zero_()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                candidate.run(**call)
            _settle([stream, torch.cuda.current_stream()])
            return [call]

        return launch

    side = torch.cuda.Stream()

    def beside_another(candidate, call, outputs):
        twin = {**call, **{name: torch.zeros_like(call[name]) for name in outputs}}
        twin.update({name: call[name].clone() for name in mutable if name in call})
        for name in outputs:
            call[name].zero_()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            candidate.run(**twin)
        candidate.run(**call)
        _settle([side, torch.cuda.current_stream()])
        return [call, twin]

    conditions = {f"on {cus} CUs": on(_cu_limited_stream(cus)) for cus in STRESS_CUS}
    conditions["beside a second call"] = beside_another
    return conditions


def _determinism() -> str:
    return (json.loads(_candidate_text()[0]).get("compare") or {}).get("determinism", "bitwise")


def _agrees(stressed, alone, determinism: str, is_row_order_free: bool = False) -> bool:
    """Whether an output under contention agrees with the output alone as the schema's determinism asks: bit for bit
    under ``bitwise``; under ``bounded``, no value turned non-finite and every element within a few ulps. With
    ``is_row_order_free``, a row of the output alone holding no negative may come in any order."""
    import torch

    if is_row_order_free:
        is_full = (alone >= 0).all(dim=-1, keepdim=True)
        stressed = torch.where(is_full, stressed.sort(dim=-1).values, stressed)
        alone = torch.where(is_full, alone.sort(dim=-1).values, alone)
    if determinism == "bitwise" or not alone.is_floating_point():
        return torch.equal(stressed.contiguous().view(torch.uint8), alone.contiguous().view(torch.uint8))
    unit = torch.finfo(alone.dtype).eps / 2
    stressed, alone = stressed.float(), alone.float()
    finite = torch.isfinite(alone)
    if bool((finite & ~torch.isfinite(stressed)).any()):
        return False
    # both over the peak first: the bound and the difference can pass float32's range
    peak = alone[finite].abs().max() if bool(finite.any()) else torch.tensor(0.0)
    if 0 < peak < torch.inf:
        stressed, alone = stressed / peak, alone / peak
    largest_in_row = alone.abs().where(finite, 0.0).amax(-1, keepdim=True)
    bound = STRESS_BOUNDED_ULPS * unit * (alone.abs() + largest_in_row + alone[finite].abs().mean())
    return not bool((finite & ((stressed - alone).abs() > bound)).any())


def _run_stress(device: str = "cuda") -> int:
    """Every workload under each stress condition, against the candidate's own result alone, as the schema's
    determinism asks. AKLR's validate runs a kernel with the GPU to itself, so it passes a kernel that is right only
    while every workgroup of a launch is resident at once, and one whose concurrent calls share scratch memory. A call
    that does not finish is reported as hung and ends the check: the device is still running it. A mutable input is
    put back to what the call alone started from before every stressed call, and the state each call leaves in it is
    compared as an output is."""
    if _schema_ranks() > 1:
        return _run_ranked_stress()
    candidate = _load_candidate()
    outputs = _output_names()
    mutable = _mutable_input_names()
    determinism = _determinism()
    conditions = _stress_conditions()
    failed = []
    for case_id, call in _calls(device).items():
        start = {name: call[name].clone() for name in mutable if name in call}
        candidate.run(**call)
        alone = {name: call[name].clone() for name in outputs if name in call}
        left = {name: call[name].clone() for name in start}  # the state the call alone leaves
        expected = {**alone, **left}
        # bounded integer outputs alone (the top-k slot selections): a full row's order is the kernel's choice
        is_row_order_free = determinism == "bounded" and not any(
            t.is_floating_point() for t in alone.values()
        )
        for label, launch in conditions.items():
            for _ in range(STRESS_TRIES):
                for name, value in start.items():
                    call[name].copy_(value)
                try:
                    results = launch(candidate, call, alone)
                except StressHang:
                    print(f"stress: hung, no result within {STRESS_SECONDS:g} s: {case_id} {label}")
                    print("stress: FAIL")
                    return 1
                agree = (
                    _agrees(r[name], expected[name], determinism, is_row_order_free and name in alone)
                    for r in results
                    for name in expected
                )
                if not all(agree):
                    failed.append(f"{case_id} {label}")
                    break
    for failure in failed:
        print(f"stress: differs from the call alone: {failure}")
    print(f"stress: {'FAIL' if failed else 'PASS'}")
    return 1 if failed else 0


def _run_ranked_stress() -> int:
    op_type = json.loads(SCHEMA_JSON.read_text(encoding="utf-8"))["op_type"]
    report = _validate(VALIDATE_DIR / f"{_kernel_digest()}-stress", extra_args=("--isolate", op_type))
    failed = {case_id: outcome for case_id, outcome in _outcomes(report).items() if outcome["incorrect"]}
    for case_id, outcome in failed.items():
        print(f"stress: {case_id} {' '.join(sorted(set(outcome['incorrect'])))}")
    print(f"stress: {'FAIL' if failed else 'PASS'}")
    return 1 if failed else 0


def main() -> int:
    # KernelForge sends SIGUSR1 to a driver that outruns its timeout before killing it: every thread's stack is the
    # only record of where it hung.
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    # ...then SIGTERM: leaving through SystemExit stops validate and takes the published candidate back out.
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    parser = argparse.ArgumentParser(description=f"KernelForge driver for {SCHEMA_JSON.stem}")
    parser.add_argument("--bench-mode", action="store_true")
    parser.add_argument("--profile-run", action="store_true")
    parser.add_argument(
        "--baseline-json",
        type=Path,
        help="write AKLR's baseline times as KernelForge's --baseline-json",
    )
    parser.add_argument(
        "--publish",
        action="store_true",
        help="write the kernel into the AKLR checkout as the schema's kernel, and keep it there",
    )
    parser.add_argument(
        "--stress",
        action="store_true",
        help="run every workload on streams limited to a few CUs and beside a second call; same answer or fail",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument(
        "--iters",
        type=int,
        default=30,
        help="upper bound on readings of AKLR's graph timer per workload; at most 3 are taken",
    )
    args, _unknown = parser.parse_known_args()
    if args.publish:
        print(_publish())
        return 0
    if args.profile_run:
        return _run_profile()
    if args.stress:
        code = _run_stress()
        sys.stdout.flush()
        # A hung kernel cannot be waited out at interpreter exit; leaving at once drops the device context with it.
        os._exit(code)
    if args.baseline_json:
        return _write_baseline(args.baseline_json)
    if args.bench_mode:
        return _run_bench(args.warmup, args.iters)
    return _run_correctness()


if __name__ == "__main__":
    sys.exit(main())
