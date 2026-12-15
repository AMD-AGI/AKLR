# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""KernelForge driver for one AKLR schema, or for a family of them (one contract at several shapes, one kernel for
all). Correctness is what ``python -m aklr validate`` returns for the kernel's sources (``kernel.py`` and the modules it
imports relatively) published as each schema's kernel; timing is AKLR's own graph timer on the inputs of validate's
first trial, the candidate alone. ``forge_task.workspace`` fills the placeholders below.

A family's cases are `<schema name>/<workload>`, every schema's workloads in one score: a kernel the loop tunes to one
shape is scored on the others too, where alone it ties them at best (a dense GEMM's family: +6.8% on the shape it
was scored on, 0.995-1.008x on its five siblings).

An op its contract has several ranks call together (``ranks``, a TP group's) is timed as validate times it: one
process a rank, each on its own device, in one process group; each rank times its own share of the inputs, and a
case's time is the slowest rank's median.
"""

from __future__ import annotations

import argparse
import ast
import faulthandler
import hashlib
import importlib
import importlib.util
import json
import math
import os
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
import traceback
import types
from pathlib import Path

AKLR_ROOT = Path("@AKLR_ROOT@")
# the schemas the kernel is scored on, the first the family's (its contract, its ranks, its op folder)
# a JSON list once filled (inside triple quotes: its own quotes are double); the template itself, imported unfilled,
# names one
_SCHEMAS = r"""@SCHEMA_JSONS@"""
SCHEMA_JSONS = tuple(Path(p) for p in json.loads(_SCHEMAS)) if _SCHEMAS.startswith("[") else (Path(_SCHEMAS),)
SCHEMA_JSON = SCHEMA_JSONS[0]
OP_DIR = "@OP_DIR@"  # the op folder under aklr/plugins/
LANGUAGE = "@LANGUAGE@"  # AKLR's name of the kernel's language (a Gluon kernel's is triton)
# One validate run per kernel serves correctness and the baseline anchor: it also times the baseline, which takes
# longer than KernelForge allows a single benchmark, so the bench mode times the candidate alone.
VALIDATE_DIR = Path("@VALIDATE_DIR@")
# The kernels one call of the candidate may launch (prepare's --max-launches; 0: any). A brief that asks for a
# structural change (a quantizer folded into the GEMM's loads, one launch) is advice a loop may never take: a dense
# GEMM family's four rounds kept tuning its tiles in two launches. With a cap, a candidate over it is not correct.
MAX_LAUNCHES = int("@MAX_LAUNCHES@" if "@MAX_LAUNCHES@".isdigit() else 0)
# The candidate against the framework's own code for the stretch (the op's baseline, where its class says it is that:
# `framework_call = True`), by the contract's bounds and check, after validate's verdict: validate checks a kernel
# against the contract's reference alone, which a misreading of serving's path (a scale, a normalization, a padding)
# shares with the kernel and so never shows. Past the bounds against the baseline a candidate is not correct; a
# baseline that cannot run (its framework not importable) fails the check, saying why. prepare's --no-baseline-gate
# leaves the verdict to validate's reference alone.
BASELINE_GATE = "@BASELINE_GATE@" != "0"
# A candidate runs again on the same inputs (REPEATS more times) and must write the same bits where the starting
# kernel did: a race passes a bound on the whole tensor (a draft attention's forged kernel wrote each request's fifth
# row at 29 dB, some elements of the wrong sign, and two runs disagreed, its 20 dB bound still met). The verdict is
# opcheck's stress verdict, its own functions (fuse_kernel.opcheck's stress_verdict, differing and its row reading,
# under HARNESS_SCRIPTS): a run the contract fails, or bits that differ where the start's held, FAIL
# (`nondeterministic`, the first element that differs said); where the start's bits differ too (a sum by atomic adds,
# as a MoE's down projection), a row more than its SPREAD_DB further from the first run than the start's worst row
# FAILs, any other PASS, not bitwise. A schema whose compare.determinism is "bounded" (as --stress reads it), or
# prepare's --allow-nondeterministic, holds no candidate to the start's bits (a split-K by atomics the start did not
# have), only to the start's worst row where the start's bits differed.
HARNESS_SCRIPTS = Path("@HARNESS_SCRIPTS@")
ALLOW_NONDETERMINISTIC = "@ALLOW_NONDETERMINISTIC@" == "1"
REPEATS = 2
# Each bounded tensor is also read slice by slice, by its first dimension (a row) and, with three or more, by its
# first two (a row's head): the slice of the least margin is said with its index, and with the slice gate (prepare's
# --no-slice-gate turns it off) a slice past the bound against the reference is not correct (`slice_mismatch`): the
# race above was one row in seven. MAX_SLICES caps the slices of the finer cut.
SLICE_GATE = "@SLICE_GATE@" != "0"
MAX_SLICES = 1 << 20
# A contract's check may leave elements out that its bound reads (a slot two rows write): the slices of a tensor past
# its bound where the check passes it are tried one at a time to find them, PROBE_SLICES of them at most.
PROBE_SLICES = 64
# A row past the bound is the coarse half: the draft attention's race wrote its bad rows at 23-35 dB against a 20 dB
# bound. What gave it away is how far its worst row read under the whole output: about 10 dB (23-35 against 33-45),
# where the correct versions (the skeleton, the forge's rounds 1-10) read at most 0.6-0.7 dB under. So under an SQNR
# bound a candidate whose worst slice reads more than SLICE_DRIFT_DB further under the whole than the starting
# kernel's at the same case is not correct (`slice_drift`): at 3 dB all 62 racing batches were caught, no correct
# one. prepare's --slice-drift-db sets it (0: off), --no-slice-gate turns it off with the slice gate; a start whose
# worst slices were not recorded (a start_accuracy.json from before them) leaves it said, not judged.
_DRIFT = "@SLICE_DRIFT_DB@"
SLICE_DRIFT_DB = float(_DRIFT) if _DRIFT.replace(".", "", 1).isdigit() else 3.0
WORKSPACE = Path(__file__).resolve().parent
KERNEL = WORKSPACE / "kernel.py"
# The package the candidate's sources are imported into, a package made in memory, after the prefix AKLR's builder
# gives a kernel of the language.
CANDIDATE_PACKAGE = "forge_candidate"
# Serving's own inputs (forge_task's served.py), beside the workspace when the task was prepared with them:
# {"inputs": {workload: [set, ...]}}, a set either {input: tensor}, every rank's inputs, or a list of one such dict a
# rank, in rank order, for an op of several ranks. Each set is a case of its own, `<workload>#served<i>`, timed in place
# of the contract's draw and checked against the starting kernel, copied beside the workspace too; AKLR's validate
# still checks the contract's draw.
SERVED_INPUTS = WORKSPACE.parent / "served_inputs.pt"
START_KERNEL = WORKSPACE.parent / "start_kernel"
SERVED_REL_L2 = 2e-2
# AKLR's validate passes or fails each output under its error bound: after its verdict the driver prints how far each
# output of each case is from its bound (`accuracy:` lines), and keeps the first check's, prepare's of the starting
# kernel, beside the workspace with its digest. A later check whose margin on a case's output is under half the
# starting kernel's says so (`accuracy_margin:`): a warning only, the verdict is validate's.
START_ACCURACY = WORKSPACE.parent / "start_accuracy.json"
# KernelForge keeps no driver's stdout (a round's validation.txt reads "Full suite: PASS"), so every correctness check
# also appends its rows beside the workspace, one JSON object a line: a "check" record (when, whose: prepare's check of
# the starting kernel or a later one, the workspace's HEAD and the kernel's digest, the verdict, what was not measured),
# then a "row" record a case's tensor against the reference, serving's inputs or the framework's baseline (err, bound,
# margin, unit; a reference row's margin shrunk under half the start's). The container's watch reads it a round.
ACCURACY_LOG = WORKSPACE.parent / "accuracy.jsonl"
# A workload's served sets share its readings: each set is timed ceil(rounds / sets) times, at least
# SERVED_MIN_ROUNDS, so that a workload costs about what one case did (6 sets of a two-rank layer kernel at 30 rounds
# each: 18 cases in 57-59 s, 3.2 s a case). FORGE_SERVED_ROUNDS gives each set that many readings instead.
SERVED_MIN_ROUNDS = 5
# An op of several ranks spawns a process a rank on every call, each importing torch, AKLR and the framework, joining
# its group and building the inputs (a whole layer's weights): 1.5-3 minutes a call for a two-rank layer kernel, which
# left a 3-hour forge one or two rounds. With FORGE_RANKS_POOL=1 (the forge container sets it) the bench and the served
# check run on a pool of rank processes that outlive the call, beside the workspace: each rank joins the group and
# builds its calls once, and a call only asks them to import the candidate again and time it. A pool idle for
# FORGE_RANKS_IDLE seconds, or given a `stop` file, ends; a call not answered in FORGE_RANKS_TIMEOUT ends it and fails,
# and the next call starts another.
RANK_POOL = WORKSPACE.parent / "rank_pool"
POOLED_MODES = ("bench", "served", "accuracy", "baseline")
POOL_MODULES = 4  # versions of the kernel a rank keeps imported: the incumbent and the latest candidates
_POOLED_CALLS: dict = {}  # in a pool's rank: the calls, built once for every request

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


def kernel_sources(workspace: Path = WORKSPACE) -> dict[str, str]:
    """The kernel's files by name, ascending as AKLR orders them: ``kernel.py`` and every module it imports
    relatively, transitively. A name no file carries (``from . import f`` of a function) is none, nor is a file
    ``kernel.py`` does not reach, such as an agent's probe, nor the driver."""
    sources = {}
    pending = [KERNEL.name]
    while pending:
        name = pending.pop()
        path = workspace / name
        if name in sources or path.name == Path(__file__).name or not path.is_file():
            continue
        sources[name] = path.read_text(encoding="utf-8")
        pending += _relative_imports(sources[name])
    return dict(sorted(sources.items()))


def _libraries(sources: dict[str, str]) -> list[str]:
    """The libraries AKLR's kernels may import (aiter, mori: ``kernel.requires`` names each) that the sources import,
    at any depth of a module; none where this AKLR keeps no such list."""
    try:
        known = set(importlib.import_module("aklr.core.contract.spec._kernel").LIBRARIES)
    except (ImportError, AttributeError):
        return []
    found = set()
    for text in sources.values():
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found |= {alias.name.partition(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                found.add(node.module.partition(".")[0])
    return sorted(found & known)


def _requires(kernel: dict, sources: dict[str, str] | None = None) -> dict[str, str]:
    """``kernel.requires`` with the installed toolchain of the kernel's language, and of each library the sources
    import (a starting kernel carried from aiter calls aiter's sort), as its lower bound where the schema pins none:
    ``export check`` rejects a kernel that names no version of its own language or of a library it imports."""
    from packaging.version import Version

    from aklr.core.platform.toolchain import toolchain_version

    requires = dict(kernel.get("requires", {}))
    for name in [LANGUAGE, *_libraries(sources or {})]:
        if name not in requires and (version := toolchain_version(name)) is not None:
            requires[name] = f">={Version(version).base_version}"
    return requires


def _case(schema_json: Path, key: object) -> str:
    """A workload's case: its key, after its schema's name in a family."""
    if len(SCHEMA_JSONS) == 1:
        return str(key)
    return f"{json.loads(schema_json.read_text(encoding='utf-8'))['name']}/{key}"


def _candidate_text(schema_json: Path = SCHEMA_JSON) -> tuple[str, str]:
    """The schema text AKLR expects for this kernel as a schema's, and the file name AKLR derives from it."""
    registry, op_contract, _, schema_uuid = _aklr()
    raw = json.loads(schema_json.read_text(encoding="utf-8"))
    sources = kernel_sources()
    raw["kernel"]["language"] = LANGUAGE
    raw["kernel"]["requires"] = _requires(raw["kernel"], sources)
    raw["kernel"]["sources"] = [{"path": name, "content": content} for name, content in sources.items()]
    contract = registry.for_schema_json(raw)
    point = contract.point_from_json(raw, raw["workloads"][0]["axes"])
    text = contract.narrow(point, workloads=raw["workloads"], kernel=raw["kernel"]).schema_text()
    return text, schema_uuid(raw["name"], op_contract.authored_parts(json.loads(text)))


def _candidate_path(schema_json: Path = SCHEMA_JSON) -> tuple[Path, str]:
    """Where AKLR keeps the candidate as a schema's kernel, relative to the checkout, and the file's text."""
    _, _, schema_relative_path, _ = _aklr()
    text, uuid = _candidate_text(schema_json)
    name = json.loads(text)["name"]
    return Path("aklr/plugins", OP_DIR, schema_relative_path(name, LANGUAGE, uuid)), text


def _publish() -> list[Path]:
    """Write the candidate where AKLR keeps kernels, as every schema's; return their paths relative to the checkout."""
    paths = []
    for schema_json in SCHEMA_JSONS:
        path, text = _candidate_path(schema_json)
        (AKLR_ROOT / path).parent.mkdir(parents=True, exist_ok=True)
        (AKLR_ROOT / path).write_text(text, encoding="utf-8")
        paths.append(path)
    return paths


def _platform_failed(report: dict) -> bool:
    return any(f["code"] == "platform_fault" for v in report["validators"] for f in v.get("findings", []))


def _report() -> dict:
    """AKLR's validation report for the current kernel, running validate once per kernel and once more when the
    platform failed the run: a tracer fault aborts every workload, and it is the platform's, not the kernel's.
    """
    sources = sorted(kernel_sources().items())
    digest = hashlib.sha256(json.dumps(sources).encode()).hexdigest()[:16]
    report = _validate(VALIDATE_DIR / digest)
    if _platform_failed(report):
        report = _validate(VALIDATE_DIR / f"{digest}-rerun")
    return report


def _validate(out: Path) -> dict:
    report = out / "report.json"
    if report.is_file():
        return json.loads(report.read_text(encoding="utf-8"))
    paths = _publish()
    ranks = _ranks()
    # `python -m` run from the checkout's root imports that checkout's aklr. An op of several ranks runs on as many
    # devices, the first of those visible.
    command = [
        sys.executable,
        "-m",
        "aklr",
        "validate",
        "--validators",
        "audit,bench",
        "--devices",
        "0" if ranks == 1 else f"0-{ranks - 1}",
        "--out",
        str(out),
    ]
    try:
        completed = subprocess.run(
            [*command, *map(str, paths)],
            cwd=AKLR_ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
    finally:
        # Another kernel's file left in the checkout would be served beside the next one.
        for path in paths:
            (AKLR_ROOT / path).unlink(missing_ok=True)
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

    outcomes, schema_of = {}, {}
    for schema_json in SCHEMA_JSONS:
        schema_of[str(_candidate_path(schema_json)[0])] = schema_json
        for w in json.loads(schema_json.read_text(encoding="utf-8"))["workloads"]:
            outcomes[_case(schema_json, WorkloadKey(w["axes"]))] = {"incorrect": [], "baseline_ms": None}

    def case(item: dict) -> str:
        # a family's report names each item's schema; one schema's needs none
        return _case(schema_of.get(item.get("schema_path"), SCHEMA_JSON), WorkloadKey(**item["workload"]))

    for name in ("audit", "bench"):
        found = _validator(report, name)
        for finding in (*found.get("findings", []), *found.get("demotions", [])):
            # An audit finding names no workload: it rejects the kernel everywhere (its schema's, where it names one).
            if finding.get("workload"):
                cases = [case(finding)]
            elif finding.get("schema_path") in schema_of and len(SCHEMA_JSONS) > 1:
                prefix = _case(schema_of[finding["schema_path"]], "")
                cases = [c for c in outcomes if c.startswith(prefix)]
            else:
                cases = list(outcomes)
            for case_id in cases:
                if finding["code"] in INCORRECT_CODES:
                    outcomes[case_id]["incorrect"].append(finding["code"])
                else:
                    detail = _one_line(finding.get("detail", ""))
                    outcomes[case_id].setdefault("other", []).append(f"{finding['code']}: {detail}")
    for record in _validator(report, "bench").get("records", []):
        outcome = outcomes[case(record)]
        outcome["checked"] = record["verdict"] not in UNCHECKED_CODES
        comparison = record.get("comparison")
        if comparison and record.get("versus") == "baseline":
            outcome["baseline_ms"] = statistics.median(comparison["opponent_ms"])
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


def _served_payload() -> dict:
    """{workload: [set, ...]} of serving's inputs as saved, or {} for a task prepared without them."""
    if not SERVED_INPUTS.is_file():
        return {}
    import torch

    return torch.load(SERVED_INPUTS, weights_only=False, map_location="cpu")["inputs"]


def _served_sets(rank: int = 0) -> dict:
    """{workload: [{input: tensor}, ...]} of serving's inputs, rank ``rank``'s of each set: a set of one dict is every
    rank's, a list holds each rank's in rank order."""
    return {
        case_id: [inputs if isinstance(inputs, dict) else inputs[rank] for inputs in sets]
        for case_id, sets in _served_payload().items()
    }


def _served_mismatch(ranks: int) -> list[str]:
    """The served sets that do not hold one rank's inputs for each of the op's ``ranks``."""
    return [
        f"{case_id}#served{index} holds {len(inputs)} ranks' inputs; the op runs on {ranks}"
        for case_id, sets in _served_payload().items()
        for index, inputs in enumerate(sets)
        if not isinstance(inputs, dict) and len(inputs) != ranks
    ]


def _load_start_kernel():
    """The starting kernel, imported as the candidate is, from its copy beside the workspace."""
    _aklr()
    from aklr.core.runtime.builder.builder import KERNEL_PACKAGE_PREFIX

    package_name = f"{KERNEL_PACKAGE_PREFIX}{LANGUAGE}_forge_start"
    package = types.ModuleType(package_name)
    package.__path__ = [str(START_KERNEL)]
    sys.modules[package_name] = package
    return importlib.import_module(f"{package_name}.{KERNEL.stem}")


def _served_errors(candidate=None) -> list[tuple[str, str, float, float]]:
    """On every served set, this rank's outputs and written inputs of the candidate against the starting kernel's,
    as relative L2 errors and the largest absolute ones: (case, tensor, error, largest). Both kernels start from the
    same state of an input they write."""
    candidate, start = candidate or _load_candidate(), _load_start_kernel()
    outputs = _output_names()
    mutable = _mutable_input_names()
    errors = []
    for case_id, call in _calls(_device()).items():
        if "#served" not in case_id:
            continue
        state = {name: call[name].clone() for name in mutable if name in call}
        _barrier()
        start.run(**call)
        expected = {name: call[name].clone() for name in (*outputs, *state) if name in call}
        for name in outputs:
            if name in call:
                call[name].zero_()
        for name, value in state.items():
            call[name].copy_(value)
        _barrier()
        candidate.run(**call)
        _synchronize()
        for name, ref in expected.items():
            ref = ref.float()
            difference = call[name].float() - ref
            errors.append(
                (
                    case_id,
                    name,
                    float(difference.norm() / ref.norm().clamp_min(1e-30)),
                    float(difference.abs().max()) if difference.numel() else 0.0,
                )
            )
    return errors


def _served_check() -> tuple[list[str], list[dict]]:
    """On every served set, the candidate against the starting kernel, on each of the op's ranks: the failures, and
    the accuracy of each set's tensors (on an op of several ranks, the rank of the least margin)."""
    ranks = _ranks()
    mismatch = _served_mismatch(ranks)
    if mismatch:
        return mismatch, []
    if ranks == 1:
        per_rank = [_served_errors()]
    else:
        try:
            per_rank = [result["served"] for result in _on_ranks(ranks, "served")]
        except RanksFailed as error:
            sys.stderr.write(f"{error}\n")
            return [f"the check failed on its ranks: {_one_line(error)}"], []
    failures, rows = [], []
    for rank, errors in enumerate(per_rank):
        for case_id, name, rel, largest in errors:
            where = f"{case_id} rank {rank}" if ranks > 1 else case_id
            if not rel <= SERVED_REL_L2:
                failures.append(f"{where} {name} rel_l2 {rel:.2e} against the starting kernel")
            rows.append(
                {
                    "case": case_id,
                    "output": name,
                    "rank": rank,
                    "err": rel,
                    "bound": SERVED_REL_L2,
                    "margin": SERVED_REL_L2 - rel,
                    "unit": "",
                    "measure": f"rel_l2 against the starting kernel on serving's inputs, max_abs {largest:.3g}",
                }
            )
    return failures, _least_margins(rows, ranks)


def _served_failures() -> list[str]:
    """On every served set, the candidate against the starting kernel, on each of the op's ranks."""
    return _served_check()[0]


def _bound_margin(bound, actual, expected, against: str = "the contract's reference") -> dict:
    """``actual`` against ``expected`` (``against``: the contract's reference, or the op's baseline), by ``bound``'s
    own compare, the one validate's check calls: its measure as err, the bound's limit and the margin, err's room to
    the limit in its units (an SQNR's dB over its floor; under a tolerance, what the worst element leaves of its
    bound), and the bound's verdict (``passed``). A bound whose measures the driver does not read gives the relative
    L2 error, with the largest absolute one, and no bound or margin."""
    passed, detail = bound.compare(actual, expected)
    kind = getattr(bound, "kind", type(bound).__name__)
    detail = _one_line(detail)
    found = re.search(r"\bsqnr ([^\s,]+) dB", detail) if kind == "sqnr" else None
    if found and hasattr(bound, "min_sqnr_db"):
        err, limit = float(found[1]), float(bound.min_sqnr_db)
        return {
            "err": err,
            "bound": limit,
            "margin": err - limit,
            "unit": " dB",
            "measure": f"sqnr against {against}: its bound's own compare",
            "passed": bool(passed),
            "slice": _sliced(bound, actual, expected),
        }
    found = re.search(r"\bpeak_bound_multiple ([^\s,]+)", detail) if kind == "tolerance" else None
    if found and hasattr(bound, "absolute_tolerance") and hasattr(bound, "relative_tolerance"):
        err = float(found[1])
        return {
            "err": err,
            "bound": 1.0,
            "margin": 1.0 - err,
            "unit": "",
            "measure": (
                f"the worst element's error over the contract's atol {bound.absolute_tolerance:g} + rtol "
                f"{bound.relative_tolerance:g} x |{'reference' if 'reference' in against else 'baseline'}|"
                f"{'' if 'reference' in against else ', against ' + against}: its bound's own compare"
            ),
            "passed": bool(passed),
            "slice": _sliced(bound, actual, expected),
        }
    actual, expected = actual.double(), expected.double()
    difference = actual - expected
    largest = float(difference.abs().max()) if difference.numel() else 0.0
    return {
        "err": float(difference.norm() / expected.norm().clamp_min(1e-30)),
        "bound": None,
        "margin": None,
        "unit": "",
        "measure": (
            f"rel_l2 against {against}, max_abs {largest:.3g}; the driver reads no margin off "
            f"its {kind} bound: {detail}"
        ),
        "passed": bool(passed),
    }


def _past_bound(bound, actual, expected):
    """The elements the bound reads off: under a tolerance, past atol + rtol x |expected| (a non-finite mismatch
    among them); under another bound (an SQNR's sums), any that differ. NaN beside NaN is equal."""
    a, y = actual.double(), expected.double()
    same = (a == y) | (a.isnan() & y.isnan())
    if getattr(bound, "kind", "") == "tolerance" and hasattr(bound, "absolute_tolerance"):
        same |= (a - y).abs() <= bound.absolute_tolerance + bound.relative_tolerance * y.abs()
    return ~same


def _far_off(expected):
    """``expected`` moved where no check that compares an element passes it."""
    import torch

    if expected.dtype == torch.bool:
        return ~expected
    if not expected.is_floating_point():
        return expected + 1
    y = expected.double()
    return torch.where(y.isfinite(), y + (y.abs() + 1) * 1e3, torch.zeros_like(y)).to(expected.dtype)


def _uncompared(check, schema, bound, outputs: dict, expected: dict, name: str, failed: dict):
    """The elements of ``outputs[name]`` past its bound that the contract's ``check`` holds to no value (MiniMax-M3's
    DSpark Markov step leaves out a slot two rows write, vLLM's own kernel racing there): with the check passing
    ``name``, each slice of those elements (by the first dimension, by the first two with three or more, the driver's
    finer cut) moved far off ``expected`` and the check run again; a slice it still passes, with no failure it had
    not, is one it does not compare. A boolean mask, or None: none, or more than PROBE_SLICES slices to try."""
    import torch

    actual, want = outputs[name], expected[name]
    if actual.shape != want.shape or actual.dim() == 0:
        return None
    n = math.prod(actual.shape[:2]) if actual.dim() >= 3 else actual.shape[0] if actual.dim() == 2 else 1
    lead = _past_bound(bound, actual, want).reshape(n, -1)
    slices = lead.any(1).nonzero().flatten().tolist()
    if not slices or len(slices) > PROBE_SLICES:
        return None
    off, skipped = _far_off(want).reshape(lead.shape), torch.zeros_like(lead)
    for i in slices:
        probe = actual.clone().reshape(lead.shape)
        probe[i] = torch.where(lead[i], off[i], probe[i])
        try:
            now = check({**outputs, name: probe.reshape(actual.shape)}, expected, schema)
        except Exception:  # noqa: BLE001 -- a check the moved slice makes raise reads it
            continue
        if name not in now and set(now) <= set(failed):
            skipped[i] = lead[i]
    return skipped.reshape(actual.shape) if bool(skipped.any()) else None


def _compared_margin(bound, actual, expected, skipped, against: str = "the contract's reference") -> dict:
    """``_bound_margin`` over the elements the contract's check compares: those ``_uncompared`` found set to 0 on both
    sides (as such a check sets them aside), their count and where in the measure."""
    a, y = actual.clone(), expected.clone()
    a[skipped], y[skipped] = 0, 0
    row = _bound_margin(bound, a, y, against)
    where = skipped.reshape(skipped.shape[0], -1).any(1).nonzero().flatten().tolist()
    row["measure"] += (
        f"; {int(skipped.sum())} elements past the bound left out, the contract's check does not compare them "
        f"(dim 0 at {where[:8]}{' and more' if len(where) > 8 else ''})"
    )
    row["skipped"] = int(skipped.sum())
    return row


def _slice_measures(bound, actual, expected):
    """The bound's measure on each row of two 2-D tensors (a slice a row), as its own compare reads the whole: an
    SQNR's dB (float64, over the elements where both are finite; equal: inf; an all-zero slice allows no noise; a
    non-finite mismatch: -inf), or a tolerance's worst element's share of it (a non-finite mismatch: inf). -> (err,
    margin, limit, unit, the whole tensor's SQNR from the same sums or NaN), tensors a slice."""
    import torch

    a, y = actual.double(), expected.double()
    finite = a.isfinite() & y.isfinite()
    if bound.kind == "sqnr":
        mismatched = (~finite & (a != y) & ~(a.isnan() & y.isnan())).any(1)
        noise = (a - y).masked_fill(~finite, 0).square().sum(1).sqrt()
        signal = y.masked_fill(~finite, 0).square().sum(1).sqrt()
        err = 20 * torch.log10(signal / noise)
        err = torch.where(noise == 0, torch.full_like(err, math.inf), err).masked_fill(mismatched, -math.inf)
        limit = float(bound.min_sqnr_db)
        whole_noise, whole_signal = float(noise.square().sum().sqrt()), float(signal.square().sum().sqrt())
        whole = 20 * math.log10(whole_signal / whole_noise) if whole_noise and whole_signal else math.nan
        return err, err - limit, limit, " dB", whole
    atol, rtol = bound.absolute_tolerance, bound.relative_tolerance
    close = torch.isclose(a, y, rtol=rtol, atol=atol, equal_nan=True)
    error = (a - y).masked_fill(~finite, 0).abs()
    share = (error / (atol + rtol * y.masked_fill(~finite, 0).abs())).masked_fill(error == 0, 0.0)
    err = share.max(1).values.masked_fill((~close & ~finite).any(1), math.inf)
    return err, 1.0 - err, 1.0, "", math.nan


def _sliced(bound, actual, expected) -> dict | None:
    """The bound read slice by slice: by the tensor's first dimension (a row) and, for three dimensions or more, by
    its first two (a row's head, up to MAX_SLICES of them); the slice of the least margin, the first of equals:
    {at, by, slices, err, bound, margin, unit, and for an SQNR under_whole: how far under the whole tensor's it reads,
    where a row a race wrote stands out and a kernel's own rounding spreads evenly}. None for a tensor of fewer than two dimensions or a bound the driver
    does not read."""
    import torch

    kind = getattr(bound, "kind", "")
    if kind not in ("sqnr", "tolerance") or actual.dim() < 2 or actual.shape != expected.shape:
        return None
    worst = None
    for dims in (1, 2) if actual.dim() >= 3 else (1,):
        lead = tuple(actual.shape[:dims])
        n = math.prod(lead)
        if not n or (dims == 2 and n > MAX_SLICES):
            continue
        try:
            err, margin, limit, unit, whole = _slice_measures(
                bound, actual.reshape(n, -1), expected.reshape(n, -1)
            )
        except Exception:  # noqa: BLE001 -- a dtype the measures cannot read: the whole tensor's line stands
            return None
        i = int(torch.argmin(margin.nan_to_num(nan=-math.inf)))
        at = [i] if dims == 1 else [i // lead[1], i % lead[1]]
        found = {"at": at, "by": "dim 0" if dims == 1 else "dims 0-1", "slices": n, "unit": unit}
        found |= {"err": float(err[i]), "bound": limit, "margin": float(margin[i])}
        if math.isfinite(found["err"]) and math.isfinite(whole):
            # no slice's signal over noise is under the whole's and every one over it: at least 0
            found["under_whole"] = max(0.0, whole - found["err"])
        if worst is None or found["margin"] < worst["margin"]:
            worst = found
    return worst


def _fresh(drawn: dict, written) -> dict:
    """A draw's inputs for another run on the same values: those the kernel writes (and any under 64 MiB) copied, the
    larger ones it only reads (a layer's weights) shared."""
    import torch

    return {
        n: v.clone()
        if torch.is_tensor(v) and (n in written or v.numel() * v.element_size() < 64 << 20)
        else v
        for n, v in drawn.items()
    }


def _first_difference(first, again) -> tuple[str, int]:
    """Where two runs' tensors first differ bit for bit, with both values, and how many elements differ."""
    import torch

    width = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}.get(first.element_size())
    if width is None or first.shape != again.shape:
        return f" shape {tuple(first.shape)} then {tuple(again.shape)}", -1
    differ = first.contiguous().view(width) != again.contiguous().view(width)
    count = int(differ.sum())
    if not count:
        return "", 0
    index = [int(i) for i in torch.nonzero(differ)[0]]
    values = f"{first[tuple(index)].item()!r} then {again[tuple(index)].item()!r}"
    return f"[{', '.join(map(str, index))}]: {values}", count


def _repeat_bits(bound, first, repeats: list, expected) -> dict:
    """The first run's tensor against each repeat's on the same inputs, bit for bit: {runs, bitwise, differ (the
    elements of the first run that differs), of, first (where, both values, the run), differ_runs, wrong_runs (the
    repeats the contract's bound fails against the reference), worst_db (the least SQNR of a row of a repeat that
    differs against the first run, stress's reading; None where none differs)}. The verdict is the main process's
    (_accuracy_failures), with the start's."""
    out = {"runs": 1 + len(repeats), "bitwise": True, "differ": 0, "of": first.numel()}
    out |= {"differ_runs": 0, "wrong_runs": 0, "worst_db": None}
    worst = math.inf
    for run, again in enumerate(repeats, 2):
        where, count = _first_difference(first, again)
        if not count:
            continue
        out["differ_runs"] += 1
        if out["bitwise"]:
            out |= {"bitwise": False, "first": f"{where} (run {run} against run 1)", "differ": count}
        if expected is not None and not bound.compare(again, expected)[0]:
            out["wrong_runs"] += 1
        worst = min(worst, _stress().worst_row_db([again], [first]))
    if worst != math.inf:
        out["worst_db"] = worst
    return out


def _accuracy_rows(candidate=None) -> list[dict]:
    """On the inputs of validate's first trial of every workload, each tensor the contract bounds (its outputs, and
    the inputs it writes) of the candidate against the contract's reference, by the bound's own compare as validate's
    check calls it: rank ``_rank()``'s, the reference computed from every rank's inputs as validate's is."""
    bounded = _bounded()
    if not bounded:
        return []
    from aklr.core.validation.validators.bench import InputSampler
    from aklr.core.validation.validators.bench._measure._contract_workload import ContractWorkload
    from aklr.core.validation.validators.workload_key import WorkloadKey

    rank, ranks = _rank()
    device = _device()
    candidate = candidate or _load_candidate()
    rows = []
    for schema_json, schema, bounds in bounded:
        for spec in schema.workloads:
            key = WorkloadKey.from_workload(spec)
            workload = ContractWorkload.of(schema, key.axes)
            group = InputSampler(schema, key.axes).draw_group(0, ranks, device)
            reference = workload.contract.reference
            if workload.contract.ranks is None:
                expected = reference.reference(**workload.reference_call(group[rank], device))
            else:
                expected = reference.reference([workload.reference_call(d, device) for d in group], rank)
            pristine = _fresh(group[rank], bounds)
            call = _kernel_call(schema, workload, group[rank], device)
            del group
            _barrier()
            candidate.run(**call)
            _synchronize()
            # the same inputs again: the same bits, or a race
            repeats = []
            for _ in range(REPEATS):
                again = _kernel_call(schema, workload, _fresh(pristine, bounds), device)
                _barrier()
                candidate.run(**again)
                _synchronize()
                repeats.append({n: again[n] for n in bounds if again.get(n) is not None})
                del again
            for name, bound in bounds.items():
                if call.get(name) is not None and name in expected:
                    row = _bound_margin(bound, call[name], expected[name])
                    runs = [r[name] for r in repeats if name in r]
                    row["determinism"] = _repeat_bits(bound, call[name], runs, expected[name])
                    rows.append({"case": _case(schema_json, key), "output": name, "rank": rank, **row})
            del call, expected, repeats, pristine
    return rows


def _bounded() -> list[tuple[Path, object, dict]]:
    """Each schema whose contract bounds a tensor, with those tensors' bounds by name, as validate's check reads them:
    the first of each one's ``error_bounds``, decided at the schema's point."""
    registry, *_ = _aklr()
    bounded = []
    for schema_json in SCHEMA_JSONS:
        text, _ = _candidate_text(schema_json)
        schema = registry.parse_schema(text.encode(), str(schema_json))
        bounds = {
            name: spec.error_bounds[0][1] for name, spec in schema.tensors().items() if spec.error_bounds
        }
        if bounds:
            bounded.append((schema_json, schema, bounds))
    return bounded


BASELINE_SIDE = "the framework's baseline (the op's baseline.py)"
UNAVAILABLE = "baseline unavailable"


def _baseline_rows(candidate=None) -> list[dict]:
    """On the inputs of validate's first trial of every workload, each tensor the contract bounds of the candidate
    against the op's baseline on the same inputs (its outputs, and the inputs it writes), by the bound's own compare;
    a row's ``passed`` is the contract's own check of the case (its reference's ``check``, the baseline's outputs in
    the reference's place) on that tensor. A baseline that declines the workload (NotImplementedError) gives a row
    ``declined``, the check left to validate there; one that cannot run (an ImportError, or a NotImplementedError
    saying "baseline unavailable") a row ``unavailable``, which fails."""
    import torch

    bounded = _bounded()
    if not bounded:
        return []
    from aklr.core.validation.validators.bench import InputSampler
    from aklr.core.validation.validators.bench._measure._contract_workload import ContractWorkload
    from aklr.core.validation.validators.workload_key import WorkloadKey

    rank, ranks = _rank()
    device = _device()
    candidate = candidate or _load_candidate()
    baseline = _contract().baseline
    rows = []
    for schema_json, schema, bounds in bounded:
        for spec in schema.workloads:
            key = WorkloadKey.from_workload(spec)
            case = _case(schema_json, key)
            workload = ContractWorkload.of(schema, key.axes)
            drawn = InputSampler(schema, key.axes).draw_group(0, ranks, device)[rank]
            theirs = workload.assemble_call(
                {n: v.clone() if torch.is_tensor(v) else v for n, v in drawn.items()}, device
            )
            _barrier()
            try:
                produced = dict(baseline.baseline(**theirs) or {})
                _synchronize()
            except (NotImplementedError, ImportError) as error:
                text = _one_line(f"{type(error).__name__}: {error}")
                gone = isinstance(error, ImportError) or UNAVAILABLE in str(error).lower()
                state = "unavailable" if gone else "declined"
                what = "cannot run" if gone else "declines this workload"
                row = {"case": case, "output": "-", "rank": rank, "err": None, "bound": None, "margin": None}
                row |= {"unit": "", "measure": f"{BASELINE_SIDE} {what}: {text}", "passed": not gone}
                rows.append(row | {"state": state})
                continue
            expected = {n: produced[n] if n in produced else theirs.get(n) for n in bounds}
            call = _kernel_call(schema, workload, drawn, device)
            del drawn
            _barrier()
            candidate.run(**call)
            _synchronize()
            check = getattr(workload.contract.reference, "check", None)
            failed = None
            mine = {n: call[n] for n in bounds if call.get(n) is not None}
            given = {n: v for n, v in expected.items() if v is not None}
            if check is not None:
                try:
                    failed = check(mine, given, workload.schema)
                except Exception as error:  # noqa: BLE001 -- a check that cannot read the outputs rejects them
                    failed = {n: f"the check raised {type(error).__name__}: {error}" for n in bounds}
            for name, bound in bounds.items():
                if call.get(name) is None or expected.get(name) is None:
                    continue
                try:
                    row = _bound_margin(bound, call[name], expected[name], BASELINE_SIDE)
                    if not row["passed"] and failed is not None and name not in failed:
                        skipped = _uncompared(check, workload.schema, bound, mine, given, name, failed)
                        if skipped is not None:
                            row = _compared_margin(bound, call[name], expected[name], skipped, BASELINE_SIDE)
                except Exception as error:  # noqa: BLE001 -- shapes or dtypes the bound cannot set side by side
                    row = {"err": None, "bound": None, "margin": None, "unit": "", "passed": False}
                    row["measure"] = _one_line(f"cannot be compared with {BASELINE_SIDE}: {error!r}")
                # the contract's own check decides where the bound could read both (an op's check may read more)
                if failed is not None and row["err"] is not None:
                    row["passed"] = name not in failed
                rows.append({"case": case, "output": name, "rank": rank, **row, "state": "compared"})
            del call, expected, theirs, mine, given
    return rows


def _baseline_check() -> tuple[list[str], list[dict]]:
    """``_baseline_rows`` on each of the op's ranks (the baseline set up as validate's bench sets it): the
    failures (a tensor past its bounds against the baseline, a baseline that cannot run), and a row a case's tensor,
    the least margin of its ranks."""
    ranks = _ranks()
    try:
        if ranks == 1:
            baseline = _contract().baseline
            baseline.setup()
            try:
                rows = _baseline_rows()
            finally:
                baseline.teardown()
        else:
            rows = [row for result in _on_ranks(ranks, "baseline") for row in result["baseline"]]
    except Exception as error:  # noqa: BLE001 -- the check could not run: no verdict to rest on
        return [
            f"baseline_unchecked: the check against the framework's baseline failed: {_one_line(error)}"
        ], []
    failures = []
    for row in rows:
        where = f"{row['case']} rank {row['rank']}" if ranks > 1 else row["case"]
        if row["state"] == "unavailable":
            failures.append(f"{where} baseline_unavailable: {row['measure']}")
        elif not row["passed"]:
            failures.append(
                f"{where} baseline_mismatch: {row['output']} err {row['err']}{row['unit']} against bound "
                f"{row['bound']}{row['unit']} ({row['measure']})"
            )
    compared = [row for row in rows if row["state"] == "compared"]
    others = {(row["case"], row["output"]): row for row in rows if row["state"] != "compared"}
    return list(dict.fromkeys(failures)), _least_margins(compared, ranks) + list(others.values())


def _accuracy_check() -> list[dict]:
    """``_accuracy_rows`` on each of the op's ranks, the rank of the least margin a case's tensor."""
    ranks = _ranks()
    if ranks == 1:
        return _accuracy_rows()
    if not _bounded():
        return []
    per_rank = [result["accuracy"] for result in _on_ranks(ranks, "accuracy")]
    return _least_margins([row for rows in per_rank for row in rows], ranks)


def _least_margins(rows: list[dict], ranks: int) -> list[dict]:
    """A row a case's tensor, in the order first seen: of its ranks' rows, the one of the least margin (a margin
    that is not a number the least; without a margin, the largest error), with the count of ranks."""

    def room(row: dict) -> float:
        # a rank that failed a gate (not bitwise, a slice past the bound) is the one said
        found = row.get("determinism") or {}
        if not found.get("bitwise", True) or found.get("wrong_runs"):
            return -math.inf
        if (row.get("slice") or {}).get("margin", 0.0) < 0:
            return -math.inf
        if row["margin"] is not None:
            return -math.inf if math.isnan(row["margin"]) else row["margin"]
        return -math.inf if math.isnan(row["err"]) else -row["err"]

    least: dict[tuple[str, str], dict] = {}
    for row in rows:
        key = (row["case"], row["output"])
        if key not in least or room(row) < room(least[key]):
            least[key] = row
    return [dict(row, ranks=ranks) for row in least.values()]


def _accuracy_line(row: dict, prefix: str = "accuracy") -> str:
    unit = row.get("unit", "")

    def shown(value) -> str:
        return "-" if value is None else f"{value:.3g}{unit}"

    where = (
        f"; the least margin of {row['ranks']} ranks: rank {row['rank']}" if row.get("ranks", 1) > 1 else ""
    )
    line = (
        f"{prefix}: {row['case']} {row['output']} err {shown(row['err'])} / bound {shown(row['bound'])} / margin "
        f"{shown(row['margin'])} ({row['measure']}{where})"
    )
    piece = row.get("slice")
    if piece:
        line += (
            f"; worst slice {row['output']}[{', '.join(map(str, piece['at']))}] by {piece['by']} (of "
            f"{piece['slices']}): err {shown(piece['err'])} / margin {shown(piece['margin'])}"
        )
        if piece.get("under_whole") is not None:
            line += f", {piece['under_whole']:.3g}{unit} under the whole"
            if piece.get("start_under_whole") is not None:
                line += f" (the start's {piece['start_under_whole']:.3g}{unit})"
    return line + _determinism_note(row.get("determinism"))


def _determinism_note(found: dict | None) -> str:
    """A tensor's runs on the same inputs, said where their bits differ: the verdict (opcheck's stress verdict, once
    the main process gave it), how many elements, where first, the worst row against the first run."""
    if not found or found["bitwise"]:
        return ""
    note = f"; {found.get('verdict', 'not bitwise')} over {found['runs']} runs: {found['differ']} of {found['of']} "
    note += f"elements differ, first at {found['first']}"
    if found.get("wrong_runs"):
        note += f", {found['wrong_runs']} run(s) past the contract's bound"
    if found.get("worst_db") is not None:
        note += f"; worst row {found['worst_db']:.1f} dB from run 1"
        if found.get("start_db") is not None:
            note += f" (the start's {found['start_db']:.1f} dB)"
    return note


def _stress():
    """opcheck (fuse_kernel.opcheck, the tree's under HARNESS_SCRIPTS): its stress verdict, one rule for the forge's
    check and opcheck's --stress."""
    if str(HARNESS_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(HARNESS_SCRIPTS))
    from fuse_kernel import opcheck

    return opcheck


def _start_rows() -> dict:
    """{(case, tensor): its row} of prepare's check of the starting kernel, kept in START_ACCURACY."""
    try:
        kept = json.loads(START_ACCURACY.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {
        (row["case"], row["output"]): row for row in kept.get("rows", []) if "case" in row and "output" in row
    }


def _drift(row: dict, start: dict) -> str | None:
    """A worst slice further under the whole than the start's at the same case by more than SLICE_DRIFT_DB (an SQNR
    bound's): the failure, else None. The slice gets `start_under_whole` and `drift`; with no slice reading of the
    start there, `drift_note` instead (said, not judged)."""
    piece = row.get("slice")
    if not SLICE_GATE or not SLICE_DRIFT_DB or not piece or piece.get("under_whole") is None:
        return None
    before = (start.get((row["case"], row["output"])) or {}).get("slice") or {}
    under = before.get("under_whole")
    if under is None and before.get("err") == math.inf:
        under = 0.0  # the start exact there, every slice and the whole alike
    if under is None:
        piece["drift_note"] = "the start's worst slice not recorded: not judged"
        return None
    drift = piece["under_whole"] - under
    piece |= {"start_under_whole": under, "drift": drift}
    if drift <= SLICE_DRIFT_DB:
        return None
    where = f" rank {row['rank']}" if row.get("ranks", 1) > 1 else ""
    return (
        f"{row['case']}{where} slice_drift: {row['output']}[{', '.join(map(str, piece['at']))}] worst slice "
        f"{piece['under_whole']:.3g} dB under the whole, {drift:.3g} dB further under the whole than the start's "
        f"({under:.3g} dB), over the {SLICE_DRIFT_DB:g} dB allowed: a row apart from the rest, as a "
        "race writes one"
    )


def _accuracy_failures(rows: list[dict], first: bool) -> list[str]:
    """The gates on the accuracy rows against the reference. Bits: opcheck's stress verdict on the repeats (the runs
    whose bits differ, those the contract fails, the worst row against the first run) with the start's at the case
    (whether its bits held, none for the start itself nor with ALLOW_NONDETERMINISTIC; its worst row where they did
    not): FAIL is `nondeterministic`. Slices: with the slice gate, a slice past the bound is `slice_mismatch`, and under an SQNR
    bound a worst slice SLICE_DRIFT_DB further under the whole than the start's is `slice_drift` (_drift). Each
    row's determinism gets its verdict and whether it passed."""
    # the schema's own word (compare.determinism "bounded", as --stress reads it) or prepare's flag: no start's bits
    allowed = ALLOW_NONDETERMINISTIC or (rows and _determinism() == "bounded")
    start = {} if first else _start_rows()
    failures = []
    for row in rows:
        found = row.get("determinism")
        where = f" rank {row['rank']}" if row.get("ranks", 1) > 1 else ""
        if found:
            key = (row["case"], row["output"])
            # the start's bits there: held (the same every run), or its worst row against its first run
            before = (start.get(key) or {}).get("determinism") or {}
            held = before.get("bitwise") is True and not allowed
            start_db = before.get("worst_db") if before.get("bitwise") is False else None
            worst = found["worst_db"] if found.get("worst_db") is not None else math.inf
            counts = {"repeats": found["differ_runs"], "wrong": found["wrong_runs"], "worst dB": worst}
            verdict = _stress().stress_verdict(counts, held, start_db)
            ok = not verdict.startswith("FAIL")
            found |= {"verdict": verdict, "passed": ok, "start_db": start_db}
            if not ok:
                differed = any(
                    _stress().differing(counts).values()
                )  # stress's reading of the calls that differed
                why = (
                    ""
                    if before or first or allowed or not differed
                    else " (the start's bits not recorded here)"
                )
                note = _determinism_note(found).removeprefix("; ")
                failures.append(f"{row['case']}{where} nondeterministic: {row['output']} {note}{why}")
        piece = row.get("slice")
        if SLICE_GATE and piece and piece["margin"] < 0:
            unit = piece["unit"]
            failures.append(
                f"{row['case']}{where} slice_mismatch: {row['output']}[{', '.join(map(str, piece['at']))}] err "
                f"{piece['err']:.3g}{unit} against bound {piece['bound']:.3g}{unit}, the worst of {piece['slices']} "
                f"slices by {piece['by']} (the whole tensor: err {row['err']:.3g}{unit})"
            )
        if not first and (drifted := _drift(row, start)):
            failures.append(drifted)
    return failures


def _shrank(start, now) -> bool:
    """Whether a margin is under half the starting kernel's, which had room: from infinity, any finite margin is."""
    return start is not None and now is not None and start > 0 and now < start / 2


def _against_start(rows: list[dict], first: bool, note: str = "") -> dict:
    """The first check's rows (prepare's, of the starting kernel) kept beside the workspace with its digest; on a
    later check, an ``accuracy_margin`` line for each case's tensor whose margin shrank under half the kept one.
    -> {(case, output): the start's margin} of those that shrank."""
    if first:
        kept = {"kernel_sha256": _sources_digest(), "rows": rows}
        if note:
            kept["not_measured"] = note
        pending = START_ACCURACY.with_suffix(".tmp")
        try:
            pending.write_text(json.dumps(kept, indent=1) + "\n", encoding="utf-8")
            pending.replace(START_ACCURACY)
        except OSError as error:
            print(f"accuracy: the starting kernel's margins not kept: {_one_line(error)}")
        return {}
    try:
        kept = json.loads(START_ACCURACY.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    start = {(row["case"], row["output"]): row for row in kept.get("rows", [])}
    shrank = {}
    for row in rows:
        before = start.get((row["case"], row["output"]))
        if before is not None and _shrank(before.get("margin"), row["margin"]):
            shrank[(row["case"], row["output"])] = before["margin"]
            print(
                f"accuracy_margin: {row['case']} {row['output']} shrank from {before['margin']:.3g} to "
                f"{row['margin']:.3g}{row.get('unit', '')}"
            )
    return shrank


def _workspace_head() -> str:
    """The workspace's git HEAD (KernelForge commits each kept round there), or "" outside a repository."""
    try:
        done = subprocess.run(
            ["git", "-C", str(WORKSPACE), "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""


def _log_check(
    first: bool, allclose: bool, rows: list[dict], baseline_rows: list[dict], shrank: dict, note: str
):
    """This check appended to ACCURACY_LOG in one write (parallel lanes append to the same file): its "check"
    record, then a "row" record a case's tensor."""
    stamp = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "start" if first else "check",
        "head": _workspace_head(),
        "kernel_sha256": _sources_digest(),
        "allclose": allclose,
    }
    check = {"type": "check", **stamp, "rows": len(rows), "baseline_rows": len(baseline_rows)}
    records = [check | ({"not_measured": note} if note else {})]
    fields = (
        "case",
        "output",
        "err",
        "bound",
        "margin",
        "unit",
        "measure",
        "passed",
        "rank",
        "ranks",
        "state",
    )
    for against, its in (("reference", rows), ("baseline", baseline_rows)):
        for row in its:
            record = {"type": "row", **stamp, "against": against}
            record |= {k: row[k].strip() if k == "unit" else row[k] for k in fields if k in row}
            if against == "reference" and "#served" in row["case"]:
                record["against"] = "served"  # its measure: the starting kernel on serving's inputs
            if against != "baseline":
                key = (row["case"], row["output"])
                record |= {"shrank": key in shrank} | ({"start_margin": shrank[key]} if key in shrank else {})
            piece = row.get("slice")
            if piece:  # the worst slice by rows (and heads): its index, err, bound and margin
                record["slice"] = {**piece, "unit": piece["unit"].strip()}
            if row.get("determinism"):  # the same inputs again: the same bits, or where they first differ
                record["determinism"] = row["determinism"]
            records.append(record)
    text = "".join(json.dumps(r, default=str) + "\n" for r in records)
    try:
        fd = os.open(ACCURACY_LOG, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, text.encode("utf-8"))
        finally:
            os.close(fd)
    except OSError as error:
        print(f"accuracy: the check's rows not logged to {ACCURACY_LOG.name}: {_one_line(error)}")


def _run_correctness() -> int:
    """Report AKLR's findings per workload; KernelForge gates on ``allclose``, which holds only when AKLR passes
    every workload (and, with serving's inputs, the candidate agrees with the starting kernel on each set). AKLR
    passes or fails each output under its error bound and reports no SNR: on a kernel AKLR passes everywhere, the
    driver measures each case's bounded tensors against the contract's reference itself, by the bounds' own compare,
    whole and slice by slice, runs the candidate again on the same inputs, and compares the margins with the
    starting kernel's. Bits that differ where the start's held, or a slice past the bound, fail the candidate
    (_accuracy_failures); a margin shrunk from the start's is a warning. A measure that cannot run is said and
    leaves the verdict. Every check is appended to ACCURACY_LOG too, its verdict and rows, as KernelForge keeps no
    driver's stdout.
    """
    if MAX_LAUNCHES:
        _keep_starting_digest()
    first = not START_ACCURACY.is_file()
    outcomes = _outcomes(_report())
    for case_id, outcome in outcomes.items():
        if outcome["incorrect"]:
            line = f"aklr_findings: {case_id} {' '.join(sorted(set(outcome['incorrect'])))}"
            if {NOT_COMPARED, NOT_AUDITED} & set(outcome["incorrect"]) and outcome.get("other"):
                line += f" ({'; '.join(sorted(set(outcome['other'])))})"
            print(line)
    passed = [not outcome["incorrect"] for outcome in outcomes.values()]
    validated = bool(passed) and all(passed)
    served_rows: list[dict] = []
    if passed and all(passed) and MAX_LAUNCHES:
        over = _launch_failures()
        if over and _is_starting_kernel():
            # the cap binds the candidates: a task whose start is the framework's own two launches, made one by the
            # loop, starts over it
            for failure in over:
                print(f"launches: {failure} (the starting kernel: allowed, its candidates are held to it)")
        else:
            for failure in over:
                print(f"aklr_findings: {failure}")
            passed.append(not over)
    if passed and all(passed) and _served_payload():
        served, served_rows = _served_check()
        for failure in served:
            print(f"aklr_findings: served routes: {failure}")
        passed.append(not served)
    baseline_rows: list[dict] = []
    if passed and all(passed) and BASELINE_GATE and getattr(_contract().baseline, "framework_call", False):
        against, baseline_rows = _baseline_check()
        for failure in against:
            print(f"aklr_findings: {failure}")
        passed.append(not against)
    rows, note = [], ""
    if validated:
        try:
            rows = _accuracy_check()
        except Exception as error:  # noqa: BLE001 -- a measure that cannot run: said, the verdict left as it is
            note = _one_line(f"{type(error).__name__}: {error}")
        against = _accuracy_failures(rows, first)
        for failure in against:
            print(f"aklr_findings: {failure}")
        passed.append(not against)
    print(f"allclose: {bool(passed) and all(passed)}")
    for row in baseline_rows:
        print(_accuracy_line(row, "baseline_accuracy"))
    if note:
        print(f"accuracy: not measured: {note}")
    if any((row.get("slice") or {}).get("drift_note") for row in rows):
        print(
            "slice_drift: not judged: the start's worst slices are not recorded (an older start_accuracy.json)"
        )
    sys.stdout.flush()
    rows += served_rows
    for row in rows:
        print(_accuracy_line(row))
    shrank = _against_start(rows, first, note)
    _log_check(first, bool(passed) and all(passed), rows, baseline_rows, shrank, note)
    return 0


def _graph_kernel_nodes(graph) -> int:
    """The kernel nodes of a captured CUDA/HIP graph (torch's CUDAGraph made with keep_graph=True): the launches
    one replay makes, memset and copy nodes apart."""
    import ctypes

    import torch

    if torch.version.hip is not None:
        lib, prefix, kernel_type = ctypes.CDLL("libamdhip64.so"), "hip", 0
    else:
        lib, prefix, kernel_type = ctypes.CDLL("libcudart.so"), "cuda", 0
    handle = ctypes.c_void_p(graph.raw_cuda_graph())
    count = ctypes.c_size_t(0)
    getattr(lib, f"{prefix}GraphGetNodes")(handle, None, ctypes.byref(count))
    nodes = (ctypes.c_void_p * count.value)()
    getattr(lib, f"{prefix}GraphGetNodes")(handle, nodes, ctypes.byref(count))
    kinds = []
    for node in nodes[: count.value]:
        kind = ctypes.c_int(-1)
        getattr(lib, f"{prefix}GraphNodeGetType")(ctypes.c_void_p(node), ctypes.byref(kind))
        kinds.append(kind.value)
    return sum(kind == kernel_type for kind in kinds)


def _count_launches(call_once) -> int:
    """The kernels one call launches: the call captured in a graph, once warm, and its kernel nodes counted."""
    import torch

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        call_once()  # a JIT build or a per-tensor cache fills here, not in the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph, stream=stream):
        call_once()
    torch.cuda.synchronize()
    return _graph_kernel_nodes(graph)


def _launches(candidate=None) -> dict[str, int]:
    """Per workload (its first case: a workload's served sets launch alike), the kernels one call launches."""
    candidate = candidate or _load_candidate()
    counted, seen = {}, set()
    for case_id, call in _calls(_device()).items():
        workload = case_id.split("#served")[0]
        if workload in seen:
            continue
        seen.add(workload)
        _barrier()
        counted[case_id] = _count_launches(lambda call=call: candidate.run(**call))
    return counted


def _sources_digest() -> str:
    return hashlib.sha256(json.dumps(sorted(kernel_sources().items())).encode()).hexdigest()


def _keep_starting_digest() -> None:
    """The first correctness check is prepare's, of the starting kernel: its sources' digest kept beside the
    workspace, once."""
    kept = WORKSPACE.parent / "start_kernel.sha256"
    if not kept.is_file():
        kept.write_text(_sources_digest())


def _is_starting_kernel() -> bool:
    """Whether the kernel is the task's starting kernel, by the digest prepare's check kept."""
    kept = WORKSPACE.parent / "start_kernel.sha256"
    return kept.is_file() and kept.read_text().strip() == _sources_digest()


def _launch_failures() -> list[str]:
    """The workloads whose call launches more kernels than MAX_LAUNCHES; on an op of several ranks, any rank's."""
    ranks = _ranks()
    try:
        per_rank = [_launches()] if ranks == 1 else [r["launches"] for r in _on_ranks(ranks, "launches")]
    except RanksFailed as error:
        return [f"launches: the count failed on its ranks: {_one_line(error)}"]
    failures = []
    for case_id in per_rank[0]:
        most = max(counts[case_id] for counts in per_rank)
        print(f"launches: {case_id} {most} (at most {MAX_LAUNCHES})")
        if most > MAX_LAUNCHES:
            failures.append(f"{case_id} launches {most} kernels a call, over the task's {MAX_LAUNCHES}")
    return failures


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
    _aklr()
    from aklr.core.platform import env

    serving = env.AKLR_MIN_SPEEDUP
    # At or below zero AKLR serves every workload it did not fail: there is no bar to mark.
    if serving > 0:
        payload["serving_speedup"] = serving
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


def _contract():
    """The schema's contract as AKLR registers it."""
    registry, *_ = _aklr()
    return registry.get(json.loads(_candidate_text()[0])["contract_id"])


def _aklr_timer():
    """AKLR's graph timer as validate's bench reads it: the profile of the contract's baseline (on an op of several
    ranks, every rank starts each call together and reads the slowest rank's time)."""
    return _contract().baseline.profile


def _measure_candidate(
    warmup: int, rounds: int, only: str = "", candidate=None, spent: dict | None = None
) -> dict[str, float]:
    """Per workload, the candidate's median time over ``rounds`` readings of AKLR's graph timer on the call
    validate's bench times; in a rank's process, on that rank's share, the ranks starting each workload together.
    ``only``: one case (KernelForge's --bench-case), or a workload's every served set. ``spent`` gets each case's
    wall seconds."""
    _aklr()
    # Importing it loads AKLR's kernel tracer, which attributes graph replays only on queues created after it.
    import aklr.core.utils.testing  # noqa: F401

    profile = _aklr_timer()
    candidate = candidate or _load_candidate()
    calls = _calls(_device())
    if only:
        calls = {
            case: call for case, call in calls.items() if case == only or case.split("#served")[0] == only
        }
        if not calls:
            raise SystemExit(f"--bench-case {only}: no such case")
    sets = {}
    for case_id in calls:
        if "#served" in case_id:
            workload = case_id.split("#served")[0]
            sets[workload] = sets.get(workload, 0) + 1
    fixed = int(os.environ.get("FORGE_SERVED_ROUNDS") or 0)
    times = {}
    for index, (case_id, call) in enumerate(calls.items()):
        began = time.time()
        readings_of = rounds
        if "#served" in case_id:
            share = -(-rounds // sets[case_id.split("#served")[0]])
            readings_of = fixed or max(SERVED_MIN_ROUNDS, share)

        def call_once(call=call) -> None:
            candidate.run(**call)

        _barrier()
        # At least once, as a model's warm-up does: a per-tensor cache fills here, not in a timed graph.
        for _ in range(max(1, warmup)):
            call_once()
        _synchronize()
        if index == 0:
            profile(call_once)  # the process's first profile, not recorded
        readings = [profile(call_once) for _ in range(readings_of)]
        times[case_id] = statistics.median(readings)
        if spent is not None:
            spent[case_id] = time.time() - began
    return times


def _measure_on_ranks(ranks: int, warmup: int, rounds: int, only: str = "") -> dict[str, float]:
    """Per workload, the slowest rank's median: the ranks' medians, each on its own share, as `rank_ms` lines on
    stderr."""
    per_rank = [result["times"] for result in _on_ranks(ranks, "bench", warmup, rounds, only)]
    for case_id in per_rank[0]:
        print(f"rank_ms: {case_id} {' '.join(f'{t[case_id]:.6f}' for t in per_rank)}", file=sys.stderr)
    return {case_id: max(t[case_id] for t in per_rank) for case_id in per_rank[0]}


def _run_bench(warmup: int, iterations: int, only: str = "") -> int:
    """Emit one ``case_ms`` line per workload plus the suite aggregate."""
    ranks = _ranks()
    mismatch = _served_mismatch(ranks)
    if mismatch:
        raise SystemExit("served inputs: " + "; ".join(mismatch))
    rounds = max(1, iterations)
    times = (
        _measure_candidate(warmup, rounds, only)
        if ranks == 1
        else _measure_on_ranks(ranks, warmup, rounds, only)
    )
    for case_id, milliseconds in times.items():
        print(f"case_ms: {case_id} {milliseconds:.6f}")
    # A schema is served workload by workload, but the loop reads one aggregate: the whole set's time.
    print(f"median_ms: {sum(times.values()):.6f}")
    return 0


def _ranks() -> int:
    """How many ranks call the op together, one a device: the contract's ``ranks`` at the schema's workloads, as
    validate's bench reads it; 1 for an op of one device."""
    registry, *_ = _aklr()
    from aklr.core.validation.validators.bench._measure._contract_workload import ContractWorkload
    from aklr.core.validation.validators.workload_key import WorkloadKey

    schema = registry.parse_schema(_candidate_text()[0].encode(), str(SCHEMA_JSON))
    return ContractWorkload.of(schema, WorkloadKey.from_workload(schema.workloads[0]).axes).ranks


def _rank() -> tuple[int, int]:
    """This process's rank and its group's size; (0, 1) outside a process group."""
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def _barrier() -> None:
    """In a group of several ranks, wait for every rank."""
    import torch.distributed as dist

    if _rank()[1] > 1:
        dist.barrier()


def _device() -> str:
    """Where the calls run: the GPU, a rank's own in its process; the CPU only where torch sees no GPU."""
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _synchronize() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


class RanksFailed(RuntimeError):
    """A rank's process failed; the others were ended with it."""


def _on_ranks(ranks: int, mode: str, *args) -> list[dict]:
    """``mode``'s work (``_rank_work``) on each of ``ranks`` processes, their results in rank order. The processes
    are spawned, each starting its own runtime on device ``rank`` of those visible, and join one process group as
    validate's ranks do: gloo for the CPU, nccl for the GPU, at a file rendezvous in a new directory every rank sees.
    A rank that fails ends the others, which would wait on it in a collective; the first to fail is named first.
    KernelForge's SIGUSR1 to a driver that outruns its timeout goes on to every rank, whose stacks say where it hung.
    """
    # Not under KernelForge's graph probe (GRAPH_PROBE_OUT, its preflight): the probe counts the replays of the
    # driver's own processes, and a pool's ranks are not among them
    if (
        mode in POOLED_MODES
        and os.environ.get("FORGE_RANKS_POOL") == "1"
        and not os.environ.get("GRAPH_PROBE_OUT")
    ):
        return _pool_request(ranks, mode, args)
    import multiprocessing
    import multiprocessing.connection
    import shutil
    import tempfile

    import torch

    if torch.cuda.is_available() and torch.cuda.device_count() < ranks:
        raise RanksFailed(
            f"the op runs on {ranks} ranks, one a device; {torch.cuda.device_count()} are visible"
        )
    directory = Path(tempfile.mkdtemp(prefix="forge_ranks_"))
    context = multiprocessing.get_context("spawn")
    processes = [
        context.Process(
            target=_rank_main, args=(rank, ranks, str(directory), mode, args), name=f"forge-rank{rank}"
        )
        for rank in range(ranks)
    ]

    def dump_every_rank(signum, frame) -> None:
        faulthandler.dump_traceback(all_threads=True)
        for process in processes:
            if process.pid is not None and process.is_alive():
                os.kill(process.pid, signal.SIGUSR1)

    signal.signal(signal.SIGUSR1, dump_every_rank)
    failed = []
    try:
        for process in processes:
            process.start()
        pending = {process.sentinel: rank for rank, process in enumerate(processes)}
        while pending:
            for sentinel in multiprocessing.connection.wait(list(pending)):
                rank = pending.pop(sentinel)
                processes[rank].join()
                if processes[rank].exitcode and not failed:
                    failed.append(rank)
                    for other in pending.values():
                        processes[other].kill()
        errors = {
            rank: (directory / f"rank{rank}.error").read_text(encoding="utf-8")
            for rank in sorted(range(ranks), key=lambda r: r not in failed)
            if (directory / f"rank{rank}.error").is_file()
        }
        if failed:
            raise RanksFailed(
                "\n".join(f"rank {rank} failed:\n{text}" for rank, text in errors.items())
                or "exit codes " + ", ".join(f"rank {r}: {p.exitcode}" for r, p in enumerate(processes))
            )
        return [json.loads((directory / f"rank{rank}.json").read_text()) for rank in range(ranks)]
    finally:
        for process in processes:
            if process.is_alive():
                process.kill()
                process.join()
        shutil.rmtree(directory, ignore_errors=True)
        faulthandler.register(signal.SIGUSR1, all_threads=True)


def _pool_pids(ranks: int) -> list[int] | None:
    """The pool's rank processes, when it has ``ranks`` of them alive; None otherwise."""
    try:
        if int((RANK_POOL / "ranks").read_text()) != ranks:
            return None
        pids = [int((RANK_POOL / f"rank{rank}.pid").read_text()) for rank in range(ranks)]
        for pid in pids:
            os.kill(pid, 0)
            # a rank that ended is a zombie where nothing reaps the orphans (a container without an init)
            if Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z":
                return None
    except (OSError, ValueError, IndexError):
        return None
    return pids


def _pool_end() -> None:
    """End the pool's rank processes, each its own session, and clear its directory."""
    import shutil

    for path in RANK_POOL.glob("rank*.pid"):
        try:
            os.killpg(int(path.read_text()), signal.SIGKILL)
        except (OSError, ValueError):
            pass
    shutil.rmtree(RANK_POOL, ignore_errors=True)


def _pool_start(ranks: int) -> None:
    """A pool of ``ranks`` rank processes, each in a session of its own: they outlive this call."""
    _pool_end()
    RANK_POOL.mkdir(parents=True)
    (RANK_POOL / "ranks").write_text(str(ranks))
    for rank in range(ranks):
        with open(RANK_POOL / f"rank{rank}.log", "w") as log:
            subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "--rank-pool", str(rank), str(ranks)],
                cwd=WORKSPACE,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
    deadline = time.time() + 60
    while _pool_pids(ranks) is None:  # each rank's pid, written first thing; joining the group takes longer
        if time.time() > deadline:
            _pool_end()
            raise RanksFailed(f"the pool's {ranks} ranks did not start in a minute")
        time.sleep(0.1)


def _pool_request(ranks: int, mode: str, args: tuple) -> list[dict]:
    """``mode``'s work on the pool's ranks (started where none is alive), their results in rank order. The pool answers
    one request at a time, and a workspace and the worktree beside it share it: callers take turns on a lock file
    beside the pool's directory (which an ended pool removes), so a request is never written over another's."""
    import fcntl

    with open(RANK_POOL.parent / "rank_pool.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _pool_request_locked(ranks, mode, args)


def _pool_request_locked(ranks: int, mode: str, args: tuple) -> list[dict]:
    if _pool_pids(ranks) is None:
        _pool_start(ranks)
    pids = _pool_pids(ranks) or []

    def dump_every_rank(signum, frame) -> None:
        faulthandler.dump_traceback(all_threads=True)
        for pid in pids:
            try:
                os.kill(pid, signal.SIGUSR1)
            except OSError:
                pass

    signal.signal(signal.SIGUSR1, dump_every_rank)
    number = int((RANK_POOL / "next").read_text()) + 1 if (RANK_POOL / "next").is_file() else 1
    (RANK_POOL / "next").write_text(str(number))
    pending = RANK_POOL / "request.tmp"
    # the workspace to time is this driver's: KernelForge times the paired incumbent from a worktree beside the
    # workspace, whose driver finds the same pool
    pending.write_text(
        json.dumps({"id": number, "mode": mode, "args": list(args), "workspace": str(WORKSPACE)})
    )
    pending.replace(RANK_POOL / "request.json")
    deadline = time.time() + float(os.environ.get("FORGE_RANKS_TIMEOUT", "1800"))
    try:
        while True:
            errors = {
                rank: path.read_text(encoding="utf-8")
                for rank in range(ranks)
                if (path := RANK_POOL / f"rank{rank}.{number}.error").is_file()
            }
            if errors:
                _pool_end()
                raise RanksFailed("\n".join(f"rank {rank} failed:\n{text}" for rank, text in errors.items()))
            results = [RANK_POOL / f"rank{rank}.{number}.json" for rank in range(ranks)]
            if all(path.is_file() for path in results):
                out = [json.loads(path.read_text()) for path in results]
                for path in results:
                    path.unlink(missing_ok=True)
                return out
            if _pool_pids(ranks) is None:
                logs = " ".join(str(RANK_POOL / f"rank{rank}.log") for rank in range(ranks))
                _pool_end()
                raise RanksFailed(f"a rank of the pool exited before it answered ({logs})")
            if time.time() > deadline:
                _pool_end()
                raise RanksFailed("the pool did not answer within FORGE_RANKS_TIMEOUT: ended it")
            time.sleep(0.1)
    finally:
        faulthandler.register(signal.SIGUSR1, all_threads=True)


def _pool_main(rank: int, ranks: int) -> int:
    """A pool's rank: join the group and set the op up once, then answer each request in turn, until idle
    FORGE_RANKS_IDLE seconds or told to stop. A request names the workspace to time (the candidate's, or the paired
    incumbent's worktree): its kernel is imported once a version of its sources and kept (the incumbent, timed beside
    every candidate and in the noise floor's pairs, is not imported again), the calls built for the first request.
    Each request's import and cases are timed in the rank's log. A request that raises is written for the caller and
    ends the rank: its peers would wait on it in a collective."""
    import shutil

    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(ranks), FORGE_RANK_POOLED="1")
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    (RANK_POOL / f"rank{rank}.pid").write_text(str(os.getpid()))
    # the candidate's bytecode where no other process writes it, cleared for each request: a kernel edited twice in a
    # second of the same size would otherwise import as its last version
    sys.pycache_prefix = str(RANK_POOL / f"pycache{rank}")
    import torch
    import torch.distributed as dist

    _aklr()
    import aklr.core.utils.testing  # noqa: F401 -- the timer's tracer before the first queue

    device = None
    if torch.cuda.is_available():
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    dist.init_process_group(
        "cpu:gloo,cuda:nccl" if device is not None else "gloo",
        init_method=f"file://{RANK_POOL / 'rendezvous'}",
        rank=rank,
        world_size=ranks,
        device_id=device,
    )
    _contract().baseline.setup()
    idle = float(os.environ.get("FORGE_RANKS_IDLE", "1200"))
    seen, since = 0, time.time()
    modules: dict[str, object] = {}  # a module a version of the kernel's sources
    while not (RANK_POOL / "stop").exists() and time.time() - since < idle:
        try:
            request = json.loads((RANK_POOL / "request.json").read_text())
        except (OSError, ValueError):
            request = {"id": seen}
        if request["id"] <= seen:
            time.sleep(0.1)
            continue
        seen = request["id"]
        try:
            began = time.time()
            workspace = Path(request.get("workspace") or WORKSPACE)
            digest = hashlib.sha256(
                json.dumps(sorted(kernel_sources(workspace).items())).encode()
            ).hexdigest()[:16]
            reused = digest in modules
            if reused:
                modules[digest] = modules.pop(digest)  # the last used last: the oldest goes first
            else:
                shutil.rmtree(sys.pycache_prefix, ignore_errors=True)
                importlib.invalidate_caches()
                modules[digest] = _load_candidate(workspace, f"_{digest}")
                while len(modules) > POOL_MODULES:
                    modules.pop(next(iter(modules)))
            imported = time.time() - began
            spent: dict[str, float] = {}
            if request["mode"] == "bench":
                result = {
                    "times": _measure_candidate(*request["args"], candidate=modules[digest], spent=spent)
                }
            elif request["mode"] == "accuracy":
                result = {"accuracy": _accuracy_rows(candidate=modules[digest])}
            elif request["mode"] == "baseline":
                result = {"baseline": _baseline_rows(candidate=modules[digest])}
            else:
                result = {"served": _served_errors(candidate=modules[digest])}
            _barrier()
            slowest = max(spent, key=spent.get) if spent else "-"
            print(
                f"{time.strftime('%H:%M:%S')} request {seen} {request['mode']} {workspace.name} {digest}: import "
                f"{imported:.1f} s ({'kept' if reused else 'new'}), cases {sum(spent.values()):.1f} s over "
                f"{len(spent)} (slowest {slowest} {spent.get(slowest, 0):.1f} s), all {time.time() - began:.1f} s",
                flush=True,
            )
        except BaseException:  # noqa: BLE001 -- the caller reports it and ends the pool
            (RANK_POOL / f"rank{rank}.{seen}.error").write_text(traceback.format_exc(), encoding="utf-8")
            os._exit(1)
        done = RANK_POOL / f"rank{rank}.{seen}.tmp"
        done.write_text(json.dumps(result), encoding="utf-8")
        done.replace(RANK_POOL / f"rank{rank}.{seen}.json")
        since = time.time()
    os._exit(0)


def _end_with_launcher(directory: str) -> None:
    """End this rank once the process that launched it is gone: a collective would wait on its peers for good. The
    launcher's rendezvous directory goes with it."""
    import multiprocessing
    import multiprocessing.connection
    import shutil

    launcher = multiprocessing.parent_process()
    if launcher is not None:
        multiprocessing.connection.wait([launcher.sentinel])
        shutil.rmtree(directory, ignore_errors=True)
        os._exit(1)


def _rank_main(rank: int, ranks: int, directory: str, mode: str, args: tuple) -> None:
    """A rank's process: its result, or the error it raised, written for the launcher to read. RANK, LOCAL_RANK and
    WORLD_SIZE are set as torchrun sets them, for whatever reads them (KernelForge's probes among them)."""
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(ranks))
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    threading.Thread(
        target=_end_with_launcher, args=(directory,), name="forge-rank-launcher-watch", daemon=True
    ).start()
    out = Path(directory)
    try:
        result = _rank_work(rank, ranks, out, mode, args)
    except BaseException:  # noqa: BLE001 -- the launcher reports it and ends the other ranks
        (out / f"rank{rank}.error").write_text(traceback.format_exc(), encoding="utf-8")
        raise SystemExit(1) from None
    (out / f"rank{rank}.json").write_text(json.dumps(result), encoding="utf-8")


def _rank_work(rank: int, ranks: int, directory: Path, mode: str, args: tuple) -> dict:
    """In rank ``rank``'s process: join the group, set the op up as validate's bench does, and do ``mode``'s work:
    ``bench`` times each case (``times``), ``served`` checks each served set (``served``), ``accuracy`` measures each
    case against the contract's reference (``accuracy``), ``baseline`` compares each case's outputs with the baseline's
    (``baseline``), ``launches`` counts the kernels one call launches a workload (``launches``), ``profile`` runs one
    workload (the largest, or the case asked for)."""
    import torch
    import torch.distributed as dist

    _aklr()
    if mode != "profile":
        # validate's ranks load the timer's tracer before their first queue, as the single-process bench does
        import aklr.core.utils.testing  # noqa: F401
    device = None
    if torch.cuda.is_available():
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    dist.init_process_group(
        "cpu:gloo,cuda:nccl" if device is not None else "gloo",
        init_method=f"file://{directory / 'rendezvous'}",
        rank=rank,
        world_size=ranks,
        device_id=device,
    )
    baseline = _contract().baseline
    baseline.setup()
    if mode == "bench":
        result = {"times": _measure_candidate(*args)}
    elif mode == "served":
        result = {"served": _served_errors()}
    elif mode == "accuracy":
        result = {"accuracy": _accuracy_rows()}
    elif mode == "baseline":
        result = {"baseline": _baseline_rows()}
    elif mode == "launches":
        result = {"launches": _launches()}
    else:
        _profile_case(*args)
        result = {}
    _barrier()
    baseline.teardown()
    dist.destroy_process_group()
    return result


def _calls(device: str) -> dict[str, dict]:
    """Per workload, by its key's text, the call validate's bench times, on the inputs of its first trial, built
    by AKLR's own bench code: inputs from another draw describe a call nobody scores. The call holds the schema's
    call keys only, as AKLR's builder hands the kernel: an api call also carries API parameters an attr hides from
    the kernel. The outputs dispatch would allocate are allocated here, since the candidate is called directly. In a
    rank's process the call is that rank's: its share of the trial's draw for the group, and of each served set.
    """
    registry, *_ = _aklr()
    from aklr.core.validation.validators.bench import InputSampler
    from aklr.core.validation.validators.bench._measure._contract_workload import ContractWorkload
    from aklr.core.validation.validators.workload_key import WorkloadKey

    if _POOLED_CALLS.get("device") == str(device):
        return _POOLED_CALLS["calls"]
    rank, ranks = _rank()
    calls = {}
    for schema_json in SCHEMA_JSONS:
        text, _ = _candidate_text(schema_json)
        schema = registry.parse_schema(text.encode(), str(schema_json))
        for spec in schema.workloads:
            key = WorkloadKey.from_workload(spec)
            workload = ContractWorkload.of(schema, key.axes)
            drawn = InputSampler(schema, key.axes).draw_group(0, ranks, device)[rank]
            calls[_case(schema_json, key)] = _kernel_call(schema, workload, drawn, device)
    calls = _with_served(calls, _served_sets(rank))
    if os.environ.get("FORGE_RANK_POOLED") == "1":
        _POOLED_CALLS.update(device=str(device), calls=calls)
    return calls


def _kernel_call(schema, workload, drawn: dict, device: str) -> dict:
    """The kernel's call on ``drawn``, a draw's inputs: the schema's call keys only, and the outputs dispatch would
    allocate."""
    import torch

    from aklr.core.contract import semantics

    assembled = workload.assemble_call(drawn, device)
    call = {name: assembled[name] for name in schema.kernel_call_keys if name in assembled}
    for name in workload.contract.allocated_outputs:
        call[name] = torch.empty(
            workload.contract.storage_shape_of(name, workload.point),
            dtype=semantics.torch_dtypes(workload.point.dtypes[name])[0],
            device=device,
        )
    return call


def _with_served(calls: dict[str, dict], sets: dict) -> dict[str, dict]:
    """Each workload with served sets as those sets, `<workload>#served<i>`, the contract's draw with serving's
    inputs in place (an input of another shape is left as drawn); the others as they are."""
    out = {}
    for case_id, call in calls.items():
        if not sets.get(case_id):
            out[case_id] = call
            continue
        for index, inputs in enumerate(sets[case_id]):
            case = dict(call)
            for name, tensor in inputs.items():
                if name in case and tuple(tensor.shape) == tuple(case[name].shape):
                    case[name] = tensor.to(device=case[name].device, dtype=case[name].dtype)
            out[f"{case_id}#served{index}"] = case
    return out


def _load_candidate(workspace: Path = WORKSPACE, tag: str = ""):
    """``kernel.py`` imported as AKLR's builder imports a kernel of the language: a module of a package over the
    workspace, so that its relative imports find the files beside it, named with the builder's prefix and, for
    FlyDSL, behind AKLR's launch cache. The candidate is then launched as validate and serving launch it: on
    FlyDSL's own path a kernel of a few microseconds reads up to 6% off validate's time, either way. ``tag`` names
    the package apart (a pool's rank keeps a module per version of the sources)."""
    _aklr()
    from aklr.core.runtime.builder.builder import KERNEL_PACKAGE_PREFIX

    if LANGUAGE == "flydsl" and importlib.util.find_spec("flydsl") is not None:
        from aklr.core.jit import flydsl_cache

        flydsl_cache.install()
    package_name = f"{KERNEL_PACKAGE_PREFIX}{LANGUAGE}_{CANDIDATE_PACKAGE}{tag}"
    for name in [n for n in sys.modules if f"{n}.".startswith(f"{package_name}.")]:
        del sys.modules[name]
    package = types.ModuleType(package_name)
    package.__path__ = [str(workspace)]
    sys.modules[package_name] = package
    return importlib.import_module(f"{package_name}.{KERNEL.stem}")


def _run_profile(case: str = "", iterations: int = 6) -> int:
    """Dispatch only the candidate, on one workload (the largest, or ``case``), so a profiler sees its kernels; on each
    rank of an op of several."""
    ranks = _ranks()
    if ranks > 1:
        _on_ranks(ranks, "profile", case, iterations)
    else:
        _profile_case(case, iterations)
    return 0


def _profile_case(case: str = "", iterations: int = 6) -> None:
    """``iterations`` calls of the candidate on ``case``'s inputs (the largest workload's without one): eager, no timer,
    nothing else dispatched, so a profiler pass sees the candidate's kernels alone (forge/pmc_round.py runs one a case
    and counter group). A workload with served sets is those sets, `<workload>#served<i>`: its name asks for each of
    them, as ``--bench-case`` reads it."""
    calls = _calls(_device())
    if case:
        chosen = [case_id for case_id in calls if case_id == case or case_id.split("#served")[0] == case]
        if not chosen:
            names = ", ".join(dict.fromkeys(case_id.split("#served")[0] for case_id in calls))
            raise SystemExit(f"--profile-case {case}: no such case; the task has {names}")
    else:
        chosen = [
            max(
                calls,
                key=lambda case_id: sum(
                    int(part.split("=")[1]) for part in case_id.split("#")[0].split("/")[-1].split(",")
                ),
            )
        ]
    candidate = _load_candidate()
    for case_id in chosen:
        for _ in range(iterations):
            candidate.run(**calls[case_id])
    _synchronize()


# A stream limited to fewer CUs than a launch has workgroups: workgroups that wait for each other cannot all run.
STRESS_CUS = (16, 64)
STRESS_TRIES = 3
# Under bounded determinism two runs may differ in the last bits (atomics land in another order): a difference fails
# only beyond this many output ulps of the element plus the output's mean.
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
    bound = STRESS_BOUNDED_ULPS * unit * (alone.abs() + alone[finite].abs().mean())
    return not bool((finite & ((stressed - alone).abs() > bound)).any())


def _run_stress(device: str = "cuda") -> int:
    """Every workload under each stress condition, against the candidate's own result alone, as the schema's
    determinism asks. AKLR's validate runs a kernel with the GPU to itself, so it passes a kernel that is right only
    while every workgroup of a launch is resident at once, and one whose concurrent calls share scratch memory. A call
    that does not finish is reported as hung and ends the check: the device is still running it. A mutable input is
    put back to what the call alone started from before every stressed call, and the state each call leaves in it is
    compared as an output is. An op of several ranks is not run: its ranks call it together, in no single process,
    and a second call beside the first would interleave the group's collectives."""
    ranks = _ranks()
    if ranks > 1:
        print(f"stress: not run: the op runs on {ranks} ranks together, the check in one process")
        return 2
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


def main() -> int:
    # KernelForge sends SIGUSR1 to a driver that outruns its timeout before killing it: every thread's stack is the
    # only record of where it hung.
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    if sys.argv[1:2] == ["--rank-pool"]:
        return _pool_main(int(sys.argv[2]), int(sys.argv[3]))
    parser = argparse.ArgumentParser(description=f"KernelForge driver for {SCHEMA_JSON.stem}")
    parser.add_argument("--bench-mode", action="store_true")
    parser.add_argument("--profile-run", action="store_true")
    parser.add_argument(
        "--profile-case",
        default="",
        help="with --profile-run: this case (a workload's id) instead of the largest workload",
    )
    parser.add_argument(
        "--profile-iters", type=int, default=6, help="with --profile-run: calls of the candidate"
    )
    parser.add_argument(
        "--baseline-json",
        type=Path,
        help="write AKLR's baseline times as KernelForge's --baseline-json",
    )
    parser.add_argument(
        "--publish",
        action="store_true",
        help="write the kernel into the AKLR checkout as the schema's kernel (every schema's in a family), and keep "
        "it there",
    )
    parser.add_argument(
        "--stress",
        action="store_true",
        help="run every workload on streams limited to a few CUs and beside a second call; same answer or fail",
    )
    parser.add_argument(
        "--bench-case",
        default="",
        help="time this case alone (a workload's id: its every served set), as KernelForge's sweep asks",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument(
        "--iters",
        type=int,
        default=30,
        help="readings of AKLR's graph timer per workload",
    )
    args, _unknown = parser.parse_known_args()
    if args.publish:
        for path in _publish():
            print(path)
        return 0
    try:
        if args.profile_run:
            return _run_profile(args.profile_case, max(1, args.profile_iters))
        if args.stress:
            code = _run_stress()
            sys.stdout.flush()
            # A hung kernel cannot be waited out at interpreter exit; leaving at once drops the device context
            # with it.
            os._exit(code)
        if args.baseline_json:
            return _write_baseline(args.baseline_json)
        if args.bench_mode:
            return _run_bench(args.warmup, args.iters, args.bench_case)
        return _run_correctness()
    except RanksFailed as error:
        print(f"ranks: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
