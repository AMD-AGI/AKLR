# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Structured driver results, per-check correctness policy, and contract probes.

The legacy driver contract is one ``SNR: X dB`` line. For a multi-kernel chain
that line can silently cover only one stage: in the GLM-5.2 DSA indexer campaign
the SNR was a constant 55.62 dB across every candidate because it measured the
GEMV while the agent was editing the logits kernel, and top-k was checked against
the candidate's own logits. This module lets a driver report one verdict per
independently-referenced check, plus output digests for bitwise comparison:

    KF_RESULT {"shape": "rows=6,ctx=32768", "mode": "smoke",
               "checks": {"gemv_q": {"snr_db": 55.6},
                          "qk_cache": {"bitexact": true},
                          "logits": {"snr_db": 61.2},
                          "topk": {"passed": true}},
               "digests": {"q_fp8": "9a0c...", "logits": "51be..."}}

``kernel_agents.driver_api.emit_result`` prints this line. The task YAML's
``correctness:`` block declares which checks are required, which edited files
each check covers, and how determinism and bit-exact regression are judged.
Everything here is pure; the loop wires it to the driver subprocesses.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath

KF_RESULT_MARKER = "KF_RESULT"
_KF_RESULT_RE = re.compile(rf"^\s*{KF_RESULT_MARKER}\s+(\{{.*\}})\s*$", re.MULTILINE)

DETERMINISM_POLICIES = ("auto", "bitwise", "tolerant", "off")
REGRESSION_POLICIES = ("none", "bitexact")


def parse_kf_result(output: str) -> dict | None:
    """Return the last well-formed ``KF_RESULT {...}`` payload in ``output``."""
    for match in reversed(list(_KF_RESULT_RE.finditer(output or ""))):
        try:
            payload = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload
    return None


def canonical_shape(shape: str | dict | None) -> str:
    """Order-insensitive shape identity: ``b=2,a=1`` and ``a=1,b=2`` are equal."""
    if isinstance(shape, dict):
        items = [(str(key), str(value)) for key, value in shape.items()]
    else:
        text = (shape or "").strip()
        if not text or text == "default":
            return "default"
        items = []
        for part in text.split(","):
            key, sep, value = part.partition("=")
            items.append((key.strip(), value.strip() if sep else ""))
    return ",".join(f"{key}={value}" for key, value in sorted(items))


@dataclass(frozen=True)
class CheckSpec:
    """Requirement for one named check reported by the driver."""

    name: str
    min_snr_db: float | None = None
    bitexact: bool = False


@dataclass
class CorrectnessSpec:
    """The task YAML ``correctness:`` block.

    checks:       name -> {min_snr_db, bitexact}; every listed check must be
                  reported by every correctness run and pass.
    coverage:     repo-relative source path -> check names that exercise it. An
                  edit to a mapped file with no passing covering check cannot be
                  admitted, and preflight rejects editable kernels left unmapped.
    determinism:  auto (bitwise when the driver reports digests, else an SNR
                  tolerance), bitwise, tolerant, or off. Structured tasks use
                  3 dB by default; legacy callers retain the old 60 dB band.
    regression:   bitexact requires every candidate's digests to equal the
                  pristine baseline's (refactors, dead-code removal, cleanup).
    """

    checks: dict[str, CheckSpec] = field(default_factory=dict)
    coverage: dict[str, list[str]] = field(default_factory=dict)
    determinism: str = "auto"
    # Preserve the legacy allclose-only driver's permissive 60 dB SNR-delta
    # proxy. Tasks that opt into the structured correctness block default to a
    # much tighter 3 dB tolerance in ``from_task`` below.
    determinism_tolerance_db: float = 60.0
    regression: str = "none"
    require_structured: bool = False

    @classmethod
    def from_task(cls, task: dict | None) -> CorrectnessSpec:
        block = (task or {}).get("correctness") or {}
        if not isinstance(block, dict):
            raise TypeError("correctness must be a mapping")
        checks: dict[str, CheckSpec] = {}
        raw_checks = block.get("checks") or {}
        if isinstance(raw_checks, list):
            raw_checks = {str(name): {} for name in raw_checks}
        if not isinstance(raw_checks, dict):
            raise TypeError("correctness.checks must be a mapping or a list of names")
        for name, raw in raw_checks.items():
            raw = raw or {}
            if not isinstance(raw, dict):
                raise TypeError(f"correctness.checks.{name} must be a mapping")
            min_snr = raw.get("min_snr_db")
            checks[str(name)] = CheckSpec(
                name=str(name),
                min_snr_db=float(min_snr) if min_snr is not None else None,
                bitexact=bool(raw.get("bitexact", False)),
            )
        coverage: dict[str, list[str]] = {}
        raw_coverage = block.get("coverage") or {}
        if not isinstance(raw_coverage, dict):
            raise TypeError("correctness.coverage must map files to check names")
        for path, names in raw_coverage.items():
            names = [names] if isinstance(names, str) else list(names or [])
            if not names:
                raise ValueError(f"correctness.coverage.{path} must name at least one check")
            unknown = [name for name in names if checks and name not in checks]
            if unknown:
                raise ValueError(
                    f"correctness.coverage.{path} names undeclared checks: {unknown}"
                )
            coverage[_normalize_path(path)] = [str(name) for name in names]
        determinism = block.get("determinism", "auto")
        # YAML 1.1 reads an unquoted ``off`` as False.
        determinism = "off" if determinism is False else str(determinism).lower()
        if determinism not in DETERMINISM_POLICIES:
            raise ValueError(f"correctness.determinism must be one of {DETERMINISM_POLICIES}")
        regression = str(block.get("regression", "none")).lower()
        if regression not in REGRESSION_POLICIES:
            raise ValueError(f"correctness.regression must be one of {REGRESSION_POLICIES}")
        return cls(
            checks=checks,
            coverage=coverage,
            determinism=determinism,
            determinism_tolerance_db=float(block.get("determinism_tolerance_db", 3.0)),
            regression=regression,
            require_structured=bool(
                checks
                or coverage
                or regression == "bitexact"
                or determinism == "bitwise"
                or block.get("require_structured", False)
            ),
        )

    @property
    def active(self) -> bool:
        return bool(self.checks or self.coverage) or self.require_structured


@dataclass
class ContractVerdict:
    """Outcome of applying a :class:`CorrectnessSpec` to one driver run."""

    passed: bool
    failures: list[str] = field(default_factory=list)
    min_snr_db: float | None = None
    passed_checks: set[str] = field(default_factory=set)
    digests: dict[str, str] = field(default_factory=dict)
    # How many checks were judged; 0 means the payload carried no verdict.
    evaluated: int = 0


def _normalize_path(path: str) -> str:
    text = str(path).strip()
    while text.startswith("./"):
        text = text[2:]
    return str(PurePosixPath(text))


def _check_fields(reported: object) -> dict:
    """Accept ``{"snr_db": x}``, a bare SNR number, or a bare boolean verdict."""
    if isinstance(reported, bool):
        return {"passed": reported}
    if isinstance(reported, (int, float)):
        return {"snr_db": float(reported)}
    if isinstance(reported, dict):
        return reported
    return {}


def _evaluate_check(
    name: str,
    reported: object,
    spec: CheckSpec | None,
    default_min_snr: float,
) -> tuple[str | None, float | None]:
    """Return (failure reason or None, reported SNR)."""
    fields_ = _check_fields(reported)
    snr = fields_.get("snr_db")
    snr = float(snr) if isinstance(snr, (int, float)) and not isinstance(snr, bool) else None
    verdicts = 0
    if "passed" in fields_:
        verdicts += 1
        if fields_["passed"] is not True:
            return f"check {name} failed", snr
    bitexact = fields_.get("bitexact")
    if spec is not None and spec.bitexact and bitexact is not True:
        state = "missing" if bitexact is None else "False"
        return f"check {name} requires bitexact=true ({state})", snr
    if bitexact is not None:
        verdicts += 1
        if bitexact is not True:
            return f"check {name} is not bit-exact", snr
    minimum = spec.min_snr_db if spec is not None else None
    if minimum is not None:
        if snr is None:
            return f"check {name} reported no snr_db (requires >= {minimum:g} dB)", None
        verdicts += 1
        if math.isnan(snr) or snr < minimum:
            return f"check {name} SNR {snr:.2f} dB < {minimum:g} dB", snr
    elif snr is not None and "passed" not in fields_:
        # A bare SNR with no explicit verdict is judged against the task bar; an
        # explicit driver verdict makes the SNR informational.
        verdicts += 1
        if math.isnan(snr) or snr < default_min_snr:
            return f"check {name} SNR {snr:.2f} dB < {default_min_snr:g} dB", snr
    if not verdicts:
        return f"check {name} reported no verdict (passed/bitexact/snr_db)", snr
    return None, snr


def evaluate_kf_result(
    payload: dict | None,
    spec: CorrectnessSpec,
    *,
    expected_shape: str | None = None,
    expected_mode: str | None = None,
    default_min_snr: float = 30.0,
) -> ContractVerdict:
    """Apply the correctness spec to one parsed ``KF_RESULT`` payload.

    Checks the driver reports but the task does not list are still binding: a
    driver that says a check failed has failed. Shape and mode echoes, when the
    driver reports them, must match what KernelForge asked for; a mismatch means
    the driver ignored the flag and the stage measured something else.
    """
    if payload is None:
        if spec.require_structured:
            return ContractVerdict(
                passed=False,
                failures=[
                    (
                        f"driver printed no {KF_RESULT_MARKER} line, but the task's "
                        "correctness block requires per-check results"
                    )
                ],
            )
        return ContractVerdict(passed=True)

    failures: list[str] = []
    echoed_shape = payload.get("shape")
    if (
        expected_shape is not None
        and echoed_shape is not None
        and canonical_shape(echoed_shape) != canonical_shape(expected_shape)
    ):
        failures.append(
            f"driver ran shape {echoed_shape!r} but was asked for "
            f"{expected_shape!r} (--shape ignored)"
        )
    echoed_mode = payload.get("mode")
    if expected_mode and echoed_mode is not None and str(echoed_mode) != expected_mode:
        failures.append(
            f"driver ran mode {echoed_mode!r} but was asked for {expected_mode!r} "
            "(--mode ignored)"
        )
    if expected_mode and echoed_mode is None and spec.require_structured:
        failures.append(f"driver did not echo mode (asked for {expected_mode!r})")

    reported = payload.get("checks") or {}
    if not isinstance(reported, dict):
        reported = {}
    snrs: list[float] = []
    passed_checks: set[str] = set()
    evaluated = 0
    for name in sorted(set(spec.checks) | set(reported)):
        if name not in reported:
            failures.append(f"check {name} not reported by the driver")
            continue
        evaluated += 1
        failure, snr = _evaluate_check(
            name, reported[name], spec.checks.get(name), default_min_snr
        )
        if snr is not None:
            snrs.append(snr)
        if failure:
            failures.append(failure)
        else:
            passed_checks.add(name)

    digests = payload.get("digests") or {}
    digests = {str(k): str(v) for k, v in digests.items()} if isinstance(digests, dict) else {}
    return ContractVerdict(
        passed=not failures,
        failures=failures,
        min_snr_db=min(snrs) if snrs else None,
        passed_checks=passed_checks,
        digests=digests,
        evaluated=evaluated,
    )


def digest_mismatches(expected: dict[str, str], actual: dict[str, str]) -> list[str]:
    """Names whose digests differ, or that exist on only one side."""
    names = sorted(set(expected) | set(actual))
    return [name for name in names if expected.get(name) != actual.get(name)]


def determinism_verdict(
    spec: CorrectnessSpec,
    first: dict,
    second: dict,
) -> tuple[bool, str]:
    """Judge two same-input runs.

    ``first``/``second`` are ``test_correctness`` results that may carry
    ``digests`` (from KF_RESULT) and ``snr_db``. Bitwise comparison uses the
    digests. The SNR fallback only proves the error against the reference is
    stable, so its detail says so explicitly.
    """
    if spec.determinism == "off":
        return True, "determinism check disabled by task"
    digests_a = first.get("digests") or {}
    digests_b = second.get("digests") or {}
    wants_bitwise = spec.determinism == "bitwise" or (
        spec.determinism == "auto" and digests_a and digests_b
    )
    if wants_bitwise:
        if not (digests_a and digests_b):
            return False, "bitwise determinism requires output digests from the driver"
        mismatched = digest_mismatches(digests_a, digests_b)
        if mismatched:
            return False, "outputs differ bitwise between identical runs: " + ", ".join(
                mismatched[:6]
            )
        return True, f"bitwise identical across runs ({len(digests_a)} digests)"
    snr_a, snr_b = first.get("snr_db"), second.get("snr_db")
    if snr_a is None or snr_b is None:
        # An allclose-only driver gives nothing to compare; failing here would
        # reject every candidate. Report it instead (the old behavior).
        return True, "determinism unverifiable: no digests and no SNR in both runs"
    diff = abs(float(snr_a) - float(snr_b))
    tolerance = spec.determinism_tolerance_db
    detail = (
        f"SNR diff between runs: {diff:.3f} dB (tolerance {tolerance:g} dB; "
        "SNR proxy, not bitwise - report digests via KF_RESULT for a bitwise check)"
    )
    return diff <= tolerance, detail


def uncovered_files(spec: CorrectnessSpec, paths: list[str] | set[str]) -> list[str]:
    """Mapped-coverage gaps: files with no covering check declared."""
    if not spec.coverage:
        return []
    return sorted(
        path for path in (_normalize_path(p) for p in paths) if path not in spec.coverage
    )


def covering_checks(spec: CorrectnessSpec, path: str) -> list[str]:
    return list(spec.coverage.get(_normalize_path(path), []))


@dataclass(frozen=True)
class ProbeFinding:
    """One preflight observation about the driver contract."""

    level: str  # "error" | "warn"
    code: str
    message: str


_SNR_PRECISION_RE = re.compile(r"SNR:\s*-?\d+\.(\d+)\s*dB")


def _snr_is_precise(signal: str) -> bool:
    """True when an SNR has enough decimals that a coincidental tie is implausible."""
    match = _SNR_PRECISION_RE.search(signal or "")
    return bool(match and len(match.group(1)) >= 4)


def probe_flag_honored(
    flag: str,
    asked: str,
    run: dict,
    reference_run: dict,
    *,
    reference_asked: str,
) -> ProbeFinding | None:
    """Decide whether the driver honored ``--<flag> <asked>``.

    ``run``/``reference_run`` are ``test_correctness`` results (``kf_result`` and
    ``signal`` = the SNR/allclose/max_diff lines). With a ``KF_RESULT`` echo the
    answer is exact. Without one, byte-identical correctness lines with a
    high-precision SNR for a different shape/mode almost certainly mean the flag
    was ignored; identical low-precision output is only unverifiable.
    """
    payload = run.get("kf_result")
    if isinstance(payload, dict):
        echoed = payload.get(flag)
        if echoed is not None:
            same = (
                canonical_shape(echoed) == canonical_shape(asked)
                if flag == "shape"
                else str(echoed) == asked
            )
            if not same:
                return ProbeFinding(
                    "error",
                    f"{flag}_ignored",
                    f"asked --{flag} {asked!r} but driver reports {flag}={echoed!r}",
                )
            # A mode such as ``stability`` changes how many times the driver
            # executes, not the deterministic output. A matching structured
            # echo is the strongest contract available; identical digests are
            # expected and must not be treated as evidence that the mode was
            # ignored.
            if flag == "mode":
                return None
        # A matching echo only proves argv was parsed; identical output digests
        # for different *shapes* prove the flag changed nothing.
        digests = payload.get("digests") or {}
        reference = (reference_run.get("kf_result") or {}).get("digests") or {}
        if flag == "shape" and digests and digests == reference:
            return ProbeFinding(
                "error",
                f"{flag}_ignored",
                f"--{flag} {asked!r} produced bit-identical outputs to {reference_asked} "
                f"({len(digests)} digests); the driver appears to ignore --{flag}",
            )
        if echoed is None and not digests:
            return ProbeFinding(
                "warn",
                f"{flag}_not_echoed",
                f"driver's {KF_RESULT_MARKER} omits '{flag}'; cannot verify --{flag}",
            )
        if digests:
            return None
    signal = str(run.get("signal") or "")
    if not signal or signal != str(reference_run.get("signal") or ""):
        return None
    first_line = signal.splitlines()[0]
    if _snr_is_precise(signal):
        return ProbeFinding(
            "error",
            f"{flag}_ignored",
            f"--{flag} {asked!r} printed exactly the same correctness output as "
            f"{reference_asked} ({first_line}); the driver appears to ignore --{flag}",
        )
    return ProbeFinding(
        "warn",
        f"{flag}_unverifiable",
        f"--{flag} {asked!r} and {reference_asked} printed identical low-precision "
        f"output; print SNR with >=4 decimals or a {KF_RESULT_MARKER} echo",
    )


def constant_snr_warning(snrs: list[float], *, min_candidates: int = 5) -> str:
    """Flag a correctness signal that never moves across distinct candidates."""
    if len(snrs) < min_candidates:
        return ""
    recent = snrs[-min_candidates:]
    if len(set(recent)) != 1:
        return ""
    return (
        f"SNR was exactly {recent[0]} dB for the last {min_candidates} distinct "
        "candidates; the correctness signal likely does not exercise the edited "
        "code. Add per-kernel checks (correctness.checks + coverage)."
    )


__all__ = [
    "DETERMINISM_POLICIES",
    "KF_RESULT_MARKER",
    "REGRESSION_POLICIES",
    "CheckSpec",
    "ContractVerdict",
    "CorrectnessSpec",
    "ProbeFinding",
    "canonical_shape",
    "constant_snr_warning",
    "covering_checks",
    "determinism_verdict",
    "digest_mismatches",
    "evaluate_kf_result",
    "parse_kf_result",
    "probe_flag_honored",
    "uncovered_files",
]
