# SPDX-License-Identifier: MIT
"""The file gates/verify_bench_contract.py hands gates/verify_target_served.py (`--out-targets`, `--targets`): the
points a server of the change must serve, those registered as another model's, and what they were derived from.

Both gates read it through this module, so that what one writes is what the other checks, field by field. The
digest covers every field but itself: a file cut short, a list emptied, a count or a commit replaced, all show.
It is a check of a file read whole, not a signature: what holds the file to the run is that the reader states the
commits it runs (--expect-tested, and --expect-base for a pull request; --expect-pr-head where the pull request's
head is not the commit tested) and they must match.

Standard library only.
"""

from __future__ import annotations

import hashlib
import json
import re

TARGETS_VERSION = 2
NOT_REQUIRED = "not_required (has_bench_paths=false)"
SHA = re.compile(r"[0-9a-f]{40}")
MODES = ("pr", "full", "full_no_base")
# why a passing gate hands on no point to serve; each is checked against the counts it explains
NO_MANDATORY_REASONS = {
    "route_only": "has_bench_paths=false: the change touches no kernel's schema",
    "all_uncovered": "every new point is registered as another model's (uncovered)",
    "all_renewal": "every benched point is carried over from the base",
    "no_kernel_points": "the benched schemas hold no kernel (definitions only)",
}
TARGET_TYPES = {
    "schema_path": str,
    "workload_key": str,
    "contract_id": str,
    "scenario": str,
    "point": str,
    "any_size_axes": list,
    "kernel_refs": list,
    "kernel_hash": str,
}
FIELDS = (
    "targets_version",
    "shas",
    "mode",
    "has_bench_paths",
    "measurement_artifact",
    "bench_contract_verdict",
    "counts",
    "no_mandatory_reason",
    "mandatory",
    "uncovered",
    "targets_sha256",
)


def digest(targets: dict) -> str:
    """sha256 of every field but the digest itself, as json with sorted keys."""
    body = {name: value for name, value in targets.items() if name != "targets_sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def axes(point: str) -> dict[str, str]:
    return dict(item.split("=", 1) for item in point.split(",") if "=" in item)


def same_point(target: dict, scenario: str, point: str) -> bool:
    """Whether an `[aklr op]` line's scenario and axes are the target's.

    A line carries the axes of its contract's domain. A target's point is what its schema file states, which is not
    the same set: a schema also states sizes the domain derives from others (a line has none of them), and leaves
    out an axis its contract fills with a default (a line has it). So the scenario must be the target's (a schema's
    name spells the sizes it fixes), every axis both name must agree, the any-size ones aside (a line carries the
    call's own size there), and the workload's own axes must all be in the line."""
    if scenario != target["scenario"]:
        return False
    free = set(target.get("any_size_axes") or ())
    wanted, traced, keyed = axes(target["point"]), axes(point), axes(target["workload_key"])
    if not traced or any(axis not in traced for axis in keyed if axis not in free):
        return False
    return all(traced[axis] == value for axis, value in wanted.items() if axis in traced and axis not in free)


def is_reason(value) -> bool:
    """A registration's reason: a string with something in it, not null, a number or a list."""
    return isinstance(value, str) and bool(value.strip())


def _target_problems(kind: str, index: int, target) -> list[str]:
    if not isinstance(target, dict):
        return [f"{kind} target {index} is not a json object"]
    wanted = {**TARGET_TYPES, **({"reason": str} if kind == "uncovered" else {})}
    if extra := sorted(set(target) - set(wanted)):
        return [f"{kind} target {index}: fields {extra} this gate does not read"]
    wrong = [
        name
        for name, of in wanted.items()
        if not isinstance(target.get(name), of) or (name != "any_size_axes" and not target[name])
    ]
    if wrong:
        return [f"{kind} target {index}: {wrong} missing, empty or of another type"]
    problems = []
    if kind == "uncovered" and not is_reason(target["reason"]):
        problems.append(f"uncovered target {index}: its reason is blank")
    if not re.fullmatch(r"[0-9a-f]{64}", target["kernel_hash"]) or not all(
        isinstance(ref, str) and ref.count(":") == 2 and ref.endswith(":" + target["kernel_hash"][:12])
        for ref in target["kernel_refs"]
    ):
        problems.append(f"{kind} target {index}: its kernel_refs are not names of its kernel_hash")
    traced = axes(target["point"])
    if not traced or not all(isinstance(a, str) for a in target["any_size_axes"]):
        problems.append(f"{kind} target {index}: its point or any_size_axes do not read")
    elif not set(target["any_size_axes"]) <= set(traced):
        problems.append(f"{kind} target {index}: its any_size_axes are not axes of its point")
    elif traced and set(target["any_size_axes"]) == set(traced):
        problems.append(
            f"{kind} target {index}: every axis of its point is any size: it would match any call"
        )
    return problems


def problems(
    targets, *, expect_tested: str | None, expect_base: str | None = None, expect_pr_head: str | None = None
) -> list[str]:
    """What is wrong with a targets file for a run of AKLR at `expect_tested`: nothing is defaulted, since a file
    cut short reads like a change with nothing to look for."""
    if not isinstance(targets, dict):
        return ["the targets are not a json object"]
    found = []
    if missing := [name for name in FIELDS if name not in targets]:
        return [f"fields {missing} are missing"]
    if extra := sorted(set(targets) - set(FIELDS)):
        found.append(f"fields {extra} this gate does not read")
    types = {
        "targets_version": int,
        "shas": dict,
        "mode": str,
        "has_bench_paths": bool,
        "measurement_artifact": str,
        "bench_contract_verdict": str,
        "counts": dict,
        "mandatory": list,
        "uncovered": list,
        "targets_sha256": str,
    }
    found += [
        f"{name} is of another type than {of.__name__}"
        for name, of in types.items()
        if type(targets[name]) is not of
    ]
    if found:
        return found
    if targets["targets_version"] != TARGETS_VERSION:
        found.append(f"targets_version {targets['targets_version']}, this gate reads {TARGETS_VERSION}")
    if targets["targets_sha256"] != digest(targets):
        found.append("the file is not the one its digest was taken of")
    if targets["bench_contract_verdict"] != "PASS":
        found.append(
            f"the bench contract gate ended {targets['bench_contract_verdict']!r} "
            f"(measurement_artifact: {targets['measurement_artifact']!r}): nothing proves the targets faster"
        )

    # the commits, as the mode needs them, against the ones the reader runs
    mode, shas = targets["mode"], targets["shas"]
    if mode not in MODES:
        found.append(f"mode {mode!r} is not one of {list(MODES)}")
    if sorted(shas) != ["base_sha", "pr_head_sha", "tested_sha"]:
        found.append(f"shas has {sorted(shas)}, not pr_head_sha, tested_sha and base_sha")
    else:
        tested, base, head = shas["tested_sha"], shas["base_sha"], shas["pr_head_sha"]
        for name, value in (("tested_sha", tested), ("pr_head_sha", head)):
            if not (isinstance(value, str) and SHA.fullmatch(value)):
                found.append(f"{name} {value!r} is not a commit")
        if mode == "full_no_base":
            if base is not None:
                found.append(f"mode full_no_base with base_sha {base!r}")
        elif not (isinstance(base, str) and SHA.fullmatch(base)):
            found.append(f"mode {mode} without a base commit (base_sha {base!r})")
        if expect_tested is None:
            found.append("the commit the run's AKLR is at was not given (--expect-tested)")
        elif tested != expect_tested:
            found.append(f"the targets are of {tested}, the run's AKLR is at {expect_tested}")
        if mode == "pr":
            if expect_base is None:
                found.append("a pull request's targets need --expect-base")
            elif base != expect_base:
                found.append(f"the targets say {base}, --expect-base {expect_base}")
            # the head is the commit tested unless the reader names another (the run was of its merge commit)
            if expect_pr_head is None and expect_tested is not None and head != expect_tested:
                found.append(
                    f"the targets' pull request head is {head}, not the commit tested: say so with --expect-pr-head"
                )
            elif expect_pr_head is not None and head != expect_pr_head:
                found.append(f"the targets say {head}, --expect-pr-head {expect_pr_head}")
        else:
            for flag, expected, value in (
                ("--expect-base", expect_base, base),
                ("--expect-pr-head", expect_pr_head, head),
            ):
                if expected is not None and value != expected:
                    found.append(f"the targets say {value}, {flag} {expected}")

    # the counts, the lists and why there is no point to serve
    counts = targets["counts"]
    if sorted(counts) != ["mandatory", "renewal", "uncovered"] or not all(
        type(n) is int and n >= 0 for n in counts.values()
    ):
        found.append(f"counts {counts!r} are not the mandatory, uncovered and renewal counts")
        return found
    mandatory, uncovered = targets["mandatory"], targets["uncovered"]
    for kind, listed in (("mandatory", mandatory), ("uncovered", uncovered)):
        if counts[kind] != len(listed):
            found.append(f"{len(listed)} {kind} targets, counted {counts[kind]}")
        for index, target in enumerate(listed):
            found += _target_problems(kind, index, target)
    artifact, has_bench_paths = targets["measurement_artifact"], targets["has_bench_paths"]
    if has_bench_paths and artifact != "required":
        found.append(f"has_bench_paths with measurement_artifact {artifact!r}")
    if not has_bench_paths and (artifact != NOT_REQUIRED or mandatory or uncovered):
        found.append(
            f"no bench paths, and {len(mandatory) + len(uncovered)} targets or measurement_artifact {artifact!r}"
        )
    reason = targets["no_mandatory_reason"]
    if mandatory:
        if reason is not None:
            found.append(f"{len(mandatory)} mandatory targets and a reason for none: {reason!r}")
    else:
        explains = {
            "route_only": not has_bench_paths and not uncovered,
            "all_uncovered": has_bench_paths and bool(uncovered),
            "all_renewal": has_bench_paths and not uncovered and counts["renewal"] > 0,
            "no_kernel_points": has_bench_paths and not uncovered and counts["renewal"] == 0,
        }
        if reason not in NO_MANDATORY_REASONS:
            found.append(f"no mandatory target and no reason why (no_mandatory_reason {reason!r})")
        elif not explains[reason]:
            found.append(
                f"no mandatory target for {reason!r}, which the file does not bear out (has_bench_paths "
                f"{has_bench_paths}, {len(uncovered)} uncovered, {counts['renewal']} carried over)"
            )
    return found
