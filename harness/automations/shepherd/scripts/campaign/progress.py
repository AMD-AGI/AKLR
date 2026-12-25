import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from campaign.pod.result import HARD_STOPS, TIME_PAUSES
from campaign.runtime.campaign_io import (
    AFTER_LOOP_MINUTES,
    DEADLINE_MARGIN_MINUTES,
    MIN_LOOP_MINUTES,
    SHA_PATTERN,
    is_positive_finite,
)
from github.run_on_safe import campaign_count_from_title

TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
# Bootstrap runs once, even for one target. Allow five minutes for recent ~2 minute installs.
INSTALL_MINUTES = 5
PREPARE_MINUTES = 10
POD_AFTER_CAMPAIGN_MINUTES = 30
REQUIRED_FIELDS = {"issue", "started", "goal", "targets"}
OPTIONAL_FIELDS = {
    "baseline_sha",
    "source_sha256",
    "retired",
    "deadline",
    "gpu_minutes",
    "experiments",
    "campaigns_per_gpu",
    "loop_hours",
    "max_rounds",
    "roofline_target",
    "attempts",
    "problem_set",
    "model",
}
TARGET_FIELDS = {"slug", "schema", "points", "mode", "backend"}
OPTIONAL_TARGET_FIELDS = {"gpus", "name", "repeat_benchmark", "draft"}
BACKENDS = ("flydsl", "gluon", "triton")
SCHEMA_PATTERN = re.compile(r"aklr(?:/[A-Za-z0-9_][A-Za-z0-9._-]*)+\.json")
MODEL_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
SLUG_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def parse_time(value, name):
    try:
        parsed = datetime.strptime(value, TIME_FORMAT).replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        parsed = None
    if parsed is None or parsed.strftime(TIME_FORMAT) != value:
        raise ValueError(f"{name} {value!r} is not a UTC time like 2026-12-16T00:00:00Z")
    return parsed


def is_whole_number(value, minimum):
    return type(value) is int and value >= minimum


def is_text(value, pattern=None):
    return isinstance(value, str) and bool(value.strip() if pattern is None else pattern.fullmatch(value))


def is_draft(target):
    """Whether a target's `draft` names the schema its rows are drafted from, one of its own variant and language, and
    rows that hold its scored Points."""
    draft, schema = target["draft"], target["schema"]
    if not isinstance(draft, dict) or set(draft) != {"from", "rows"} or not is_text(schema):
        return False
    rows, points = draft["rows"], target["points"]
    if not is_text(draft["from"], SCHEMA_PATTERN) or Path(draft["from"]).parent != Path(schema).parent:
        return False
    if not isinstance(rows, list) or not rows or not isinstance(points, list):
        return False
    if not all(
        isinstance(row, dict)
        and {"axes"} <= set(row) <= {"axes", "scalars"}
        and isinstance(row["axes"], dict)
        and isinstance(row.get("scalars") or {}, dict)
        for row in rows
    ):
        return False
    return all(point in [row["axes"] for row in rows] for point in points)


def is_problem_set(request):
    """Whether `problem_set` says which run set the request's problems and accounts for each target by one of them, and
    the request says the model its campaigns run: no one wrote this request, so nothing of it is left to a default."""
    source = request["problem_set"]
    if not isinstance(source, dict) or set(source) != {"run", "attempt", "sha256", "problems"}:
        return False
    problems = source["problems"]
    return (
        "model" in request
        and is_whole_number(source["run"], 1)
        and is_whole_number(source["attempt"], 1)
        and is_text(source["sha256"], re.compile(r"[0-9a-f]{64}"))
        and isinstance(problems, list)
        and all(
            isinstance(p, dict) and is_whole_number(p.get("problem"), 1) and is_text(p.get("state"))
            for p in problems
        )
        and {p["slug"] for p in problems if p["state"] == "executable"}
        == {target["slug"] for target in request["targets"]}
    )


def read_status(request, now):
    try:
        json.dumps(request, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(f"the request is not finite JSON: {error}") from error
    fields = request.keys() if isinstance(request, dict) else set()
    if not REQUIRED_FIELDS <= fields <= REQUIRED_FIELDS | OPTIONAL_FIELDS:
        raise ValueError(f"the request needs {sorted(REQUIRED_FIELDS)} and may add {sorted(OPTIONAL_FIELDS)}")
    targets = request["targets"]
    if (
        not isinstance(targets, list)
        or not targets
        or not all(
            isinstance(target, dict)
            and TARGET_FIELDS <= target.keys() <= TARGET_FIELDS | OPTIONAL_TARGET_FIELDS
            for target in targets
        )
    ):
        raise ValueError(
            f"targets is not a non-empty list of objects with {sorted(TARGET_FIELDS)}"
            f" and optional {sorted(OPTIONAL_TARGET_FIELDS)}"
        )
    slugs = [target["slug"] for target in targets]
    retired = request.get("retired", [])
    loop_hours = request.get("loop_hours", MIN_LOOP_MINUTES / 60)
    roofline_target = request.get("roofline_target", 0)
    checks = {
        "baseline_sha": "baseline_sha" not in request or is_text(request["baseline_sha"], SHA_PATTERN),
        "issue": is_whole_number(request["issue"], 1),
        "goal": is_text(request["goal"]),
        "target slugs": all(is_text(slug, SLUG_PATTERN) for slug in slugs) and len(set(slugs)) == len(slugs),
        "target schemas": all(
            is_text(target["schema"], SCHEMA_PATTERN) and "/impls/" in target["schema"] for target in targets
        ),
        "target points": all(
            points is None
            or (isinstance(points, list) and points and all(isinstance(point, dict) for point in points))
            for points in (target["points"] for target in targets)
        ),
        "target modes": all(is_text(row["mode"]) for row in targets),
        "target backends": all(row["backend"] in BACKENDS for row in targets),
        "target drafts": all(is_draft(row) for row in targets if "draft" in row),
        "target gpus": all(is_whole_number(target.get("gpus", 1), 1) for target in targets),
        "target names": all(is_text(target.get("name", "unnamed")) for target in targets),
        "target repeat_benchmark": all(
            isinstance(row.get("repeat_benchmark", False), bool) for row in targets
        ),
        "retired": isinstance(retired, list)
        and all(slug in slugs for slug in retired)
        and len(set(retired)) == len(retired),
        "gpu_minutes": is_whole_number(request.get("gpu_minutes", 1), 1),
        "experiments": is_whole_number(request.get("experiments", 1), 1),
        "campaigns_per_gpu": is_whole_number(request.get("campaigns_per_gpu", 1), 1),
        "loop_hours": type(loop_hours) in (int, float) and loop_hours >= MIN_LOOP_MINUTES / 60,
        "max_rounds": is_whole_number(request.get("max_rounds", 0), 0),
        "roofline_target": type(roofline_target) in (int, float) and 0 <= roofline_target <= 1,
        "attempts": is_whole_number(request.get("attempts", 1), 1),
        "model": "model" not in request or is_text(request["model"], MODEL_PATTERN),
        "problem_set": "problem_set" not in request or is_problem_set(request),
    }
    invalid = [name for name, valid in checks.items() if not valid]
    if invalid:
        raise ValueError(f"the request has invalid {', '.join(invalid)}")
    identities = set()
    full = set()
    for row in targets:
        identity = target_identity(row)
        if identity in identities:
            raise ValueError("duplicate target identity")
        identities.add(identity)
        if row["points"] is None:
            full.add(identity[:3])
    if any(key[:3] in full and key[3] is not None for key in identities):
        raise ValueError("all Points overlap an explicit subset")
    started = parse_time(request["started"], "started")
    deadline = request.get("deadline")
    if started > now or deadline is not None and started >= parse_time(deadline, "deadline"):
        raise ValueError("the request starts in the future or ends before it starts")
    return request


# The shortest turn of one campaign in a pod: preparation, a loop and its checks.
MIN_CAMPAIGN_MINUTES = PREPARE_MINUTES + DEADLINE_MARGIN_MINUTES + MIN_LOOP_MINUTES + AFTER_LOOP_MINUTES


def min_pod_minutes(count, *, started=False):
    """Plan installation once. At startup let actual elapsed time consume the setup allowance."""
    install = 0 if started else INSTALL_MINUTES
    return POD_AFTER_CAMPAIGN_MINUTES + install + count * MIN_CAMPAIGN_MINUTES


def max_campaigns_in_pod(pod_minutes):
    """How many campaigns a pod of `pod_minutes` gives a loop each, and at least one."""
    shared = (pod_minutes - POD_AFTER_CAMPAIGN_MINUTES - INSTALL_MINUTES) // MIN_CAMPAIGN_MINUTES
    return max(shared, 1)


# A target with less time or GPU-minutes left than this is not dispatched: the check would refuse it.
MIN_POD_MINUTES = min_pod_minutes(1)


def point_set(points):
    axes = None if points is None else frozenset(json.dumps(point, sort_keys=True) for point in points)
    if points is not None and len(axes) != len(points):
        raise ValueError("duplicate scored Point")
    return axes


def target_identity(target):
    """The same schema scored at other Points is another target."""
    return target["schema"], target["mode"], target["backend"], point_set(target["points"])


def launchable(snapshot):
    if snapshot["status"] != "active" or snapshot["active_slugs"] is None:
        return []
    request = snapshot["request"]
    excluded = set(request.get("retired", []))
    for field in ("active_slugs", "insufficient_slugs", "blocked_slugs", "finished_slugs"):
        excluded.update(snapshot.get(field, []))
    return [row["slug"] for row in request["targets"] if row["slug"] not in excluded]


def measured_candidate(result, baseline, comparator):
    """Skip repeat validation only for a complete measurement of this exact candidate."""
    if result.get("stage") != "validated" or result.get("failure"):
        return None
    try:
        validation = result["validation"]
        score = validation["scored"][comparator]
        if (
            is_text(result["candidate"], SHA_PATTERN)
            and is_text(result["head"], SHA_PATTERN)
            and validation["head"] == result["head"]
            and validation["base"] == result["start"] == baseline
            and validation["problems"] == []
            and all(is_positive_finite(score[stat]) for stat in ("min", "mean", "geomean"))
        ):
            return result["candidate"]
    except (KeyError, TypeError):
        return None


def calculate(status, index, issue, now):
    if status is None:
        return {
            "request": None,
            "status": "unconfigured",
            "gpu_minutes_used": 0,
            "remaining_gpu_minutes": None,
            "active_slugs": [],
            "insufficient_slugs": [],
        }
    started = parse_time(status["started"], "started")
    baseline = status.get("baseline_sha")
    cap = status.get("max_rounds")
    gpu_minutes, deadline = status.get("gpu_minutes"), status.get("deadline")
    gpu_minutes_used = still_reserved = dispatched = 0
    active_slugs = []
    blocked = set()
    resumes = {}
    validated = {}
    comparison = {
        target["slug"]: "original" if target["mode"] == "reoptimize" else "provider"
        for target in status["targets"]
    }
    finished = set()
    lost = dict.fromkeys(comparison, 0)  # a target's pods that ended before its loop began
    complete = index["complete"]
    for run_id in sorted(index["campaigns"], key=int):
        record = index["campaigns"][run_id]
        if record["issue"] != issue or parse_time(record["created"], "created") < started:
            continue
        unknown_usage = record.get("gpu_minutes") is None
        if gpu_minutes is not None and unknown_usage:
            complete = False
        used = record.get("gpu_minutes") or 0
        gpu_minutes_used += used
        slugs = record.get("slugs")
        if "experiments" in status:
            dispatched += (
                len(slugs) if slugs else campaign_count_from_title({"display_title": record["title"]})
            )
        if record["status"] != "completed":
            reserved = record.get("reserved_gpu_minutes")
            if slugs is None or gpu_minutes is not None and reserved is None:
                active_slugs = None
            elif active_slugs is not None:
                active_slugs += slugs
            still_reserved += max((reserved or 0) - used, 0)
            continue
        if record.get("execution_skipped"):
            for slug in slugs or ():
                lost[slug] += 1
            continue
        ran_pod = record.get("pod_ready") or used > 0
        success = record.get("conclusion") == "success"
        returned = record.get("returned", [])
        if not slugs:
            # Only a confirmed pre-pod failure can be retried without knowing its targets.
            uncertain = unknown_usage and (cap or record.get("failed"))
            if success or ran_pod or returned or uncertain or record.get("checkpoint_indices"):
                complete = False
            continue
        source = record.get("workload_id") and (not baseline or record.get("main_sha") == baseline)
        for i, slug in enumerate(slugs):
            prefix = "" if len(slugs) == 1 else f"{i}/"
            evidence = record.get("results", {}).get(slug, {})
            ended = evidence.get("ended")
            commit = measured_candidate(evidence, baseline, comparison[slug])
            if commit and f"{prefix}changes.patch" in returned:
                validated[slug] = commit
            # KernelForge checks time before checking the cumulative round cap.
            if ended in HARD_STOPS or (cap and is_whole_number(evidence.get("iteration"), cap)):
                finished.add(slug)
                continue
            saved = i in record.get("checkpoint_indices", [])
            if saved and source:
                resumes[slug] = {"run_id": int(run_id), "attempt": record["attempt"], "index": i}
                blocked.discard(slug)
                continue
            ran = evidence.get("loop_started")
            if ran is None:  # Older attempts have no start marker.
                ran = evidence.get("loop_exit_code") is not None or ran_pod or unknown_usage
            if not (ran or success or saved or ended):
                lost[slug] += 1
                continue
            resumes.pop(slug, None)
            # One target may finish even if a peer in its pod failed.
            complete_result = bool(evidence) if "results" in record else f"{prefix}result.json" in returned
            completed = success or (
                ended in ("gate_met", "roofline_target_met") and not evidence.get("failure")
            )
            if saved or ended in TIME_PAUSES or not (completed and complete_result) or (ran and cap):
                blocked.add(slug)
            else:
                blocked.discard(slug)
    if "attempts" in status:  # a saved checkpoint is resumed whatever was lost since
        blocked |= {slug for slug, n in lost.items() if n >= status["attempts"] and slug not in resumes}
    closed = set(status.get("retired", [])) | finished
    open_targets = [target for target in status["targets"] if target["slug"] not in closed]
    unspent = None if gpu_minutes is None else gpu_minutes - gpu_minutes_used
    remaining_gpu_minutes = None if unspent is None else max(unspent - still_reserved, 0)
    out_of_time = deadline is not None and now + timedelta(minutes=MIN_POD_MINUTES) > parse_time(
        deadline, "deadline"
    )
    insufficient_slugs = [
        target["slug"]
        for target in open_targets
        if target["slug"] not in (active_slugs or [])
        and (
            out_of_time
            or remaining_gpu_minutes is not None
            and remaining_gpu_minutes < target.get("gpus", 1) * MIN_POD_MINUTES
        )
    ]
    smallest_pod = min((target.get("gpus", 1) for target in open_targets), default=1) * MIN_POD_MINUTES
    legacy_slots = None if "experiments" not in status else max(status["experiments"] - dispatched, 0)
    if not complete:
        state = "incomplete"
    elif out_of_time:
        state = "deadline"
    elif legacy_slots == 0 or unspent is not None and unspent < smallest_pod:
        state = "budget"
    else:
        state = "active"
    snapshot = {
        "request": status,
        "status": state,
        "gpu_minutes_used": gpu_minutes_used,
        "remaining_gpu_minutes": remaining_gpu_minutes,
        "active_slugs": active_slugs,
        "insufficient_slugs": insufficient_slugs,
    }
    blocked.difference_update(closed, active_slugs or [])
    if blocked:
        snapshot["blocked_slugs"] = sorted(blocked)
    if resumes:
        snapshot["resume"] = {slug: ref for slug, ref in resumes.items() if slug not in closed}
    if finished:
        snapshot["finished_slugs"] = sorted(finished)
    if validated:
        snapshot["validated"] = validated
    if legacy_slots is not None:
        snapshot["legacy_slots"] = legacy_slots
    return snapshot
