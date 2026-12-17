import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from campaign.runtime.campaign_io import (
    AFTER_LOOP_MINUTES,
    DEADLINE_MARGIN_MINUTES,
    MIN_LOOP_MINUTES,
    SHA_PATTERN,
)
from github.run_on_safe import campaign_count_from_title

TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
SHARED_INSTALL_MINUTES = 45
PREPARE_MINUTES = 10
POD_AFTER_CAMPAIGN_MINUTES = 30
REQUIRED_FIELDS = {"issue", "started", "goal", "targets"}
OPTIONAL_FIELDS = {
    "baseline_sha",
    "retired",
    "deadline",
    "gpu_minutes",
    "experiments",
    "campaigns_per_gpu",
    "loop_hours",
    "max_rounds",
    "roofline_target",
}
TARGET_FIELDS = {"slug", "schema", "points", "mode", "backend"}
OPTIONAL_TARGET_FIELDS = {"gpus", "name"}
SCHEMA_PATTERN = re.compile(r"aklr(?:/[A-Za-z0-9_][A-Za-z0-9._-]*)+\.json")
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
    identities = [target_identity(target) for target in targets]
    retired = request.get("retired", [])
    loop_hours = request.get("loop_hours", MIN_LOOP_MINUTES / 60)
    roofline_target = request.get("roofline_target", 0)
    checks = {
        "baseline_sha": "baseline_sha" not in request or is_text(request["baseline_sha"], SHA_PATTERN),
        "issue": is_whole_number(request["issue"], 1),
        "goal": is_text(request["goal"]),
        "target slugs": all(is_text(slug, SLUG_PATTERN) for slug in slugs) and len(set(slugs)) == len(slugs),
        "target schemas": all(is_text(target["schema"], SCHEMA_PATTERN) for target in targets),
        "target points": all(
            target["points"] is None or isinstance(target["points"], list) for target in targets
        ),
        "target modes": all(is_text(target["mode"]) for target in targets),
        "target backends": all(is_text(target["backend"]) for target in targets),
        "target gpus": all(is_whole_number(target.get("gpus", 1), 1) for target in targets),
        "target names": all(is_text(target.get("name", "unnamed")) for target in targets),
        "target identities": len(set(identities)) == len(identities),
        "retired": isinstance(retired, list)
        and all(slug in slugs for slug in retired)
        and len(set(retired)) == len(retired),
        "gpu_minutes": is_whole_number(request.get("gpu_minutes", 1), 1),
        "experiments": is_whole_number(request.get("experiments", 1), 1),
        "campaigns_per_gpu": is_whole_number(request.get("campaigns_per_gpu", 1), 1),
        "loop_hours": type(loop_hours) in (int, float) and loop_hours >= MIN_LOOP_MINUTES / 60,
        "max_rounds": is_whole_number(request.get("max_rounds", 0), 0),
        "roofline_target": type(roofline_target) in (int, float) and 0 <= roofline_target <= 1,
    }
    invalid = [name for name, valid in checks.items() if not valid]
    if invalid:
        raise ValueError(f"the request has invalid {', '.join(invalid)}")
    started = parse_time(request["started"], "started")
    deadline = request.get("deadline")
    if started > now or deadline is not None and started >= parse_time(deadline, "deadline"):
        raise ValueError("the request starts in the future or ends before it starts")
    return request


# The shortest turn of one campaign in a pod: preparation, a loop and its checks.
MIN_CAMPAIGN_MINUTES = PREPARE_MINUTES + DEADLINE_MARGIN_MINUTES + MIN_LOOP_MINUTES + AFTER_LOOP_MINUTES


def min_pod_minutes(count):
    """The shortest pod that leaves each of its `count` campaigns a loop after setup, checks and cleanup."""
    install = SHARED_INSTALL_MINUTES if count > 1 else 0
    return POD_AFTER_CAMPAIGN_MINUTES + install + count * MIN_CAMPAIGN_MINUTES


def max_campaigns_in_pod(pod_minutes):
    """How many campaigns a pod of `pod_minutes` gives a loop each, and at least one."""
    shared = (pod_minutes - POD_AFTER_CAMPAIGN_MINUTES - SHARED_INSTALL_MINUTES) // MIN_CAMPAIGN_MINUTES
    return max(shared, 1)


# A target with less time or GPU-minutes left than this is not dispatched: the check would refuse it.
MIN_POD_MINUTES = min_pod_minutes(1)


def target_identity(target):
    """What a campaign optimizes: the same schema scored at other Points is another target."""
    return json.dumps([target["schema"], target["points"], target["mode"], target["backend"]], sort_keys=True)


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
    gpu_minutes, deadline = status.get("gpu_minutes"), status.get("deadline")
    gpu_minutes_used = still_reserved = dispatched = 0
    active_slugs = []
    complete = index["complete"]
    for run_id in sorted(index["campaigns"], key=int):
        record = index["campaigns"][run_id]
        if record["issue"] != issue or parse_time(record["created"], "created") < started:
            continue
        if gpu_minutes is not None and record.get("gpu_minutes") is None:
            complete = False
        used = record.get("gpu_minutes") or 0
        gpu_minutes_used += used
        slugs = record.get("slugs")
        dispatched += (
            campaign_count_from_title({"display_title": record["title"]}) if slugs is None else len(slugs)
        )
        if record["status"] == "completed":
            if record["failed"] is not None and record.get("conclusion") == "success":
                complete = False
            continue
        reserved = record.get("reserved_gpu_minutes")
        if slugs is None or gpu_minutes is not None and reserved is None:
            active_slugs = None
        elif active_slugs is not None:
            active_slugs += slugs
        still_reserved += max((reserved or 0) - used, 0)
    open_targets = [target for target in status["targets"] if target["slug"] not in status.get("retired", [])]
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
    if legacy_slots is not None:
        snapshot["legacy_slots"] = legacy_slots
    return snapshot
