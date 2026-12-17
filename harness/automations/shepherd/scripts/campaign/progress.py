import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from campaign.runtime.campaign_io import MIN_LOOP_MINUTES, SHA_PATTERN
from github.run_on_safe import CAMPAIGN_TITLE_PATTERN, campaign_count_from_title

TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
# The shortest pod a check accepts: a loop plus setup, checks and cleanup. A smaller residual of time or
# GPU-minutes ends the request instead of dispatching runs the check refuses.
MIN_POD_MINUTES = MIN_LOOP_MINUTES + 90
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


def read_status(request, limits, now):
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
        or not all(isinstance(target, dict) and target.keys() == TARGET_FIELDS for target in targets)
    ):
        raise ValueError(f"targets is not a non-empty list of objects with {sorted(TARGET_FIELDS)}")
    slugs = [target["slug"] for target in targets]
    retired = request.get("retired", [])
    campaigns_per_gpu = request.get("campaigns_per_gpu", 1)
    loop_hours = request.get("loop_hours", limits["loop_hours"]["min"])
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
        "retired": isinstance(retired, list)
        and all(slug in slugs for slug in retired)
        and len(set(retired)) == len(retired),
        "gpu_minutes": is_whole_number(request.get("gpu_minutes", 1), 1),
        "experiments": is_whole_number(request.get("experiments", 1), 1),
        "campaigns_per_gpu": is_whole_number(campaigns_per_gpu, 1)
        and campaigns_per_gpu <= limits["campaigns_per_gpu"]["max"],
        "loop_hours": type(loop_hours) in (int, float)
        and limits["loop_hours"]["min"] <= loop_hours <= limits["loop_hours"]["max"],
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


def calculate(status, index, issue, now):
    if status is None:
        return {
            "request": None,
            "status": "unconfigured",
            "remaining": 0,
            "gpu_minutes_used": 0,
            "remaining_gpu_minutes": None,
            "experiments_running": 0,
            "experiments_completed": 0,
            "active_slugs": [],
        }
    started = parse_time(status["started"], "started")
    experiments, gpu_minutes, deadline = (
        status.get("experiments"),
        status.get("gpu_minutes"),
        status.get("deadline"),
    )
    running = completed = gpu_minutes_used = 0
    active_slugs = []
    complete = index["complete"]
    for run_id in sorted(index["campaigns"], key=int):
        record = index["campaigns"][run_id]
        if record["issue"] != issue or parse_time(record["created"], "created") < started:
            continue
        if gpu_minutes is not None and record.get("gpu_minutes") is None:
            complete = False
        gpu_minutes_used += record.get("gpu_minutes") or 0
        count = campaign_count_from_title({"display_title": record["title"]})
        if record["status"] == "completed":
            completed += count
            if record["failed"] is not None and record.get("conclusion") == "success":
                complete = False
            continue
        running += count
        title = CAMPAIGN_TITLE_PATTERN.fullmatch(record["title"])
        if (
            active_slugs is not None
            and title is not None
            and title.group(1) == issue
            and SLUG_PATTERN.fullmatch(title.group(2))
            and count == 1
        ):
            active_slugs.append(title.group(2))
        else:
            active_slugs = None
    remaining = None if experiments is None else experiments - running - completed
    remaining_gpu_minutes = None if gpu_minutes is None else gpu_minutes - gpu_minutes_used
    if not complete:
        state = "incomplete"
    elif deadline is not None and now + timedelta(minutes=MIN_POD_MINUTES) > parse_time(deadline, "deadline"):
        state = "deadline"
    elif (
        remaining is not None
        and remaining <= 0
        or remaining_gpu_minutes is not None
        and remaining_gpu_minutes < MIN_POD_MINUTES
    ):
        state = "budget"
    else:
        state = "active"
    return {
        "request": status,
        "status": state,
        "remaining": remaining if state == "active" else 0,
        "gpu_minutes_used": gpu_minutes_used,
        "remaining_gpu_minutes": None if remaining_gpu_minutes is None else max(remaining_gpu_minutes, 0),
        "experiments_running": running,
        "experiments_completed": completed,
        "active_slugs": active_slugs,
    }
