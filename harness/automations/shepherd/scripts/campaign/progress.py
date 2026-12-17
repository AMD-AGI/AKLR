import json
import re
import statistics
import sys
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from campaign import track
from campaign.runtime.campaign_io import (
    MIN_LOOP_MINUTES,
    SHA_PATTERN,
    axes_key,
    is_positive_finite,
    read_json_file,
)
from github.run_on_safe import CAMPAIGN_TITLE_PATTERN, campaign_count_from_title

TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
# The shortest pod a check accepts: a loop plus setup, checks and cleanup. A smaller residual of time or
# GPU-minutes ends the request instead of dispatching runs the check refuses.
MIN_POD_MINUTES = MIN_LOOP_MINUTES + 90
BUDGET_EXAMPLE = (
    "Budget: 2026-12-16T00:00:00Z[ to 2027-01-15T00:00:00Z][, 12 GPU-hours][, 3 experiments][, 2 per pod]"
)
HOURS = r"((?:0|[1-9][0-9]*)(?:\.[0-9]+)?)"
BUDGET_PATTERN = re.compile(
    rf"Budget: (\S+)(?: to (\S+))?(?:, {HOURS} GPU-hours)?(?:, ([1-9][0-9]*) experiments?)?"
    r"(?:, ([1-9][0-9]*) per pod)?"
)
LEGACY_BUDGET_PATTERN = re.compile(
    rf"Budget: (\S+) to (\S+), ([1-9][0-9]*) experiments?, ([1-9][0-9]*) per pod,"
    rf" {HOURS} h each(?:, {HOURS} GPU-hours)?"
)
SCHEMA_PATTERN = re.compile(r"aklr(?:/[A-Za-z0-9_][A-Za-z0-9._-]*)+\.json")
SLUG_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
TARGET_STATUSES = ("planned", "queued", "running", "reworking", "passed", "stopped", "skipped")
OPPONENTS = ("baseline", "incumbent")


def parse_time(value, name):
    try:
        parsed = datetime.strptime(value, TIME_FORMAT).replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        parsed = None
    if parsed is None or parsed.strftime(TIME_FORMAT) != value:
        raise ValueError(f"{name} {value!r} is not a UTC time like 2026-12-16T00:00:00Z")
    return parsed


def find_line(body, prefix):
    lines = [line.strip() for line in body.split("\n") if line.strip().startswith(prefix)]
    if len(lines) != 1:
        raise ValueError(f"the status comment has {len(lines)} lines starting {prefix!r}, not one")
    return lines[0]


def read_targets(body):
    targets = []
    for _, cells, _, status in track.find_track_rows(body.split("\n")):
        codes = track.CODE_SPAN_PATTERN.findall(cells[0])
        slugs = [code.removeprefix("target:") for code in codes if code.startswith("target:")]
        state = None if status is None else cells[status].strip()
        if (
            not codes
            or not SCHEMA_PATTERN.fullmatch(codes[0])
            or len(slugs) != 1
            or not SLUG_PATTERN.fullmatch(slugs[0])
            or state not in TARGET_STATUSES
        ):
            raise ValueError(
                f"the row {cells[0].strip()!r} does not start with a schema path and one `target:<slug>`"
                f" or has no Status of {', '.join(TARGET_STATUSES)}"
            )
        targets.append({"slug": slugs[0], "schema": codes[0], "status": state})
    slugs = [target["slug"] for target in targets]
    if not targets or len(set(slugs)) != len(slugs):
        raise ValueError("the status comment needs a Track table whose rows have distinct `target:<slug>`")
    return targets


def read_status(body, limits, now):
    goal_line = find_line(body, "Goal:")
    if not goal_line.removeprefix("Goal:").strip():
        raise ValueError("the Goal line is empty")
    budget_line = find_line(body, "Budget:")
    match = BUDGET_PATTERN.fullmatch(budget_line)
    legacy = LEGACY_BUDGET_PATTERN.fullmatch(budget_line)
    if match is not None:
        start, cutoff, gpu_hours, experiments, per_pod = match.groups()
        per_pod, hours = int(per_pod or 1), None
    elif legacy is not None:
        start, cutoff, experiments, per_pod, hours, gpu_hours = legacy.groups()
        per_pod, hours = int(per_pod), json.loads(hours)
        if not limits["loop_hours"]["min"] <= hours <= limits["loop_hours"]["max"]:
            raise ValueError(f"{hours} h is outside limits.loop_hours")
    else:
        raise ValueError(f"{budget_line!r} is not a line like {BUDGET_EXAMPLE!r}")
    if per_pod > limits["campaigns_per_gpu"]["max"]:
        raise ValueError(f"{per_pod} per pod is over limits.campaigns_per_gpu.max")
    started = parse_time(start, "the start")
    deadline = None if cutoff is None else parse_time(cutoff, "the cutoff")
    if started > now or deadline is not None and started >= deadline:
        raise ValueError(f"{budget_line!r} starts in the future or ends before it starts")
    # A broken Track table can be repaired without granting a new time or experiment budget.
    try:
        targets = read_targets(body)
    except ValueError as error:
        print(f"Campaign status needs a Track table repair: {error}", file=sys.stderr)
        targets = []
    return {
        "goal_line": goal_line,
        "budget_line": budget_line,
        "started": start,
        "deadline": cutoff,
        "experiments": None if experiments is None else int(experiments),
        "campaigns_per_gpu": per_pod,
        "loop_hours": hours,
        "gpu_minutes": None if gpu_hours is None else int(Decimal(gpu_hours) * 60),
        "targets": targets,
    }


def measure(result, targets, experiment_id, issue):
    claimed, validation = result.get("target"), result.get("validation")
    if not isinstance(claimed, dict) or not isinstance(validation, dict) or "start_from" not in result:
        return None
    start_from, points = result["start_from"], claimed.get("points")
    if start_from is None:
        known = claimed.get("schema") in [target["schema"] for target in targets]
        expected_start = validation.get("base")
    elif isinstance(start_from, dict):
        known = start_from.get("branch") in [f"shepherd/{issue}-{target['slug']}" for target in targets]
        expected_start = start_from.get("sha")
    else:
        return None
    revisions = (result.get("head"), validation.get("base"), result.get("start"))
    if (
        result.get("id") != experiment_id
        or result.get("issue") != issue
        or result.get("stage") != "validated"
        or not known
        or not isinstance(claimed.get("schema"), str)
        or not SCHEMA_PATTERN.fullmatch(claimed["schema"])
        or not (
            points is None
            or isinstance(points, list)
            and bool(points)
            and all(isinstance(axes, dict) for axes in points)
            and len({axes_key(axes) for axes in points}) == len(points)
        )
        or not all(isinstance(sha, str) and SHA_PATTERN.fullmatch(sha) for sha in revisions)
        or validation.get("head") != result["head"]
        or result["start"] != expected_start
        or validation.get("problems") != []
        or validation.get("missing_points") != []
        or not isinstance(validation.get("points"), list)
    ):
        return None
    measured = {}
    for point in validation["points"]:
        if (
            not isinstance(point, dict)
            or point.get("accuracy") != "passed"
            or not isinstance(point.get("axes"), dict)
        ):
            return None
        measured[axes_key(point["axes"])] = point
    if len(measured) != len(validation["points"]):
        return None
    if points is None:
        scoped = list(measured.values())
    else:
        scoped = [measured.get(axes_key(axes), {}) for axes in points]
    if not scoped or not all(
        point.get("opponent") in OPPONENTS and is_positive_finite(point.get("direct_speedup"))
        for point in scoped
    ):
        return None
    opponents = {point["opponent"] for point in scoped}
    measurement = {
        "id": experiment_id,
        "start_from": start_from,
        "target": {"schema": claimed["schema"], "points": points},
        "count": len(scoped),
    }
    if len(opponents) == 1:
        speedups = [float(point["direct_speedup"]) for point in scoped]
        measurement.update(
            opponent=opponents.pop(),
            min_speedup=min(speedups),
            geomean_speedup=statistics.geometric_mean(speedups),
        )
    if all(
        is_positive_finite(point.get("original_ms")) and is_positive_finite(point.get("delivered_ms"))
        for point in measured.values()
    ):
        ratios = {key: p["original_ms"] / p["delivered_ms"] for key, p in measured.items()}
        selected = [ratios[axes_key(p["axes"])] for p in scoped]
        measurement["incumbent"] = {
            "min_speedup": min(selected),
            "geomean_speedup": statistics.geometric_mean(selected),
            "all_points_min": min(ratios.values()),
        }
    return measurement if "opponent" in measurement or "incumbent" in measurement else None


def calculate(status, index, output_dir, issue, now):
    if status is None:
        return {
            "status": "unconfigured",
            "goal_line": None,
            "budget_line": None,
            "deadline": None,
            "remaining": 0,
            "campaigns_per_gpu": None,
            "loop_hours": None,
            "gpu_minutes": None,
            "gpu_minutes_used": 0,
            "remaining_gpu_minutes": None,
            "experiments_running": 0,
            "experiments_completed": 0,
            "active_slugs": [],
            "targets": [],
            "measurements": [],
        }
    started = parse_time(status["started"], "the start")
    running = completed = gpu_minutes_used = 0
    active_slugs = []
    complete = index["complete"]
    measurements = []
    for run_id in sorted(index["campaigns"], key=int):
        record = index["campaigns"][run_id]
        if record["issue"] != issue or parse_time(record["created"], "created") < started:
            continue
        if status["gpu_minutes"] is not None and record.get("gpu_minutes") is None:
            complete = False
        gpu_minutes_used += record.get("gpu_minutes") or 0
        count = campaign_count_from_title({"display_title": record["title"]})
        if record["status"] != "completed":
            running += count
            title = CAMPAIGN_TITLE_PATTERN.fullmatch(record["title"])
            if (
                active_slugs is None
                or title is None
                or title.group(1) != issue
                or not SLUG_PATTERN.fullmatch(title.group(2))
                or count != 1
            ):
                active_slugs = None
            else:
                active_slugs.append(title.group(2))
            continue
        completed += count
        if record["failed"] is not None:
            if record.get("conclusion") == "success":
                complete = False
            continue
        for group in range(count):
            name = "result.json" if count == 1 else f"{group}/result.json"
            if name not in record["returned"]:
                continue
            result = read_json_file(output_dir / run_id / name)
            experiment_id = f"c{run_id}" if count == 1 else f"c{run_id}-{group}"
            measurement = (
                measure(result, status["targets"], experiment_id, issue) if isinstance(result, dict) else None
            )
            if measurement is not None:
                measurements.append({"run_id": run_id, "attempt": record["attempt"], **measurement})
    allowed = status["experiments"]
    remaining_gpu_minutes = (
        None if status["gpu_minutes"] is None else status["gpu_minutes"] - gpu_minutes_used
    )
    if not status["targets"]:
        state = "unconfigured"
    elif not complete:
        state = "incomplete"
    elif status["deadline"] is not None and now + timedelta(minutes=MIN_POD_MINUTES) > parse_time(
        status["deadline"], "the cutoff"
    ):
        state = "deadline"
    elif (
        allowed is not None
        and running + completed >= allowed
        or remaining_gpu_minutes is not None
        and remaining_gpu_minutes < MIN_POD_MINUTES
    ):
        state = "budget"
    else:
        state = "active"
    remaining = 0
    if state == "active":
        remaining = None if allowed is None else allowed - running - completed
    return {
        "status": state,
        "goal_line": status["goal_line"],
        "budget_line": status["budget_line"],
        "deadline": status["deadline"],
        "remaining": remaining,
        "campaigns_per_gpu": status["campaigns_per_gpu"],
        "loop_hours": status["loop_hours"],
        "gpu_minutes": status["gpu_minutes"],
        "gpu_minutes_used": gpu_minutes_used,
        "remaining_gpu_minutes": None if remaining_gpu_minutes is None else max(remaining_gpu_minutes, 0),
        "experiments_running": running,
        "experiments_completed": completed,
        "active_slugs": active_slugs,
        "targets": status["targets"],
        "measurements": measurements,
    }
