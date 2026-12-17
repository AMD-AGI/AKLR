import json
import re
import sys
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from campaign.runtime.campaign_io import MIN_LOOP_MINUTES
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
TABLE_CELL_SEPARATOR_PATTERN = re.compile(r"(?<!\\)\|")
TABLE_DELIMITER_CELL_PATTERN = re.compile(r":?-+:?")
CODE_SPAN_PATTERN = re.compile(r"`([^`]+)`")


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


def table_cells(line):
    line = line.strip()
    if len(line) < 2 or not line.startswith("|") or not line.endswith("|"):
        return None
    return [cell.strip() for cell in TABLE_CELL_SEPARATOR_PATTERN.split(line[1:-1])]


def read_targets(body):
    targets, header, columns = [], None, None
    for line in body.split("\n"):
        cells = table_cells(line)
        if cells is None:
            header = columns = None
        elif columns is not None:
            if "Track" in columns and len(cells) == len(columns):
                row = dict(zip(columns, cells))
                codes = CODE_SPAN_PATTERN.findall(cells[0])
                slugs = [code.removeprefix("target:") for code in codes if code.startswith("target:")]
                if (
                    not codes
                    or not SCHEMA_PATTERN.fullmatch(codes[0])
                    or len(slugs) != 1
                    or not SLUG_PATTERN.fullmatch(slugs[0])
                    or row.get("Status") not in TARGET_STATUSES
                ):
                    raise ValueError(
                        f"the row {cells[0]!r} does not start with a schema path and one `target:<slug>`"
                        f" or has no Status of {', '.join(TARGET_STATUSES)}"
                    )
                targets.append({"slug": slugs[0], "schema": codes[0], "status": row["Status"]})
        elif (
            header is not None
            and len(cells) == len(header)
            and all(TABLE_DELIMITER_CELL_PATTERN.fullmatch(cell) for cell in cells)
        ):
            columns = header
        else:
            header = cells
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


def calculate(status, index, issue, now):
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
        }
    started = parse_time(status["started"], "the start")
    running = completed = gpu_minutes_used = 0
    active_slugs = []
    complete = index["complete"]
    for run_id in sorted(index["campaigns"], key=int):
        record = index["campaigns"][run_id]
        if record["issue"] != issue or parse_time(record["created"], "created") < started:
            continue
        if status["gpu_minutes"] is not None and record.get("gpu_minutes") is None:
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
    remaining = None if status["experiments"] is None else status["experiments"] - running - completed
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
        remaining is not None
        and remaining <= 0
        or remaining_gpu_minutes is not None
        and remaining_gpu_minutes < MIN_POD_MINUTES
    ):
        state = "budget"
    else:
        state = "active"
    return {
        "status": state,
        "goal_line": status["goal_line"],
        "budget_line": status["budget_line"],
        "deadline": status["deadline"],
        "remaining": remaining if state == "active" else 0,
        "campaigns_per_gpu": status["campaigns_per_gpu"],
        "loop_hours": status["loop_hours"],
        "gpu_minutes": status["gpu_minutes"],
        "gpu_minutes_used": gpu_minutes_used,
        "remaining_gpu_minutes": None if remaining_gpu_minutes is None else max(remaining_gpu_minutes, 0),
        "experiments_running": running,
        "experiments_completed": completed,
        "active_slugs": active_slugs,
        "targets": status["targets"],
    }
