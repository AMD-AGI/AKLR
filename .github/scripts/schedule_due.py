# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Whether a 5-field cron matches the hour ending at this workflow's tick.

GitHub Actions cannot read a repository variable from on.schedule, so the workflow wakes
every hour. This reports due when the cron matches any UTC minute in (tick - 1 hour, tick].
A cron that matches several times in that hour is still due only once.

SCHEDULE_AT, an ISO 8601 time such as the run's created_at, stands for now, so a tick that waited
in a concurrency queue, or a re-run, is judged by when it was triggered.
"""

from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone

MONTHS = {
    name: index for index, name in enumerate("JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split(), 1)
}
DAYS = {name: index for index, name in enumerate("SUN MON TUE WED THU FRI SAT".split())}
LIMITS = {"minute": (0, 59), "hour": (0, 23), "day": (1, 31), "month": (1, 12), "weekday": (0, 7)}
NAMES = {"month": MONTHS, "weekday": DAYS}


class CronError(ValueError):
    pass


def _number(text: str, kind: str) -> int:
    names = NAMES.get(kind)
    if names and text.upper() in names:
        return names[text.upper()]
    if not text.isdigit():
        raise CronError(f"{kind} has {text!r}")
    value = int(text)
    low, high = LIMITS[kind]
    if not low <= value <= high:
        raise CronError(f"{kind} {value} is outside {low}-{high}")
    return value


def _field(text: str, kind: str) -> tuple[set[int], bool]:
    """Values the field matches, and whether it is an unrestricted `*`."""
    low, high = LIMITS[kind]
    if kind == "weekday":
        high = 6
    values: set[int] = set()
    for part in text.split(","):
        base, slash, step_text = part.partition("/")
        if not base or (slash and (not step_text.isdigit() or int(step_text) < 1)):
            raise CronError(f"{kind} has {part!r}")
        step = int(step_text) if slash else 1
        if base == "*":
            start, stop = low, high
        elif "-" in base:
            left, right = base.split("-", 1)
            start, stop = _number(left, kind), _number(right, kind)
            if start > stop:
                raise CronError(f"{kind} range {part} is reversed")
        else:
            start = _number(base, kind)
            stop = high if slash else start
        for value in range(start, stop + 1, step):
            values.add(0 if kind == "weekday" and value == 7 else value)
    if not values:
        raise CronError(f"{kind} matches nothing")
    return values, text == "*"


def parse(expression: str) -> tuple[list[set[int]], tuple[bool, bool]]:
    """Five fields, plus whether day-of-month and day-of-week were unrestricted `*`."""
    fields = expression.split()
    if len(fields) != 5:
        raise CronError(f"a cron needs 5 fields, not {expression!r}")
    parsed = [_field(field, kind) for field, kind in zip(fields, LIMITS)]
    return [values for values, _ in parsed], (parsed[2][1], parsed[4][1])


def matches(fields: list[set[int]], stars: tuple[bool, bool], moment: datetime) -> bool:
    minute, hour, day, month, weekday = fields
    day_star, weekday_star = stars
    cron_weekday = (moment.weekday() + 1) % 7
    if moment.minute not in minute or moment.hour not in hour or moment.month not in month:
        return False
    day_ok, weekday_ok = moment.day in day, cron_weekday in weekday
    if day_star and weekday_star:
        return True
    if day_star:
        return weekday_ok
    if weekday_star:
        return day_ok
    return day_ok or weekday_ok


def tick(now: datetime, minute: int) -> datetime:
    """The latest UTC tick at this minute that is not after now."""
    if not 0 <= minute <= 59:
        raise CronError(f"tick minute {minute} is outside 0-59")
    end = now.replace(minute=minute, second=0, microsecond=0)
    if now < end:
        end -= timedelta(hours=1)
    return end


def due(expression: str, now: datetime, tick_minute: int) -> bool:
    fields, stars = parse(expression)
    end = tick(now, tick_minute)
    moment = end - timedelta(minutes=59)
    while moment <= end:
        if matches(fields, stars, moment):
            return True
        moment += timedelta(minutes=1)
    return False


def main() -> int:
    expression = os.environ.get("SCHEDULE_CRON", "").strip() or os.environ["SCHEDULE_DEFAULT"].strip()
    try:
        tick_minute = int(os.environ["SCHEDULE_TICK_MINUTE"])
        at = os.environ.get("SCHEDULE_AT", "").strip()
        now = (
            datetime.fromisoformat(at.replace("Z", "+00:00")).astimezone(timezone.utc)
            if at
            else datetime.now(timezone.utc)
        ).replace(tzinfo=None)
        matched = due(expression, now, tick_minute)
        end = tick(now, tick_minute)
    except (CronError, KeyError, ValueError) as error:
        print(f"::error::Invalid schedule cron {expression!r}: {error}", file=sys.stderr)
        return 1
    print(
        f"schedule {expression!r} {'matches' if matched else 'does not match'} "
        f"{(end - timedelta(hours=1)).strftime('%Y-%m-%dT%H:%M')} < t <= {end.strftime('%Y-%m-%dT%H:%M')} UTC"
    )
    if output := os.environ.get("GITHUB_OUTPUT"):
        with open(output, "a") as handle:
            handle.write(f"due={'true' if matched else 'false'}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
