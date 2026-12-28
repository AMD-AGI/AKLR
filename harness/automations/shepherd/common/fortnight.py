"""The fortnight that the release and the stack upgrade share. Cron cannot express it."""

from datetime import date, datetime, timedelta, timezone

BEIJING = timezone(timedelta(hours=8))
# Releases are on this Friday and every second one after it. The stack check runs on the Sunday of the same week.
FIRST_RELEASE = date(2026, 12, 11)


def beijing_today():
    return datetime.now(BEIJING).date()


def off_week_reason(day):
    """Why a fortnightly process does not run on this day. Empty when it does."""
    is_release_week = (day - FIRST_RELEASE).days // 7 % 2 == 0
    return "" if is_release_week else f"{day} is in an off week of the fortnightly schedule"
