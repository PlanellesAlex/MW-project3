"""Mapping between working hours and calendar time for the optional calendar study.

Assumption (from the assignment): Monday-to-Friday, 09:00-17:00, i.e. 8 working
hours per working day. Tasks are non-preemptive but may span non-working periods.
"""
from datetime import datetime, timedelta

WORK_START = 9
WORK_END = 17
HOURS_PER_DAY = WORK_END - WORK_START


def is_working_day(day: datetime) -> bool:
    return day.weekday() < 5  # Monday..Friday


def add_working_hours(start: datetime, hours: int) -> datetime:
    """Return the timestamp reached after `hours` working hours from `start`."""
    if hours < 0:
        raise ValueError("hours must be non-negative")
    current = start
    remaining = hours
    while remaining > 0:
        if not is_working_day(current):
            current = datetime.combine((current + timedelta(days=1)).date(),
                                       datetime.min.time()) + timedelta(hours=WORK_START)
            continue
        if current.hour < WORK_START:
            current = current.replace(hour=WORK_START, minute=0, second=0, microsecond=0)
        elif current.hour >= WORK_END:
            current = datetime.combine((current + timedelta(days=1)).date(),
                                       datetime.min.time()) + timedelta(hours=WORK_START)
            continue

        available = (WORK_END - current.hour) * 60 - current.minute
        if remaining * 60 <= available:
            return current + timedelta(hours=remaining)
        remaining -= available / 60
        current = datetime.combine((current + timedelta(days=1)).date(),
                                   datetime.min.time()) + timedelta(hours=WORK_START)
    return current


def working_hours_between(start: datetime, end: datetime) -> float:
    """Number of working hours in [start, end)."""
    total = 0.0
    current = start
    while current < end:
        if is_working_day(current) and WORK_START <= current.hour < WORK_END:
            step = min(end, current.replace(minute=0, second=0, microsecond=0)
                       + timedelta(hours=1)) - current
            total += step.total_seconds() / 3600
            current += step
        else:
            nxt = (current + timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)
            current = min(nxt, end)
    return total


def calendar_makespan(working_hours: int, start: datetime | None = None) -> dict:
    """Finish time and elapsed calendar time for a schedule of given working length."""
    start = start or datetime(2026, 1, 5, WORK_START)  # a Monday, 09:00
    finish = add_working_hours(start, working_hours)
    return {
        "start": start,
        "finish": finish,
        "working_hours": working_hours,
        "calendar_hours": (finish - start).total_seconds() / 3600,
        "working_days": working_hours / HOURS_PER_DAY,
    }
