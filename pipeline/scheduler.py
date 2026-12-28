"""
Runs the daily refresh on a schedule where there is no systemd (deploy/docker-compose.pc.yml):

    python -m pipeline.scheduler

The same times as deploy/install-daily-job.sh: `pipeline.daily` at 06:00 and 18:00 UTC, Fridays at
17:15 and Tuesdays at 16:00 UK time, plus `pipeline.daily --before-deadline` every half hour, which
exits at once unless a deadline is 45-105 minutes away. One job at a time. A slot missed while the
computer was off or asleep is caught up once, on the next check; the last slot run is kept in
LIVE_DATA_DIR/scheduler.json.
"""
import json
import logging
import os
import subprocess
import sys
import time
from datetime import datetime, time as clock, timedelta, timezone
from typing import Optional
from zoneinfo import ZoneInfo

from pipeline.current_season import LIVE_DATA_DIR

logger = logging.getLogger("pipeline.scheduler")

LONDON = ZoneInfo("Europe/London")
# (weekday or None for every day, local time, zone)
SLOTS = (
    (None, clock(6, 0), timezone.utc),
    (None, clock(18, 0), timezone.utc),
    (4, clock(17, 15), LONDON),
    (1, clock(16, 0), LONDON),
)
DEADLINE_CHECK = timedelta(minutes=30)
POLL_SECONDS = 60
JOB_TIMEOUT = 90 * 60
STATE_NAME = "scheduler.json"


def latest_slot(now: datetime) -> datetime:
    """The most recent scheduled time at or before `now` (UTC)."""
    due = []
    for weekday, at, zone in SLOTS:
        today = now.astimezone(zone).date()
        for back in range(8):
            day = today - timedelta(days=back)
            slot = datetime.combine(day, at, tzinfo=zone)
            if slot <= now and weekday in (None, day.weekday()):
                due.append(slot.astimezone(timezone.utc))
                break
    return max(due)


def _state_path(live_dir: str) -> str:
    return os.path.join(live_dir, STATE_NAME)


def last_run_slot(live_dir: str) -> Optional[datetime]:
    try:
        with open(_state_path(live_dir), encoding="utf-8") as f:
            return datetime.fromisoformat(json.load(f)["last_slot"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def save_slot(live_dir: str, slot: datetime) -> None:
    os.makedirs(live_dir, exist_ok=True)
    path = _state_path(live_dir)
    with open(f"{path}.tmp", "w", encoding="utf-8") as f:
        json.dump({"last_slot": slot.isoformat()}, f)
    os.replace(f"{path}.tmp", path)


def run_job(*args: str) -> int:
    logger.info("Running pipeline.daily %s", " ".join(args))
    try:
        code = subprocess.run([sys.executable, "-m", "pipeline.daily", *args], timeout=JOB_TIMEOUT).returncode
    except subprocess.TimeoutExpired:
        logger.error("pipeline.daily stopped after %d minutes", JOB_TIMEOUT // 60)
        return 1
    logger.log(logging.INFO if code == 0 else logging.ERROR, "pipeline.daily exited %d", code)
    return code


def tick(live_dir: str, now: datetime, last_check: Optional[datetime], job=run_job) -> Optional[datetime]:
    """Run whatever is due at `now`; returns when the deadline check last ran."""
    slot = latest_slot(now)
    last = last_run_slot(live_dir)
    if last is None or slot > last:
        save_slot(live_dir, slot)      # before the run: a job that crashes isn't retried in a loop
        job()
        return last_check
    if last_check is None or now - last_check >= DEADLINE_CHECK:
        job("--before-deadline")
        return now
    return last_check


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logger.info("Scheduler started")
    last_check = None
    while True:
        try:
            last_check = tick(LIVE_DATA_DIR, datetime.now(timezone.utc), last_check)
        except Exception:  # noqa: BLE001 - keep the schedule alive
            logger.exception("Scheduler tick failed")
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    sys.exit(main())
