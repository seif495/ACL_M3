from datetime import datetime, timedelta, timezone

from pipeline import scheduler as sc


def utc(*args):
    return datetime(*args, tzinfo=timezone.utc)


def test_latest_slot_daily_and_uk_times():
    assert sc.latest_slot(utc(2026, 12, 28, 5, 59)) == utc(2026, 12, 27, 18, 0)     # Monday
    assert sc.latest_slot(utc(2026, 12, 28, 6, 0)) == utc(2026, 12, 28, 6, 0)
    assert sc.latest_slot(utc(2026, 12, 29, 16, 30)) == utc(2026, 12, 29, 16, 0)    # Tuesday, winter
    assert sc.latest_slot(utc(2026, 8, 25, 15, 30)) == utc(2026, 8, 25, 15, 0)      # Tuesday, summer time
    assert sc.latest_slot(utc(2027, 1, 1, 17, 30)) == utc(2027, 1, 1, 17, 15)       # Friday


def test_missed_slots_run_once_then_deadline_checks(tmp_path):
    jobs = []
    now = utc(2026, 12, 28, 20, 0)
    check = sc.tick(str(tmp_path), now, None, job=lambda *a: jobs.append(a))
    assert jobs == [()]                                       # several missed slots, one run
    check = sc.tick(str(tmp_path), now + timedelta(minutes=1), check, job=lambda *a: jobs.append(a))
    assert jobs == [(), ("--before-deadline",)]
    check = sc.tick(str(tmp_path), now + timedelta(minutes=2), check, job=lambda *a: jobs.append(a))
    assert len(jobs) == 2
    sc.tick(str(tmp_path), now + timedelta(minutes=31), check, job=lambda *a: jobs.append(a))
    assert len(jobs) == 3


def test_a_failing_job_isnt_retried_until_the_next_slot(tmp_path):
    def boom(*_):
        raise RuntimeError("x")
    now = utc(2026, 12, 28, 7, 0)
    try:
        sc.tick(str(tmp_path), now, None, job=boom)
    except RuntimeError:
        pass
    assert sc.last_run_slot(str(tmp_path)) == utc(2026, 12, 28, 6, 0)
