import pytest

from hls_composites.backfill.records import (
    active_batch_jobs,
    latest_records_sql,
    sql_list,
    stale_awaiting_sql,
)
from hls_composites.models import YearMonth


class FakeBatch:
    def __init__(self, statuses):
        self.statuses = statuses
        self.calls = []

    def describe_jobs(self, *, jobs):
        self.calls.append(list(jobs))
        return {
            "jobs": [
                {"jobId": job_id, "status": self.statuses[job_id]}
                for job_id in jobs
                if job_id in self.statuses
            ]
        }


def test_active_batch_jobs_keeps_only_pre_terminal_jobs():
    batch = FakeBatch({"queued": "RUNNABLE", "running": "RUNNING", "done": "FAILED"})

    active = active_batch_jobs(batch, ["queued", "running", "done", "forgotten"])

    assert active == {"queued", "running"}


def test_active_batch_jobs_chunks_requests_at_the_batch_limit():
    batch = FakeBatch({})

    active_batch_jobs(batch, [f"job-{i}" for i in range(250)])

    assert [len(call) for call in batch.calls] == [100, 100, 50]


def test_active_batch_jobs_makes_no_call_for_no_ids():
    batch = FakeBatch({})
    assert active_batch_jobs(batch, []) == set()
    assert batch.calls == []


def test_latest_records_sql_filters_months_only_when_given():
    assert "year_month IN" not in latest_records_sql("db", None)
    sql = latest_records_sql("db", [YearMonth(2026, 6), YearMonth(2026, 7)])
    assert "year_month IN ('2026-06', '2026-07')" in sql


def test_latest_records_sql_orders_by_newest_event_then_attempt():
    sql = latest_records_sql("db", None)
    assert "ORDER BY last_event_timestamp DESC, attempt DESC" in sql
    assert sql.rstrip().endswith("WHERE rn = 1")


def test_stale_awaiting_sql_uses_the_hour_cutoff():
    sql = stale_awaiting_sql(24)
    assert "current_state = 'AWAITING'" in sql
    assert "INTERVAL '24' HOUR" in sql


def test_stale_awaiting_sql_rejects_non_positive_hours():
    with pytest.raises(ValueError, match="positive"):
        stale_awaiting_sql(0)


def test_sql_list_quotes_each_value():
    assert sql_list(["A", "B"]) == "'A', 'B'"
