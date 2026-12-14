"""Picking tile-months to re-run from the job monitor's `records` table."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from hls_composites.backfill.submit import ACTIVE_JOB_STATUSES
from hls_composites.models import JOB_TYPE, YearMonth

AWAITING = "AWAITING"
"""State of a job that is queued or running, as far as the monitor knows."""

DESCRIBE_JOBS_BATCH_SIZE = 100
"""Most job ids Batch accepts in one DescribeJobs call."""


def sql_list(values: Iterable[object]) -> str:
    """`values` as quoted SQL literals, for an IN list."""
    return ", ".join(f"'{value}'" for value in values)


def latest_records_sql(database: str, year_months: list[YearMonth] | None) -> str:
    """SQL selecting each entity's latest record.

    The latest record is the one with the newest event. A fresh submission
    starts at attempt 1, so it can have a lower attempt than an older record.
    """
    year_month_filter = ""
    if year_months:
        year_month_filter = f"\n    AND year_month IN ({sql_list(year_months)})"
    return f"""
SELECT input_entity_id, year_month, current_state, batch_job_id,
       last_event_timestamp
FROM (
  SELECT *,
         ROW_NUMBER() OVER (
           PARTITION BY job_type, input_entity_id
           ORDER BY last_event_timestamp DESC, attempt DESC
         ) AS rn
  FROM "{database}"."records"
  WHERE job_type = '{JOB_TYPE}'{year_month_filter}
)
WHERE rn = 1
"""


def stale_awaiting_sql(hours: int) -> str:
    """SQL condition matching an AWAITING record with no event for `hours`.

    Record timestamps are UTC without a zone, so the cutoff drops its zone too.
    """
    if hours <= 0:
        raise ValueError(f"hours must be positive: {hours}")
    return (
        f"(current_state = '{AWAITING}' AND last_event_timestamp < "
        f"CAST(current_timestamp - INTERVAL '{hours}' HOUR AS timestamp(6)))"
    )


def active_batch_jobs(batch: Any, job_ids: Iterable[str]) -> set[str]:
    """The ids in `job_ids` that Batch still has queued or running.

    Batch forgets jobs some days after they finish. A job it no longer
    knows is not active.
    """
    ids = sorted(set(job_ids))
    active: set[str] = set()
    for start in range(0, len(ids), DESCRIBE_JOBS_BATCH_SIZE):
        chunk = ids[start : start + DESCRIBE_JOBS_BATCH_SIZE]
        for job in batch.describe_jobs(jobs=chunk).get("jobs", []):
            if job["status"] in ACTIVE_JOB_STATUSES:
                active.add(job["jobId"])
    return active
