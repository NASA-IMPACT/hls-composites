"""Submitting backfill units to AWS Batch, under queue-depth backpressure."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Any

import boto3
from batch_event_job_monitor import JobGroup, S3RecordStore, submit_job
from botocore.config import Config

from hls_composites.backfill.outcomes import EXIT_CODE_OUTCOMES
from hls_composites.models import JOB_TYPE, YearMonth, composite_id

logger = logging.getLogger(__name__)

ACTIVE_JOB_STATUSES = ("SUBMITTED", "PENDING", "RUNNABLE", "STARTING", "RUNNING")
"""Every Batch job status before a job reaches a terminal state."""


def batch_client(region_name: str | None = None) -> Any:
    """A Batch client that backs off rather than failing when throttled."""
    return boto3.client(
        "batch",
        region_name=region_name,
        config=Config(retries={"mode": "adaptive", "max_attempts": 10}),
    )


def container_overrides(
    tile_id: str, year_month: YearMonth, output_bucket: str
) -> dict[str, Any]:
    """The SubmitJob `containerOverrides` that run one tile-month composite."""
    return {
        "command": ["--tile-id", tile_id, "--year-month", str(year_month)],
        "environment": [{"name": "OUTPUT_BUCKET", "value": output_bucket}],
    }


@dataclass
class BackfillSubmitter:
    """Submits one composite job per unit of work to a single queue.

    `record_store` is the job monitor's record store. Only resubmissions
    need it, to find each entity's next attempt.
    """

    client: Any
    job_queue: str
    job_definition: str
    output_bucket: str
    record_store: S3RecordStore | None = None

    def active_jobs_below_threshold(self, threshold: int) -> bool:
        """Whether fewer than `threshold` jobs are in a pre-terminal state.

        Stops counting as soon as the threshold is crossed, so a deep queue
        costs no more API calls than a shallow one.
        """
        paginator = self.client.get_paginator("list_jobs")
        count = 0
        for status in ACTIVE_JOB_STATUSES:
            for page in paginator.paginate(jobQueue=self.job_queue, jobStatus=status):
                count += len(page.get("jobSummaryList", []))
                if count >= threshold:
                    return False
        return count < threshold

    def submit_unit(
        self, tile_id: str, year_month: YearMonth, *, resubmit: bool = False
    ) -> str:
        """Submit one tile-month, tagged for the job monitor. Returns the job id.

        With `resubmit`, the job runs as the entity's next attempt, so it
        gets its own record. Otherwise it runs as attempt 1.

        Raises
        ------
        ValueError
            If `resubmit` is set and the submitter has no `record_store`.
        """
        period = str(year_month)
        job_group = JobGroup.new(
            job_type=JOB_TYPE,
            partition_fields={"year_month": period},
            input_entity_ids=[f"{tile_id}_{period}"],
            output_entity_id=composite_id(tile_id, year_month.date_range()),
        )
        if resubmit:
            job_group = replace(job_group, attempt=self.next_attempt(job_group))
        return submit_job(
            batch_client=self.client,
            build_submit_job_params=lambda group: {
                "jobName": group.batch_job_name(),
                "jobQueue": self.job_queue,
                "jobDefinition": self.job_definition,
                "containerOverrides": container_overrides(
                    tile_id, year_month, self.output_bucket
                ),
            },
            job_group=job_group,
        )

    def next_attempt(self, job_group: JobGroup) -> int:
        """The attempt after the latest one the monitor recorded for the group."""
        if self.record_store is None:
            raise ValueError("resubmitting needs a record_store")
        return self.record_store.next_group_attempt(
            job_type=job_group.job_type,
            partition_fields=job_group.partition_fields,
            input_entity_ids=job_group.input_entity_ids,
            states=EXIT_CODE_OUTCOMES.states(),
        )

    def submit_units(
        self, units: Iterable[tuple[str, YearMonth]], *, resubmit: bool = False
    ) -> int:
        """Submit `(tile_id, year_month)` pairs in order, returning how many landed.

        Stops at the first failure. The caller advances its cursor by the
        returned count, so stopping leaves no unsubmitted hole below it.
        """
        submitted = 0
        for tile_id, year_month in units:
            try:
                self.submit_unit(tile_id, year_month, resubmit=resubmit)
            except Exception:
                logger.exception(
                    "SubmitJob failed for %s %s; stopping after %d",
                    tile_id,
                    year_month,
                    submitted,
                )
                break
            submitted += 1
            if submitted % 100 == 0:
                logger.info("Submitted %d units", submitted)
        return submitted
