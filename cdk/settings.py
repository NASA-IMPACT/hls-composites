import datetime as dt
from typing import Annotated, Any, Literal

from aws_cdk import aws_logs as logs
from pydantic import BeforeValidator
from pydantic_settings import BaseSettings, NoDecode


def split_comma_separated(value: Any) -> Any:
    """Split a comma-separated string into a list, leaving other values alone."""
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return value


CommaSeparated = Annotated[list[str], NoDecode, BeforeValidator(split_comma_separated)]
"""A list settable from an environment variable as `a,b,c`."""


class StackSettings(BaseSettings):
    """Deployment settings for HLS monthly composite processing.

    Every field is read from an environment variable so that GitHub Actions can
    override any of them per deployment environment.
    """

    STACK_NAME: str
    STAGE: Literal["dev", "prod"]

    MCP_ACCOUNT_ID: str
    MCP_ACCOUNT_REGION: str = "us-west-2"
    MCP_IAM_PERMISSION_BOUNDARY_ARN: str

    VPC_ID: str

    # ----- Buckets
    # Bucket of HLS granules the composites are built from
    INPUT_BUCKET_NAME: str
    # Buckets the monthly composites are written to, one per feeder. The job
    # definition sets neither; each feeder names its bucket at submit time.
    BACKFILL_OUTPUT_BUCKET_NAME: str
    FORWARD_OUTPUT_BUCKET_NAME: str
    # Key prefix within either bucket, e.g. "M30/data". Empty writes at the root.
    OUTPUT_PREFIX: str = "M30/data"

    # Bucket the job monitor writes records, state pointers, and output index
    # entries to. Created by the batch-event-job-monitor ProcessingBucket
    # construct, which also configures its S3 Inventories.
    # Prefix, not a full name: the bucket is created in the account regional
    # namespace, so CloudFormation forms the name as
    # {prefix}-{account}-{region}-an. That namespace is reserved to this
    # account, so the name cannot be claimed or re-created by another one, and
    # the same prefix templates cleanly across accounts and regions. The suffix
    # counts against S3's 63-character limit, leaving 37 for the prefix.
    PROCESSING_BUCKET_NAME_PREFIX: str
    # Parent prefix every job monitor key is written under (records, state,
    # outputs, inventories, rollup). Changing it on a live bucket orphans
    # everything written under the old value.
    PROCESSING_KEY_PREFIX: str = "logging"
    # Root the S3 Inventory reports are delivered under, relative to
    # PROCESSING_KEY_PREFIX
    INVENTORY_PREFIX: str = "inventories/"

    # ----- LPDAAC access
    # Role from `hls-vi-historical-orchestration` that LPDAAC bucket policies grant
    # read access to. Our job role is allowed to assume it; that only takes effect
    # once the role's own trust policy names our job role.
    LPDAAC_READER_ROLE_ARN: str | None = None

    # ----- Composite processing
    PROCESSING_CONTAINER_ECR_URI: str
    PROCESSING_JOB_VCPU: int = 2
    PROCESSING_JOB_MEMORY_MB: int = 3_600
    PROCESSING_JOB_RETRY_ATTEMPTS: int = 3
    PROCESSING_JOB_TIMEOUT_MINUTES: int = 30
    # Threads dask reads and composites with inside each job. Unset uses dask's
    # default of one per core on the host instance, not per reserved vCPU, so
    # throughput and peak memory then vary with whichever instance Batch picks.
    # Band reads are I/O-bound, so more threads than vCPUs can pay off; each
    # thread holds a decoded band in memory.
    PROCESSING_JOB_DASK_NUM_WORKERS: int | None = None
    # Custom log group (otherwise logs land in the catch-all AWS Batch log group)
    PROCESSING_LOG_GROUP_NAME: str
    PROCESSING_LOG_RETENTION: logs.RetentionDays = logs.RetentionDays.ONE_MONTH

    # ----- Job monitoring
    # The monitoring queues are created and named by the MonitoringQueues
    # construct; their URLs come out as stack outputs.
    # Attempts a job gets before a retryable failure becomes terminal
    JOB_RETRY_MAX_ATTEMPTS: int = 3

    # ----- Athena / Glue
    ATHENA_DATABASE_NAME: str
    # Anchor for the inventory tables' `dt` partition projection. Its time of day
    # must match the hour S3 delivers inventory reports.
    ATHENA_INVENTORY_START_DATETIME: dt.datetime
    # Start of the `year_month` partition projection range
    YEAR_MONTH_PARTITION_START: str = "2013-01"

    # ----- Historical backfill
    SCHEDULE_BACKFILL: bool = False
    BACKFILL_SCHEDULE_RATE_MINUTES: int = 5
    # Units submitted per tick. Serial SubmitJob runs about 12/second.
    BACKFILL_SUBMIT_COUNT: int = 2_000
    # Queue-depth ceiling. Actual depth peaks near this plus BACKFILL_SUBMIT_COUNT,
    # since the check happens once at the start of a tick.
    BACKFILL_MAX_ACTIVE_JOBS: int = 5_000
    BACKFILL_PLAN_KEY: str = "plans/backfill.json"
    # Frozen for the life of the historical run: its cursors are positional
    # indices into this list. Kept separate from the live list so that revising
    # the live one does not halt a backfill that has weeks left to run.
    BACKFILL_TILE_LIST_KEY: str = "tiles/backfill.txt"

    # ----- Forward processing
    SCHEDULE_FORWARD: bool = False
    FORWARD_SCHEDULE_RATE_MINUTES: int = 5
    FORWARD_SUBMIT_COUNT: int = 2_000
    # Deliberately above BACKFILL_MAX_ACTIVE_JOBS. Both feeders share one queue
    # and read the same depth, so ordering the ceilings is what keeps a saturated
    # backfill from starving forward work.
    FORWARD_MAX_ACTIVE_JOBS: int = 8_000
    FORWARD_PLAN_KEY: str = "plans/forward.json"
    # The live list, edited by hand as the tile set changes. The opener reads it
    # and snapshots a frozen copy per month, so it stays editable.
    FORWARD_TILE_LIST_KEY: str = "tiles/current.txt"
    SCHEDULE_MONTH_OPENER: bool = True
    # Day of the month the opener fires, composing the month that just ended.
    # A lag, not a completeness guarantee: HLS withholds tiles above its cloud
    # threshold, so no signal says a tile-month is finished.
    MONTH_OPENER_DAY: int = 14

    # ----- AWS Batch cluster
    # Reference to the SSM parameter describing the AMI _or_ the AMI ID itself.
    # If using SSM to resolve the AMI ID, prefix with `resolve:ssm:`.
    MCP_AMI_ID: str = "resolve:ssm:/mcp/amis/aml2023-ecs"

    # Cluster instance classes. An empty list lets AWS Batch pick "optimal" classes.
    BATCH_INSTANCE_CLASSES: CommaSeparated = [
        "C5",
        "C5A",
        "C6A",
        "C6I",
        "M5",
        "M5A",
        "M6A",
        "M6I",
    ]

    # Cluster scaling max
    BATCH_MAX_VCPU: int = 16

    # Root EBS volume size of each Batch instance. Every job on an instance
    # downloads its input bands to this volume: about 30 MB per granule, so
    # about 7 GB for a 225-granule month.
    BATCH_INSTANCE_VOLUME_GB: int = 100
