from typing import Any

from aws_cdk import (
    CfnOutput,
    Stack,
    aws_ec2 as ec2,
    aws_iam as iam,
    aws_s3 as s3,
)
from constructs import Construct

from hls_constructs import (
    BatchInfra,
    BatchJob,
    FeederFunction,
    JobMonitoring,
    MonthOpenerFunction,
)
from settings import StackSettings


class HlsCompositesStack(Stack):
    """AWS Batch infrastructure for HLS monthly composite processing."""

    def __init__(
        self, scope: Construct, stack_id: str, *, settings: StackSettings, **kwargs: Any
    ) -> None:
        super().__init__(scope, stack_id, **kwargs)

        # Apply the IAM permission boundary to the entire stack
        boundary = iam.ManagedPolicy.from_managed_policy_arn(
            self,
            "PermissionBoundary",
            settings.MCP_IAM_PERMISSION_BOUNDARY_ARN,
        )
        iam.PermissionsBoundary.of(self).apply(boundary)

        # ----------------------------------------------------------------------
        # Networking
        # ----------------------------------------------------------------------
        self.vpc = ec2.Vpc.from_lookup(self, "VPC", vpc_id=settings.VPC_ID)

        # ----------------------------------------------------------------------
        # Buckets
        # ----------------------------------------------------------------------
        self.input_bucket = s3.Bucket.from_bucket_name(
            self,
            "InputBucket",
            bucket_name=settings.INPUT_BUCKET_NAME,
        )
        self.backfill_output_bucket = s3.Bucket.from_bucket_name(
            self,
            "BackfillOutputBucket",
            bucket_name=settings.BACKFILL_OUTPUT_BUCKET_NAME,
        )
        self.forward_output_bucket = s3.Bucket.from_bucket_name(
            self,
            "ForwardOutputBucket",
            bucket_name=settings.FORWARD_OUTPUT_BUCKET_NAME,
        )
        # ----------------------------------------------------------------------
        # AWS Batch infrastructure
        # ----------------------------------------------------------------------
        self.batch_infra = BatchInfra(
            self,
            "HLSCompositeCompute",
            vpc=self.vpc,
            instance_classes=settings.BATCH_INSTANCE_CLASSES,
            max_vcpu=settings.BATCH_MAX_VCPU,
            volume_gb=settings.BATCH_INSTANCE_VOLUME_GB,
            ami_id=settings.MCP_AMI_ID,
            stage=settings.STAGE,
            job_queue_name=f"hls-composites-{settings.STAGE}-job-queue",
        )

        # ----------------------------------------------------------------------
        # Composite processing job
        # ----------------------------------------------------------------------
        environment = {
            "PYTHONUNBUFFERED": "TRUE",
            "HLS_BUCKET": settings.INPUT_BUCKET_NAME,
        }
        if settings.OUTPUT_PREFIX:
            environment["OUTPUT_PREFIX"] = settings.OUTPUT_PREFIX
        if settings.PROCESSING_JOB_DASK_NUM_WORKERS is not None:
            environment["DASK_NUM_WORKERS"] = str(
                settings.PROCESSING_JOB_DASK_NUM_WORKERS
            )
        if settings.LPDAAC_READER_ROLE_ARN:
            environment["LPDAAC_READER_ROLE_ARN"] = settings.LPDAAC_READER_ROLE_ARN

        self.processing_job = BatchJob(
            self,
            "HLSCompositeProcessing",
            container_ecr_uri=settings.PROCESSING_CONTAINER_ECR_URI,
            vcpu=settings.PROCESSING_JOB_VCPU,
            memory_mb=settings.PROCESSING_JOB_MEMORY_MB,
            retry_attempts=settings.PROCESSING_JOB_RETRY_ATTEMPTS,
            timeout_minutes=settings.PROCESSING_JOB_TIMEOUT_MINUTES,
            log_group_name=settings.PROCESSING_LOG_GROUP_NAME,
            log_retention=settings.PROCESSING_LOG_RETENTION,
            job_role_name=f"hls-composites-processing-role-{settings.STAGE}",
            job_definition_name=f"hls-composites-{settings.STAGE}-job-definition",
            environment=environment,
        )

        self.input_bucket.grant_read(self.processing_job.role)
        self.backfill_output_bucket.grant_read_write(self.processing_job.role)
        self.forward_output_bucket.grant_read_write(self.processing_job.role)

        if settings.LPDAAC_READER_ROLE_ARN:
            self.processing_job.role.add_to_policy(
                iam.PolicyStatement(
                    effect=iam.Effect.ALLOW,
                    resources=[settings.LPDAAC_READER_ROLE_ARN],
                    actions=["sts:AssumeRole"],
                )
            )

        # ----------------------------------------------------------------------
        # Job monitoring
        # ----------------------------------------------------------------------
        self.monitoring = JobMonitoring(
            self,
            "Monitoring",
            job_queue=self.batch_infra.queue,
            job_definition=self.processing_job.job_def,
            processing_bucket_name_prefix=settings.PROCESSING_BUCKET_NAME_PREFIX,
            key_prefix=settings.PROCESSING_KEY_PREFIX,
            inventory_prefix=settings.INVENTORY_PREFIX,
            retry_max_attempts=settings.JOB_RETRY_MAX_ATTEMPTS,
            stage=settings.STAGE,
            database_name=settings.ATHENA_DATABASE_NAME,
            inventory_start_datetime=settings.ATHENA_INVENTORY_START_DATETIME,
            year_month_start=settings.YEAR_MONTH_PARTITION_START,
        )

        # ----------------------------------------------------------------------
        # Job submission: one feeder per plan, sharing the queue
        # ----------------------------------------------------------------------
        self.backfill = FeederFunction(
            self,
            "Backfill",
            processing_bucket=self.monitoring.processing_bucket.bucket,
            key_prefix=self.monitoring.processing_bucket.key_prefix,
            job_queue=self.batch_infra.queue,
            job_definition=self.processing_job.job_def,
            job_definition_arn=self.processing_job.job_def_arn_without_revision,
            output_bucket=self.backfill_output_bucket,
            tile_list_key=settings.BACKFILL_TILE_LIST_KEY,
            plan_key=settings.BACKFILL_PLAN_KEY,
            max_active_jobs=settings.BACKFILL_MAX_ACTIVE_JOBS,
            submit_count=settings.BACKFILL_SUBMIT_COUNT,
            schedule_rate_minutes=settings.BACKFILL_SCHEDULE_RATE_MINUTES,
            enabled=settings.SCHEDULE_BACKFILL,
        )

        # Its own plan, output bucket, and queue-depth ceiling.
        self.forward = FeederFunction(
            self,
            "Forward",
            processing_bucket=self.monitoring.processing_bucket.bucket,
            key_prefix=self.monitoring.processing_bucket.key_prefix,
            job_queue=self.batch_infra.queue,
            job_definition=self.processing_job.job_def,
            job_definition_arn=self.processing_job.job_def_arn_without_revision,
            output_bucket=self.forward_output_bucket,
            tile_list_key=settings.FORWARD_TILE_LIST_KEY,
            plan_key=settings.FORWARD_PLAN_KEY,
            max_active_jobs=settings.FORWARD_MAX_ACTIVE_JOBS,
            submit_count=settings.FORWARD_SUBMIT_COUNT,
            schedule_rate_minutes=settings.FORWARD_SCHEDULE_RATE_MINUTES,
            enabled=settings.SCHEDULE_FORWARD,
        )

        self.month_opener = MonthOpenerFunction(
            self,
            "MonthOpener",
            processing_bucket=self.monitoring.processing_bucket.bucket,
            forward_plan_key=settings.FORWARD_PLAN_KEY,
            tile_list_key=settings.FORWARD_TILE_LIST_KEY,
            day_of_month=settings.MONTH_OPENER_DAY,
            enabled=settings.SCHEDULE_MONTH_OPENER,
        )

        CfnOutput(
            self,
            "JobDefinitionArn",
            value=self.processing_job.job_def_arn_without_revision,
        )
        CfnOutput(
            self,
            "JobRoleArn",
            value=self.processing_job.role.role_arn,
        )
