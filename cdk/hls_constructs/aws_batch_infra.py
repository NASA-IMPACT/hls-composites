from typing import Any, cast

from aws_cdk import (
    CfnOutput,
    aws_batch as batch,
    aws_ec2 as ec2,
    aws_iam as iam,
)
from constructs import Construct

COMPUTE_ENVIRONMENT_REVISION = 3
"""Carried into the ComputeEnvironment's construct id; increment it to replace it.

With a custom service role, Batch rejects a CloudFormation update to the
compute environment whenever the update resends `ComputeResources`, which it
does even when only a top-level property such as `EcsSettings` changed, and
whenever the launch template gets a new version. A new
construct id applies such a change instead: CloudFormation creates the new
compute environment, repoints the job queue, then deletes the old one.
"""


class BatchInfra(Construct):
    """AWS Batch compute environment and job queue."""

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        vpc: ec2.IVpc,
        instance_classes: list[str] | None,
        max_vcpu: int,
        volume_gb: int,
        ami_id: str,
        job_queue_name: str,
        stage: str,
        **kwargs: Any,
    ) -> None:
        """Set up an AWS Batch ComputeEnvironment and JobQueue.

        Parameters
        ----------
        vpc:
            VPC in which the ComputeEnvironment will launch instances.
        instance_classes:
            If provided, limit the ComputeEnvironment to these instance types.
            Instance types are given as strings and converted into the matching
            `ec2.InstanceClass` enum. If empty, AWS Batch uses "optimal" instance
            classes.
        max_vcpu:
            Maximum number of vCPUs in the ComputeEnvironment.
        volume_gb:
            Size of each instance's root EBS volume, in GiB.
        ami_id:
            AWS Batch EC2 instance AMI identifier, OR the name of an SSM parameter
            holding the AMI ID prefixed by `resolve:ssm:` (e.g.
            `resolve:ssm:/param-name`).
        job_queue_name:
            Name of the JobQueue jobs are submitted to.
        stage:
            Deployment stage, carried into the ComputeEnvironment's construct id.
            A replaceable compute environment cannot be given an explicit name,
            and its generated name is the first 24 characters of its logical id
            plus a hash -- so the stage has to appear early in the id to be
            readable at all.
        """
        super().__init__(scope, construct_id, **kwargs)

        if instance_classes:
            ec2_instance_classes = [
                ec2.InstanceClass(instance_class) for instance_class in instance_classes
            ]
        else:
            ec2_instance_classes = None

        # AWS Batch appends its own sections to the instance UserData, which it can
        # only do if the UserData we supply is multi-part.
        multipart_user_data = ec2.MultipartUserData(parts_separator="==BOUNDARY==")
        command_user_data = ec2.UserData.for_linux()
        command_user_data.add_commands(
            # https://docs.aws.amazon.com/AmazonECS/latest/developerguide/pull-behavior.html
            'echo "ECS_IMAGE_PULL_BEHAVIOR=prefer-cached" >> /etc/ecs/ecs.config',
        )
        multipart_user_data.add_part(
            ec2.MultipartBody.from_user_data(command_user_data)
        )

        if ami_id.startswith("resolve:ssm:"):
            # https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/create-launch-template.html#use-an-ssm-parameter-instead-of-an-ami-id
            ec2_machine_image = ec2.MachineImage.resolve_ssm_parameter_at_launch(
                ami_id.removeprefix("resolve:ssm:")
            )
        else:
            ec2_machine_image = ec2.MachineImage.lookup(name=ami_id)
        ecs_machine_image = batch.EcsMachineImage(
            image=ec2_machine_image,
            image_type=batch.EcsMachineImageType.ECS_AL2023,
        )
        launch_template = ec2.LaunchTemplate(
            self,
            "LaunchTemplate",
            machine_image=ec2_machine_image,
            user_data=multipart_user_data,
            block_devices=[
                ec2.BlockDevice(
                    # The root device of the Amazon Linux 2023 ECS AMIs.
                    device_name="/dev/xvda",
                    volume=ec2.BlockDeviceVolume.ebs(
                        volume_gb,
                        volume_type=ec2.EbsDeviceVolumeType.GP3,
                        delete_on_termination=True,
                    ),
                )
            ],
        )

        # SSM read access lets the instances resolve the AMI parameter at launch.
        compute_environment_service_role = iam.Role(
            self,
            "ServiceRole",
            assumed_by=iam.ServicePrincipal("batch.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name(
                    "service-role/AWSBatchServiceRole"
                ),
                iam.ManagedPolicy.from_aws_managed_policy_name(
                    "AmazonSSMReadOnlyAccess"
                ),
            ],
        )

        self.compute_environment = batch.ManagedEc2EcsComputeEnvironment(
            self,
            f"CE-{stage.capitalize()}-{COMPUTE_ENVIRONMENT_REVISION}",
            allocation_strategy=batch.AllocationStrategy.SPOT_CAPACITY_OPTIMIZED,
            images=[ecs_machine_image],
            launch_template=launch_template,
            instance_classes=ec2_instance_classes,
            use_optimal_instance_classes=ec2_instance_classes is None,
            spot=True,
            minv_cpus=0,
            maxv_cpus=max_vcpu,
            vpc_subnets=ec2.SubnetSelection(
                subnet_type=ec2.SubnetType.PRIVATE_ISOLATED,
            ),
            vpc=vpc,
            terminate_on_update=False,
            service_role=compute_environment_service_role,
            # Replacing the compute environment allows updating more of its settings,
            # at the cost of not being able to give it a stable name.
            replace_compute_environment=True,
        )

        # ManagedEc2EcsComputeEnvironment requires an override to track `$Latest`
        # Ref: https://github.com/aws/aws-cdk/issues/28137
        cfn_ce = cast(
            batch.CfnComputeEnvironment,
            self.compute_environment.node.find_child("Resource"),
        )
        cfn_ce.add_property_override(
            "ComputeResources.LaunchTemplate.Version",
            launch_template.latest_version_number,
        )
        # ManagedEc2EcsComputeEnvironment does not expose this. Once set, Batch
        # cannot return the setting to unset, so a stack rollback will not
        # remove it.
        cfn_ce.ecs_settings = batch.CfnComputeEnvironment.EcsSettingsProperty(
            container_insights="ENABLED"
        )

        self.queue = batch.JobQueue(
            self,
            "JobQueue",
            job_queue_name=job_queue_name,
        )
        self.queue.add_compute_environment(self.compute_environment, 1)

        CfnOutput(
            self,
            "JobQueueName",
            value=self.queue.job_queue_name,
        )
