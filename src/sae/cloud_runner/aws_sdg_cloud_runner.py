import json
import time
from typing import override
import uuid
import pandas as pd
import boto3
from botocore.exceptions import BotoCoreError, WaiterError
from pathlib import Path

from aws.constants import RESULTS_BUCKET_NAME, STACK_NAME
from entity.aws_co_sdg_configuration_set import AwsSdgConfigurationSet
from entity.configuration_set import ConfigurationSet
from cloud_runner.cloud_runner import CloudExecutionError, CloudRunner


class AwsSdgCloudRunner(CloudRunner[AwsSdgConfigurationSet]):

    cf_timeout_interval = 600
    sfn_timeout_interval = 14400
    sfn_poll_interval = 20

    def __create_stack(self, template_path: Path) -> tuple[str, str, str]:
        """
            Create a CloudFormation stack using the provided template and wait for its completion.

            Args:
                template_path (Path): The path to the CloudFormation template file.

            Returns:
                tuple[str, str, str]: The stack name, state machine ARN, and uploaded template S3 key.

            Raises:
                CloudExecutionError: If the stack creation fails or times out.
        """
        cfn = boto3.client("cloudformation")
        s3 = boto3.client("s3")
        stack_name = f"{STACK_NAME}-{uuid.uuid4().hex[:8]}"

        # Templates can exceed the 51200-byte inline TemplateBody limit, so upload to S3 instead.
        template_key = f"templates/{stack_name}.json"
        s3.upload_file(str(template_path), RESULTS_BUCKET_NAME, template_key)
        template_url = f"https://{RESULTS_BUCKET_NAME}.s3.amazonaws.com/{template_key}"

        cfn.create_stack(
            StackName=stack_name,
            TemplateURL=template_url,
            Capabilities=["CAPABILITY_NAMED_IAM", "CAPABILITY_AUTO_EXPAND"],
            OnFailure="ROLLBACK",
        )

        waiter = cfn.get_waiter("stack_create_complete")
        try:
            waiter.wait(
                StackName=stack_name,
                WaiterConfig={
                    "Delay": 10,
                    "MaxAttempts": self.cf_timeout_interval // 10,
                },
            )
        except WaiterError as error:
            response = error.last_response or {}
            stacks = response.get("Stacks", [])
            stack = stacks[0] if stacks else {}
            status = stack.get("StackStatus", "unknown status")
            reason = stack.get("StackStatusReason", str(error))
            raise CloudExecutionError(
                f"Stack '{stack_name}' creation did not complete; "
                f"status {status}: {reason}"
            ) from error

        response = cfn.describe_stacks(StackName=stack_name)
        stack = response["Stacks"][0]
        state_machine_arn = next(
            (
                output["OutputValue"]
                for output in stack.get("Outputs", [])
                if output.get("OutputKey") == "StateMachineArn"
            ),
            None,
        )
        return stack_name, state_machine_arn, template_key

    def __create_step_function_execution(self, state_machine_arn: str) -> str:
        stepfunctions = boto3.client("stepfunctions")
        execution = stepfunctions.start_execution(
            stateMachineArn=state_machine_arn
        )
        return execution["executionArn"]

    def __wait_for_step_function_execution(self, execution_arn: str) -> None:
        stepfunctions = boto3.client("stepfunctions")
        deadline = time.monotonic() + self.sfn_timeout_interval

        while True:
            if time.monotonic() > deadline:
                raise CloudExecutionError(
                    f"Step Functions execution '{execution_arn}' exceeded "
                    f"{self.sfn_timeout_interval}s timeout"
                )

            response = stepfunctions.describe_execution(executionArn=execution_arn)
            status = response["status"]

            if status == "SUCCEEDED":
                return
            if status in {"FAILED", "TIMED_OUT", "ABORTED"}:
                error = response.get("error", "unknown error")
                cause = response.get("cause", "unknown cause")
                raise CloudExecutionError(
                    f"Step Functions execution '{execution_arn}' failed with "
                    f"status {status}: {error}: {cause}"
                )

            time.sleep(self.sfn_poll_interval)

    def __read_bucket_results(self, config_encode: str) -> tuple[float, float, float]:
        s3 = boto3.client("s3")
        results_prefix = f"results/{config_encode}"

        eval_metrics_obj = s3.get_object(
            Bucket=RESULTS_BUCKET_NAME, Key=f"{results_prefix}/eval_metrics.json"
        )
        eval_metrics = json.loads(eval_metrics_obj["Body"].read())
        accuracy = eval_metrics["test"]["mAP"]["mAP"]

        runtime_cost_metrics_obj = s3.get_object(
            Bucket=RESULTS_BUCKET_NAME, Key=f"{results_prefix}/runtime-cost-metrics.json"
        )
        runtime_cost_metrics = json.loads(runtime_cost_metrics_obj["Body"].read())
        runtime = runtime_cost_metrics["runtime"]["wall_clock_seconds"]
        cost = runtime_cost_metrics["costs"]["total_actual_usd"]

        return accuracy, runtime, cost

    def __delete_stack(self, stack_name: str, template_key: str) -> None:
        cfn = boto3.client("cloudformation")
        cfn.delete_stack(StackName=stack_name)
        waiter = cfn.get_waiter('stack_delete_complete')
        waiter.wait(StackName=stack_name)
        boto3.client("s3").delete_object(Bucket=RESULTS_BUCKET_NAME, Key=template_key)

    @override
    def _run_cloud_execution(self, template_path: Path, config: ConfigurationSet) -> tuple[float, float, float]:
        try:
            print("Stack creation started...")
            stack_name, state_machine_arn, template_key = self.__create_stack(template_path)
            print(f"Stack created with name: {stack_name}, template key: {template_key}")

            print("Starting Step Function execution...")
            execution_arn = self.__create_step_function_execution(state_machine_arn)
            print(f"Step Function execution ARN: {execution_arn}")

            print("Waiting for Step Function execution to complete...")
            self.__wait_for_step_function_execution(execution_arn)
            print("Step Function execution completed.")

            print("Reading results from S3 bucket...")
            accuracy, runtime, cost = self.__read_bucket_results(config.encode())
            print(f"Results obtained - Accuracy: {accuracy}, Runtime: {runtime}, Cost: {cost}")

            print("Deleting CloudFormation stack and S3 template object...")
            self.__delete_stack(stack_name, template_key)
            print("CloudFormation stack and S3 template object deleted.")

            return accuracy, runtime, cost
        except BotoCoreError as error:
            raise CloudExecutionError(f"AWS cloud execution failed: {error}") from error

    @override
    def _match_candidate_by_configuration(self, config: AwsSdgConfigurationSet, df: pd.DataFrame):
        return (
            (df['num_inference_steps'] == config._num_inference_steps) &
            (df['resolution'] == config._resolution) &
            (df['scheduler'] == config._scheduler) &
            (df['num_generated_images'] == config._num_generated_images) &
            (df['generator_vcpus'] == config._generator_vcpus) &
            (df['generator_gpu_type'] == config._generator_gpu_type) &
            (df['evaluator_vcpus'] == config._evaluator_vcpus) &
            (df['evaluator_gpu_type'] == config._evaluator_gpu_type) &
            (df['compute_units'] == config._compute_units) &
            (df['storage_type'] == config._storage_type)
        )
