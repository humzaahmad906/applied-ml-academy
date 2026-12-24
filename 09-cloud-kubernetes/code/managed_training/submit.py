"""Send the job image to SageMaker AI. Not run yet: it needs an account and costs money.

    uv pip install "sagemaker>=3,<4"
    python submit.py job --image $IMAGE --role $ROLE --bucket $BUCKET --epochs 60
    python submit.py job ... --checkpoints run-7      save and resume under this name
    python submit.py job ... --spot                   use spot machines

Written from the source of version 3.33 of the SageMaker Python SDK. The region
and the login come from your AWS settings.
"""

import argparse

MAX_RUN = 1800          # seconds of work: the ceiling on what one job can cost
MAX_WAIT = 3600         # work plus waiting for a spot machine


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name", help="start of the job name")
    parser.add_argument("--image", required=True)
    parser.add_argument("--role", required=True, help="ARN of the role that the job gets")
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--epoch-seconds", default="0")
    parser.add_argument("--checkpoints", help="folder in the bucket")
    parser.add_argument("--instance", default="ml.m5.large")
    parser.add_argument("--spot", action="store_true")
    args = parser.parse_args()

    # Imported here, so that --help works without the package.
    from sagemaker.core.training.configs import CheckpointConfig, Compute, OutputDataConfig, StoppingCondition
    from sagemaker.train import ModelTrainer

    limits = {"max_runtime_in_seconds": MAX_RUN}
    if args.spot:
        limits["max_wait_time_in_seconds"] = MAX_WAIT
    checkpoints = None
    if args.checkpoints:
        checkpoints = CheckpointConfig(s3_uri=f"s3://{args.bucket}/checkpoints/{args.checkpoints}/")

    trainer = ModelTrainer(
        training_image=args.image,
        role=args.role,
        base_job_name=args.name,
        compute=Compute(
            instance_type=args.instance,
            instance_count=1,
            volume_size_in_gb=5,
            enable_managed_spot_training=args.spot,
        ),
        stopping_condition=StoppingCondition(**limits),
        output_data_config=OutputDataConfig(s3_output_path=f"s3://{args.bucket}/jobs/"),
        checkpoint_config=checkpoints,
        hyperparameters={"epochs": args.epochs, "seed": 0},
        environment={"EPOCH_SECONDS": args.epoch_seconds},
    )
    job = trainer.train(wait=False)
    print(job.training_job_name)


if __name__ == "__main__":
    main()
