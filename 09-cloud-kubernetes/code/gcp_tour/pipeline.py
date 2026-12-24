"""A two-step check of a hosted model, as a pipeline on Google's Agent Platform Pipelines.

What was tried: the two step functions, with stand-ins (python code/gcp_tour/play.py test).
What was not tried: compiling with kfp, and running on Google Cloud.

    python code/gcp_tour/pipeline.py compile
    python code/gcp_tour/pipeline.py submit --project P --bucket B --account SERVICE_ACCOUNT --bar 0.8
"""
import argparse
import json
from typing import NamedTuple

import main as scorer

FILE = "check_model.yaml"


def score_test_set(
    project: str, model: str, rules: str, schema: str, bucket: str, name: str
) -> NamedTuple("Scores", [("accuracy", float), ("baseline", float)]):
    """Runs alone in a container, so its imports live inside."""
    import json
    from collections import Counter

    from google import genai
    from google.cloud import storage

    raw = storage.Client(project=project).bucket(bucket).blob(name).download_as_text()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    client = genai.Client(enterprise=True, project=project, location="global")
    right = 0
    for start in range(0, len(rows), 20):
        some = rows[start:start + 20]
        answer = client.models.generate_content(
            model=model,
            contents=json.dumps([{"ticket": r["ticket"], "text": r["text"]} for r in some]),
            config={
                "system_instruction": rules,
                "response_mime_type": "application/json",
                "response_json_schema": json.loads(schema),
            },
        )
        labels = {r["ticket"]: r["label"] for r in json.loads(answer.text)}
        right += sum(labels.get(r["ticket"]) == r["label"] for r in some)
    most_common = Counter(r["label"] for r in rows).most_common(1)[0][1]
    return (right / len(rows), most_common / len(rows))


def gate(accuracy: float, baseline: float, bar: float):
    """A failed step stops the pipeline. That is the whole gate."""
    if accuracy < bar or accuracy <= baseline:
        raise RuntimeError(f"accuracy {accuracy:.3f}, bar {bar:.3f}, always the same label {baseline:.3f}")


def build():
    from kfp import dsl

    score_step = dsl.component(
        base_image="python:3.12-slim",
        packages_to_install=["google-genai==3.12.0", "google-cloud-storage==3.18.2"],
    )(score_test_set)
    gate_step = dsl.component(base_image="python:3.12-slim")(gate)

    @dsl.pipeline(name="check-model")
    def check_model(project: str, model: str, rules: str, schema: str, bucket: str, name: str, bar: float):
        scores = score_step(project=project, model=model, rules=rules, schema=schema, bucket=bucket, name=name)
        gate_step(accuracy=scores.outputs["accuracy"], baseline=scores.outputs["baseline"], bar=bar)

    return check_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["compile", "submit"])
    parser.add_argument("--project")
    parser.add_argument("--bucket", help="the work bucket, without gs://")
    parser.add_argument("--account", help="email of the service account that runs the steps")
    parser.add_argument("--region", default="us-central1")
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--test-set", default="test-v1.jsonl")
    parser.add_argument("--bar", type=float, default=0.8)
    args = parser.parse_args()

    if args.command == "compile":
        from kfp import compiler

        compiler.Compiler().compile(build(), FILE)
        return
    if not (args.project and args.bucket and args.account):
        parser.error("submit needs --project, --bucket and --account")

    from google.cloud import aiplatform

    aiplatform.PipelineJob(
        display_name="check-model",
        template_path=FILE,
        pipeline_root=f"gs://{args.bucket}/pipeline",
        project=args.project,
        location=args.region,
        parameter_values={
            "project": args.project, "model": args.model, "rules": scorer.RULES,
            "schema": json.dumps(scorer.SCHEMA), "bucket": args.bucket, "name": args.test_set, "bar": args.bar,
        },
    ).submit(service_account=args.account)


if __name__ == "__main__":
    main()
