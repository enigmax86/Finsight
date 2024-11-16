from dotenv import load_dotenv

load_dotenv()

from typing import List, Dict, Optional

from langchain_core.runnables import Runnable
from langsmith import Client
from langsmith.evaluation import evaluate

import config
import evaluators.e2e as e2e_evaluators
from evaluators.base import BaseEvaluator
from workflows import naive_rag, with_metadata_filtering


def evaluateEndToEnd(
    experiment_name: str,
    workflow: Runnable,
    dataset_name: str,
    evaluators: List[BaseEvaluator] | BaseEvaluator,
    workflow_name: Optional[str] = None,
    metadata: Optional[Dict[str, str]] = None,
    limit: Optional[int] = None,
    dataset_reps: int = 1,
    **kwargs,
):
    if not workflow_name:
        workflow_name = workflow.__class__.__name__
    if not isinstance(evaluators, list):
        evaluators = [evaluators]
    if not metadata:
        metadata = {}

    client = Client()

    return evaluate(
        workflow.invoke,
        data=client.list_examples(dataset_name=dataset_name, limit=limit),
        evaluators=[ev.evaluate for ev in evaluators],
        max_concurrency=config.EVAL_QUERY_BATCH_SIZE,
        experiment_prefix=experiment_name,
        metadata={"evaluators": [ev.info for ev in evaluators]} | metadata,
        num_repetitions=dataset_reps,
        **kwargs,
    )


if __name__ == "__main__":
    experiment = "end2end"
    indexer = "openparse"

    for dataset in ["intra-company-merged-01"]:
        for name, workflow in (
            ("naive_rag", naive_rag),
            ("with_metadata_filtering", with_metadata_filtering),
        ):
            evaluateEndToEnd(
                experiment_name=experiment,
                workflow=workflow,
                workflow_name=name,
                dataset_name=dataset,
                evaluators=[
                    e2e_evaluators.LLMCorrectnessGrade(),
                    e2e_evaluators.LLMCorrectnessBin(),
                    e2e_evaluators.LLMHelpfullnessBin(),
                ],
                metadata={"indexer": indexer},
                dataset_reps=1,
                # max_concurrency=4,  # uncomment for latency experiment
            )
