from dotenv import load_dotenv

load_dotenv()

from workflows import naive_rag, with_metadata_filtering
import evaluators.retrieval as retrieval_evaluators
from evaluate import evaluate
import metrics

if __name__ == "__main__":
    experiment = "retrieval"
    indexer = "openparse"

    for dataset in ["<dataset-name>"]:
        for name, workflow in (
            ("retriever_only", naive_rag),
            ("with_metadata_filtering", with_metadata_filtering),
            # TODO: add more workflows
        ):
            evaluate(
                experiment_name=experiment,
                workflow=workflow,
                workflow_name=name,
                dataset_name=dataset,
                evaluators=[
                    retrieval_evaluators.NonLLMContextPrecision(
                        metric=metrics.ContainsString()
                    )
                ],
                metadata={"indexer": indexer},
                dataset_reps=1,
                # max_concurrency=4,  # uncomment for latency experiment
            )
