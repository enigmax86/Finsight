from dotenv import load_dotenv

load_dotenv()

from workflows import naive_rag, with_metadata_filtering
import evaluators.e2e as e2e_evaluators
from evaluate import evaluate


if __name__ == "__main__":
    experiment = "end2end"
    indexer = "openparse"

    for dataset in ["intra-company-merged-01"]:
        for name, workflow in (
            ("naive_rag", naive_rag),
            ("with_metadata_filtering", with_metadata_filtering),
        ):
            evaluate(
                experiment_name=experiment,
                workflow=workflow,
                workflow_name=name,
                dataset_name=dataset,
                evaluators=[
                    e2e_evaluators.LLMCorrectness(),
                    e2e_evaluators.LLMCorrectnessBinary(),
                    e2e_evaluators.LLMHelpfullness(),
                ],
                metadata={"indexer": indexer},
                dataset_reps=1,
                # max_concurrency=4,  # uncomment for latency experiment
            )
