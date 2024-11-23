from dotenv import load_dotenv

load_dotenv()

from workflows import naive_rag, with_metadata_filtering
from .evaluators import e2e as e2e_evaluators
from .evaluate import evaluate


if __name__ == "__main__":
    experiment = "e2e"
    indexer = "openparse"

    for dataset in ["FinQA-Apple+Google-With-Context"]:
        for name, workflow in (
            ("naive_rag", naive_rag),
            # ("with_metadata_filtering", with_metadata_filtering),
        ):
            evaluate(
                experiment_name=f"{experiment}-{name}",
                workflow=workflow,
                workflow_name=name,
                dataset_name=dataset,
                evaluators=[
                    e2e_evaluators.LLMFaithfulness(),
                    e2e_evaluators.LLMResponseRelevancy(),
                    e2e_evaluators.LLMCorrectness(),
                ],
                metadata={"indexer": indexer},
                # max_concurrency=4,  # uncomment for latency experiment
            )
