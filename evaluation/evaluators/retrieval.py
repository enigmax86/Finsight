import numpy as np
from langsmith.schemas import Example, Run
from langsmith.evaluation import EvaluationResult

from .base import BaseEvaluator
from ..metrics import BaseMetric, ContainsString


class NonLLMContextPrecision(BaseEvaluator):
    def __init__(self, metric: BaseMetric = ContainsString()):
        self.metric = metric

    def evaluate(self, run: Run, example: Example) -> EvaluationResult:
        if run.outputs is None or "documents" not in run.outputs:
            raise ValueError("Run must have `documents` in outputs")

        retrieved_contexts = run.outputs["documents"]
        reference_contexts = example["reference_documents"]

        # Calculate the score for each retrieved context
        scores = []
        for rc in retrieved_contexts:
            scores.append(
                max([self.metric.score(rc, ref) for ref in reference_contexts])
            )

        # Calculate the final score as the average precision
        score = np.nan
        denominator = sum(scores) + 1e-10
        numerator = sum(
            [(sum(scores[: i + 1]) / (i + 1)) * scores[i] for i in range(len(scores))]
        )
        score = numerator / denominator

        return EvaluationResult(key=self.__class__.__name__, value=score)
