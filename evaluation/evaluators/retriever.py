from typing import Dict
from abc import abstractmethod

from langsmith.schemas import Example, Run
from ragas.metrics.base import SingleTurnMetric, MultiTurnMetric
from ragas import SingleTurnSample, MultiTurnSample

from .base import BaseEvaluator

RagasBaseMetric = SingleTurnMetric | MultiTurnMetric
RagasBaseSample = SingleTurnSample | MultiTurnSample


## Wrapper for RAGA evaluators
class RAGASEvaluator(BaseEvaluator):
    def __init__(self, metric: RagasBaseMetric):
        super().__init__()
        self.metric = metric

    @abstractmethod
    def convert_to_ragas_sample(self, run: Run, example: Example) -> RagasBaseSample:
        pass

    def info(self) -> Dict[str, str]:
        return {"name": self.__class__.__name__, "metric": self.metric.name}

    def _evaluate(self, run: Run, example: Example):
        sample = self.convert_to_ragas_sample(run, example)
        if isinstance(self.metric, MultiTurnMetric):
            score = self.metric.multi_turn_score(sample)
        elif isinstance(self.metric, SingleTurnMetric):
            score = self.metric.single_turn_score(sample)
        return {"key": self.metric.name, "score": score}


class EvalSimpleRAG(RAGASEvaluator):
    def __init__(self, metric: RagasBaseMetric):
        super().__init__(metric)

    def convert_to_ragas_sample(self, run: Run, example: Example) -> RagasBaseSample:
        return to_single_turn_sample(run, example)

    ## TODO: make this handle multiple generations, and generations anywhere in the tree
    def evaluate(self, run: Run, example: Example):
        rag_generation_run = next(list_runs(run, "generate_answer"))
        return self._evaluate(rag_generation_run, example)
