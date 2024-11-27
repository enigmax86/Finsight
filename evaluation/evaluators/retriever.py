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


#Add
def to_single_turn_sample(run: Run, example: Example) -> SingleTurnSample:
    """
    Converts a retrieval `Run` and `Example` into a `SingleTurnSample`.
    """
    retrieved_docs = run.outputs["retrieved_docs"]
    query = example.inputs["query"]
    ground_truth = example.outputs["relevant_docs"]

    return SingleTurnSample(query=query, retrieved_docs=retrieved_docs, relevant_docs=ground_truth)

class RetrievalEvaluationPipeline:
    def __init__(self, retrievers: Dict[str, object], single_metric: SingleTurnMetric, multi_metric: MultiTurnMetric):
        """
        Initializes the evaluation pipeline.
        :param retrievers: A dictionary of retrievers (e.g., {"256_dim": retriever_256, "semantic": semantic_retriever}).
        :param single_metric: A metric for single-turn evaluation.
        :param multi_metric: A metric for multi-turn evaluation.
        """
        self.retrievers = retrievers
        self.single_metric = single_metric
        self.multi_metric = multi_metric

    def evaluate_single_turn(self, retriever_name: str, retriever, run: Run, example: Example):
        """
        Evaluates a single-turn retrieval for a given retriever.
        """
        evaluator = RAGASEvaluator(metric=self.single_metric)
        return evaluator.evaluate(run, example)

    def evaluate_multi_turn(self, retriever_name: str, retriever, run: Run, example: Example):
        """
        Evaluates a multi-turn retrieval for a given retriever.
        """
        evaluator = RAGASEvaluator(metric=self.multi_metric)
        return evaluator.evaluate(run, example)

    def run_evaluation(self):
        """
        Runs evaluation across all retrievers using single-turn and multi-turn metrics.
        """
        results = {}
        for retriever_name, retriever in self.retrievers.items():
            # Mock run and example data
            run = generate_run_for_retriever(retriever)  # Simulate the retrieval run
            example = generate_example()  # Reference ground truth

            # Evaluate
            single_turn_result = self.evaluate_single_turn(retriever_name, retriever, run, example)
            multi_turn_result = self.evaluate_multi_turn(retriever_name, retriever, run, example)

            results[retriever_name] = {
                "single_turn": single_turn_result,
                "multi_turn": multi_turn_result,
            }

        return results