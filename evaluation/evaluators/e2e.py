from langchain import hub
from langsmith.schemas import Example, Run
from langsmith.evaluation import EvaluationResult
from langsmith.evaluation.llm_evaluator import LLMEvaluator, ContinuousScoreConfig
from ragas.metrics.base import SingleTurnMetric as RagasMetric
from ragas.metrics import Faithfulness, ResponseRelevancy, NoiseSensitivity
from ragas.llms import LangchainLLMWrapper
from ragas import SingleTurnSample

from llm import llm
from .base import BaseEvaluator


def binary_scoring(key: str, desc: str):
    return ContinuousScoreConfig(
        key=key, min=0, max=1, description=desc, include_explanation=True
    )


class BaseLLMJudge(BaseEvaluator):
    evaluator: LLMEvaluator

    def evaluate(self, run: Run, example: Example) -> EvaluationResult:
        return self.evaluator.evaluate_run(run, example)


class LLMEvaluatorCustom(BaseLLMJudge):
    def __init__(self, prompt_template, score_config, map_variables, model_name):
        self.evaluator = LLMEvaluator(
            prompt_template=prompt_template,
            score_config=score_config,
            map_variables=map_variables,
            model_name=model_name,
        )


class RagasEvaluatorCustom(BaseEvaluator):
    def __init__(self, metric: RagasMetric):
        self.metric = metric
        if hasattr(self.metric, "llm"):
            metric.llm = LangchainLLMWrapper(llm)  # type: ignore

    def convert_run_to_sample(self, run: Run, example: Example):
        raise NotImplementedError

    def evaluate(self, run: Run, example: Example) -> EvaluationResult:
        sample = self.convert_run_to_sample(run, example)
        score = self.metric.single_turn_score(sample)
        return EvaluationResult(key=self.__class__.__name__, score=score)


class LLMCorrectnessBinary(LLMEvaluatorCustom):
    """
    Checks the correctness of the answer with respect to the reference answer
    Does binary scoring 0-1
    """

    def __init__(self, model_name="gpt-4o"):
        prompt = hub.pull("answer-correctness-binary")

        map_variables = lambda run, example: {
            "question": example.inputs["question"],
            "correct_answer": example.outputs["answer"],
            "student_answer": run.outputs["answer"],
        }

        super().__init__(
            prompt_template=prompt.messages,
            score_config=binary_scoring(
                self.__class__.__name__,
                desc="Correctness of the answer with respect to the reference answer. 1 if correct, 0 if incorrect.",
            ),
            map_variables=map_variables,
            model_name=model_name,
        )


class LLMCorrectness(LLMEvaluatorCustom):
    """
    Checks the correctness of the answer with respect to the reference answer
    Does 0-3 scoring
    """

    def __init__(self, model_name="gpt-4o"):
        prompt = hub.pull("answer-correctness-4scale")

        map_variables = lambda run, example: {
            "question": example.inputs["question"],
            "correct_answer": example.outputs["answer"],
            "student_answer": run.outputs["answer"],
        }

        super().__init__(
            prompt_template=prompt.messages,
            score_config=ContinuousScoreConfig(
                key=self.__class__.__name__,
                min=0,
                max=3,
                description="Correctness of the answer with respect to the reference answer. Integer upto 3 if correct, 0 if incorrect.",
                include_explanation=True,
            ),
            map_variables=map_variables,
            model_name=model_name,
        )


class LLMHelpfullness(LLMEvaluatorCustom):
    """
    Evaluates the helpfulness of the answer
    does not require the correct answer

    Scores binary 0-1
    """

    def __init__(self, model_name="gpt-4o"):
        prompt = hub.pull("answer-helpfullness-metric-binary")
        map_variables = lambda run, example: {
            "question": example.inputs["question"],
            "output": run.outputs["answer"],
        }

        super().__init__(
            prompt_template=prompt.messages,
            score_config=binary_scoring(
                self.__class__.__name__,
                desc="Helpfulness of the answer. 1 if helpful, 0 if not helpful.",
            ),
            map_variables=map_variables,
            model_name=model_name,
        )


class LLMUsefullness(LLMEvaluatorCustom):
    """
    Evaluates the usefulness of the answer
    does not require the correct answer

    Scores binary 0-1
    """

    def __init__(self, model_name="gpt-4o"):
        prompt = hub.pull("answer-usefulness-binary")
        map_variables = lambda run, example: {
            "question": example.inputs["question"],
            "answer": run.outputs["answer"],
        }
        super().__init__(
            prompt_template=prompt.messages,
            score_config=binary_scoring(
                self.__class__.__name__,
                desc="Usefulness of the answer. 1 if useful, 0 if not useful.",
            ),
            map_variables=map_variables,
            model_name=model_name,
        )


class LLMFaithfulness(RagasEvaluatorCustom):
    """
    Evaluates the faithfulness of the answer (does not require the correct answer)

    Scores between 0 and 1
    """

    def __init__(self):
        super().__init__(metric=Faithfulness())

    def convert_run_to_sample(self, run: Run, example: Example) -> SingleTurnSample:
        if run.outputs is None or "answer" not in run.outputs:
            raise ValueError("Run must have `answer` and `documents` in outputs")

        sample = SingleTurnSample(
            user_input=run.inputs["question"],
            response=run.outputs["answer"],
            retrieved_contexts=run.outputs["documents"],
        )

        return sample


class LLMResponseRelevancy(RagasEvaluatorCustom):
    """
    Evaluates the relevancy of the answer with respect to the question

    Scores between 0 and 1
    """

    def __init__(self):
        super().__init__(metric=ResponseRelevancy())

    def convert_run_to_sample(self, run: Run, example: Example) -> SingleTurnSample:
        if run.outputs is None or "answer" not in run.outputs:
            raise ValueError("Run must have `answer` and `documents` in outputs")

        sample = SingleTurnSample(
            user_input=run.inputs["question"],
            response=run.outputs["answer"],
            retrieved_contexts=run.outputs["documents"],
        )

        return sample


class LLMNoiseSensitivity(RagasEvaluatorCustom):
    """
    Evaluates the relevancy of the answer with respect to the question

    Scores between 0 and 1
    """

    def __init__(self):
        super().__init__(metric=NoiseSensitivity())

    def convert_run_to_sample(self, run: Run, example: Example) -> SingleTurnSample:
        if run.outputs is None or "answer" not in run.outputs:
            raise ValueError("Run must have `answer` and `documents` in outputs")

        sample = SingleTurnSample(
            user_input=run.inputs["question"],
            response=run.outputs["answer"],
            retrieved_contexts=run.outputs["documents"],
            reference=example["answer"],
        )

        return sample
