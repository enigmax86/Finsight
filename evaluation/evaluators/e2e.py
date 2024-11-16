from langchain import hub
from langsmith.schemas import Example, Run
from langsmith.evaluation import EvaluationResult
from langsmith.evaluation.llm_evaluator import LLMEvaluator, ContinuousScoreConfig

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


class LLMCorrectnessBin(LLMEvaluatorCustom):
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


class LLMCorrectnessGrade(LLMEvaluatorCustom):
    """
    Checks the correctness of the answer with respect to the reference answer
    Does 0-3 scoring
    """

    def __init__(self, model_name="gpt-4o"):
        prompt = hub.pull(
            "answer-correctness-4scale"
        )  # make them point to our private engineered prompts
        ## prompt variables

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


class LLMHelpfullnessBin(LLMEvaluatorCustom):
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


class LLMUsefullnessBin(LLMEvaluatorCustom):
    """
    Evaluates the usefulness of the answer
    does not require the correct answer

    Scores binary 0-1
    """

    def __init__(self, model_name="gpt-4o"):
        prompt = hub.pull(
            "answer-usefulness-binary"
        )  # make them point to our private engineered prompts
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
