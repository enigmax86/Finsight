from typing import List, TypedDict, Annotated , Dict
from dataclasses import dataclass , field
import operator


class OverallState(TypedDict):
    question: str
    decomposed_questions: Annotated[List[str], operator.add]
    decomposed_question_groups: List[str]
    decomposed_answers: Annotated[List[str], operator.add]
    answer: str


class InternalRAGState(TypedDict):
    question: str
    question_group: list[str]
    answer: str
    documents: List[str]
    no_of_retrievals: int
    HIL: bool
    missing_info: List[str]
    metadata: dict
    answer_contains_hallucinations: bool
    # loop_step : Annotated[int , operator.add]
    loop_step : int
    hallucinations_retries : int
    # hallucinations_retries : Annotated[int , operator.add]


