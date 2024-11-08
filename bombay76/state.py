from typing import List, TypedDict, Annotated , Dict
from dataclasses import dataclass , field
import operator


class OverallState(TypedDict):
    question: str
    decomposed_questions: Annotated[List[str], operator.add]
    decomposed_question_groups: List[str]
    decomposed_answers: Annotated[List[str], operator.add]
    answer: str
    clarifying_questions: List[str]
    clarifications :List[str]
    follow_up_questions : List[str]


class InternalRAGState(TypedDict):
    question: str
    question_group: list[str]
    answer: str
    documents: List[str]
    no_of_retrievals: int
    metadata: dict

class HIL_State(TypedDict):
    HIL: bool
    missing_info: List[str]
    Action_after_HIL:str
    metadata: dict
    answer_contains_hallucinations: bool
    is_answer_sufficient: bool
    loop_step : int
    hallucinations_retries : int
    answer_generation_retries : int


