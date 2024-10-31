from typing import List, TypedDict, Annotated
import operator


class OverallState(TypedDict):
    question: str
    decomposed_questions: List[str]
    decomposed_answers: Annotated[List[str], operator.add]
    answer: str


class InternalRAGState(TypedDict):
    question: str
    answer: str
    documents: List[str]
    no_of_retrievals: int
    HIL: bool
    missing_info: List[str]
    metadata: dict
