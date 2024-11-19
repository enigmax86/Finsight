from typing import List, TypedDict, Annotated, Dict
from dataclasses import dataclass, field
from pydantic import BaseModel
import operator


class OverallState(TypedDict):
    question: str
    decomposed_questions: Annotated[List[str], operator.add]
    decomposed_question_groups: List[str]
    decomposed_answers: Annotated[List[str], operator.add]
    final_answer: str
    clarifying_questions: List[str]
    clarifications: List[str]
    follow_up_questions: List[str]
    question_tree:dict


class InternalRAGState(TypedDict):
    question: str
    decomposed_answers: Annotated[List[str], operator.add]
    question_group: Annotated[List[str], operator.add]
    question_group_id: str
    answer: str
    documents: List[str]
    no_of_retrievals: int
    metadata: dict
    loop_step: int
    is_answer_sufficient: bool
    answer_contains_hallucinations: bool
    hallucinations_retries: int
    answer_generation_retries: int

class QuestionDecomposer(TypedDict):
    subquestions:Annotated[List[str], operator.add]
    collection:Annotated[List[str],operator.add]
    question:str
    counter:int
    previous_question:str
    decompose_further:bool



class HIL_State(TypedDict):
    HIL: bool
    missing_info: List[str]
    Action_after_HIL: str
    metadata: dict


class Metric(BaseModel):
    name: str
    description: str
    data: str


class Value(BaseModel):
    name_of_the_metric: str
    value: float


class Chart(BaseModel):
    type: str
    data: str
    instructions: str


class CodeFormat(BaseModel):
    pngfilename: str
    code: str


class Metrics(BaseModel):
    metrics: List[Metric]


class Metrics_with_values(BaseModel):
    values: List[Value]


class Insights(BaseModel):
    insights: List[str]


class GenCharts_instructions(BaseModel):
    charts: List[Chart]


class FileName(BaseModel):
    pngfilename: str


class Visualizable(BaseModel):
    is_visualizable: bool


class VisualizerState(TypedDict):
    input_data: str
    is_visualizable: Visualizable
    metrics: list[Metric]
    values: Annotated[list[Value], operator.add]
    final_insights: list[str]
    charts: list[Chart]
    final_chart_names: Annotated[list[FileName], operator.add]
    final_output: str
