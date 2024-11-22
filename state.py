from typing import List, TypedDict, Annotated , Dict
from dataclasses import dataclass , field
from pydantic import BaseModel, Field
import operator
from langgraph.graph import MessagesState
from typing import List, TypedDict, Annotated, Dict
from dataclasses import dataclass, field
from pydantic import BaseModel
import operator
from langgraph.graph.message import add_messages

class Analyst(BaseModel):
    affiliation: str = Field(
        description="Primary affiliation of the analyst.",
    )
    role: str = Field(
        description="Role of the analyst in the context of the question.",
    )
    description: str = Field(
        description="Description of the analyst focus, concerns, and motives.",
    )
    @property
    def persona(self) -> str:
        return f"Role: {self.role}\nAffiliation: {self.affiliation}\nDescription: {self.description}\n"

class OverallState(TypedDict):
    messages: Annotated[list, add_messages]
    question: str
    decomposed_questions: Annotated[List[str], operator.add]
    decomposed_question_groups: List[str]
    decomposed_answers: Annotated[List[str], operator.add]
    final_answer: str
    clarifying_questions: List[str]
    analysis_question: str
    user_response_for_analysis: str
    clarifications :List[str]
    follow_up_questions : List[str]
    max_analysts: int           # Number of analysts
    analysts: List[Analyst]     # TODO: maybe make a separate State class for analyst related stuff
    analyst: Analyst            # TODO: Have to check type of this, somewhere it is being used as str
    messages: Annotated[List[str], operator.add]
    num_discussion: int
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
    hallucinations_retries : int
    answer_generation_retries : int

class QuestionDecomposer(TypedDict):
    subquestions:Annotated[List[str], operator.add]
    collection:Annotated[List[str],operator.add]
    question:str
    counter:int
    previous_question:str
    decompose_further:bool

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

class GenerateAnalystsState(TypedDict):
    question: str # question asked
    max_analysts: int # Number of analysts
    human_analyst_feedback: str # Human feedback
    analysts: List[Analyst] # Analyst asking questions