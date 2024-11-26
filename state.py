import operator
from typing import List, TypedDict, Annotated, Optional,Dict

from pydantic import BaseModel, Field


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

## Todo: Add to this class to cover persona usage
class Tool(BaseModel):
    tool_name: str = Field(description="The name that can be used to access the tool.")
    description: str = Field(description="Description of the tool.")
    input_format_instructions: str = Field(description="Instructions for the tool input format.")
    
    @property
    def tool_info(self) -> str:
        return f"Tool Name: {self.tool_name}\nDescription: {self.description}\nInput Format Instructions: {self.input_format_instructions}\n"
    

class QuestionNode:
    def __init__(self, parent_question: Optional[str], question: str, layer: int):
        self.parent_question = parent_question  # The question that led to this one
        self.question = question  # The current question
        self.layer = layer  # The depth of this question in the tree
        self.answer = None
        self.child_answers = []
        self.children = []

    def add_child(self, child):
        self.children.append(child)


# Custom Reducer function for question tree
def merge_question_nodes(
    existing_node: QuestionNode, new_node: QuestionNode
) -> QuestionNode:
    """
    Merges two QuestionNode trees by combining their children.

    :param existing_node: The current QuestionNode in the state.
    :param new_node: The new QuestionNode to merge.
    :return: A merged QuestionNode tree.
    """
    if existing_node is None:
        return new_node

    if new_node is None:
        return existing_node

    # Ensure the nodes correspond to the same question
    if existing_node.question != new_node.question:
        raise ValueError("Cannot merge nodes with different questions.")

    # Merge answers (assuming new_node's answer takes precedence if non-None)
    existing_node.answer = new_node.answer or existing_node.answer

    # Merge child answers
    existing_node.child_answers = list(
        set(existing_node.child_answers + new_node.child_answers)
    )

    # Merge children nodes by question
    existing_children_by_question = {
        child.question: child for child in existing_node.children
    }
    for new_child in new_node.children:
        if new_child.question in existing_children_by_question:
            # Recursively merge matching child nodes
            merged_child = merge_question_nodes(
                existing_children_by_question[new_child.question], new_child
            )
            existing_children_by_question[new_child.question] = merged_child
        else:
            # Add new child node
            existing_children_by_question[new_child.question] = new_child

    # Update children list
    existing_node.children = list(existing_children_by_question.values())

    return existing_node


class OverallState(TypedDict):
    messages: Annotated[List[str], operator.add]
    question: str
    decomposed_questions: Annotated[List[str], operator.add]
    decomposed_question_groups: List[str]
    critic_suggestion: str
    critic_counter: int
    decomposed_answers: Annotated[List[str], operator.add]
    final_answer: str
    clarifying_questions: List[str]
    analysis_question: str
    user_response_for_analysis: str
    clarifications: List[str]
    follow_up_questions: List[str]
    combined_citations: Annotated[List[dict], operator.add]
    max_analysts: int
    num_discussion: int
    question_tree: Annotated[Optional[QuestionNode], merge_question_nodes]
    
    db_state: List[dict]
    
    ## As required by personas
    analysts: List[
        Analyst
    ]  # TODO: maybe make a separate State class for analyst related stuff
    current_analyst: (
        Analyst  # TODO: Have to check type of this, somewhere it is being used as str
    )
    current_task:str
    
    analysis_retrieved_context: str
    
    tools : List[Tool]
    tool_query: str
    tool_response: str
    path_decided: str
    next_step: str
    subtasks: Dict[str,str]

    
    num_discussion: int
    question_tree: Annotated[Optional[QuestionNode], merge_question_nodes]
    #question_tree_single:QuestionNode
    question_tree_1:Annotated[Optional[QuestionNode], merge_question_nodes]
    question_tree_2:Annotated[Optional[QuestionNode], merge_question_nodes]
    question_tree_3:Annotated[Optional[QuestionNode], merge_question_nodes]
    qa_pairs:Annotated[List[str],operator.add]
    

    question_store: Annotated[List[str],operator.add]
    subquestion_store: Annotated[List[str],operator.add]

    #MIGHT REMOVE SOON
    question_tree_store:Annotated[List[QuestionNode],operator.add]  
    path_decided: str
    db_state : List[dict]

    final_answer_with_citations : str


class InternalRAGState(TypedDict):
    original_question: str
    question: str
    decomposed_answers: Annotated[List[str], operator.add]
    question_group: Annotated[List[str], operator.add]
    question_group_id: str
    question_tree: Annotated[Optional[QuestionNode], merge_question_nodes]
    question_tree_1:Annotated[Optional[QuestionNode], merge_question_nodes]
    question_tree_2:Annotated[Optional[QuestionNode], merge_question_nodes]
    question_tree_3:Annotated[Optional[QuestionNode], merge_question_nodes]
    analysis_question_groups: List[str]
    answer: str
    documents: List[str]
    documents_after_metadata_filter: List[str]
    no_of_retrievals: int
    metadata: dict
    doc_grading_retries: int
    is_answer_sufficient: bool
    answer_contains_hallucinations: bool
    hallucinations_retries: int
    answer_generation_retries: int
    prev_node: str
    insufficiency_reason: str
    irrelevancy_reason: str
    expanded_question: str
    metadata_filters: List[str]  #  [ company_name , year , intra_metadata ]
    metadata_retries: int
    citations: List[dict]
    analysis_subquestions: Annotated[List[str], operator.add]
    analysis_subresponses: Annotated[
        List[str], operator.add
    ]  # responses from prefetched retreiver responses


class QuestionDecomposer(TypedDict):
    subquestions: Annotated[List[str], operator.add]
    collection: Annotated[List[str], operator.add]
    question: str
    counter: int
    previous_question: str
    decompose_further: bool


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
    question: str  # question asked
    max_analysts: int  # Number of analysts
    human_analyst_feedback: str  # Human feedback
    analysts: List[Analyst]  # Analyst asking questions
