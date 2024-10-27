from typing import List

from typing_extensions import TypedDict


class GraphState(TypedDict):
    """
    Represents the state of our graph.

    Attributes:
        question: question
        generation: LLM generation
        documents: list of documents
    """

    question: str
    generation: str
    documents: List[str]
    no_of_retrievals: int 
    HIL: bool
    missing_info: List[str]
    metadata: dict

DEFAULT_GRAPH_STATE = {
    "no_of_retrievals": 0,
    "metadata":{}
}

def initialize_graph_state(input_data: dict) -> GraphState:
    """
    Initializes GraphState with default values for any missing keys.
    """
    return {**DEFAULT_GRAPH_STATE, **input_data}