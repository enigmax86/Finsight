from typing import List, TypedDict


class GraphState(TypedDict):
    """
    Represents the state of our graph.
    """

    question: str
    generation: str
    documents: List[str]
    no_of_retrievals: int
    HIL: bool
    missing_info: List[str]
    metadata: dict
