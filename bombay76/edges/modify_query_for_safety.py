from bombay76 import state, nodes
from langgraph.graph import END


def query_modified_or_not(state: state.OverallState):
    modified_query=state["modified_query"]
    if not modified_query:
        return END
    else :
        return nodes.ask_clarifying_questions.__name__