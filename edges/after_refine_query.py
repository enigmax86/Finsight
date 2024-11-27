import state, nodes
from utils import log_message
from langgraph.graph import END


def naive_or_complex(state: state.OverallState):
    if state["path_decided"] == "simple_financial":
        return "naive_rag"
    else:
        return nodes.decompose_question_v2.__name__