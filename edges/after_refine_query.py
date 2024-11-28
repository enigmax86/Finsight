import state, nodes
from utils import log_message
from langgraph.graph import END


def naive_or_complex(state: state.OverallState):
    path_decided = state["path_decided"]
    
    if (path_decided == "simple_financial"):
        return "naive_rag"
    elif (state["analysis_required"] == "yes"):
        return "analysis"
    elif (path_decided == "complex_financial"):
        return nodes.decompose_question_v2.__name__
    else:
        return "persona_rag"