import state, nodes
from langgraph.graph import END
from utils import log_message


def path_decided(state: state.OverallState):
    path_decided = state["path_decided"]
    if state["final_answer"] == "Generate from context":
        log_message("Can be answered from old context")
        return nodes.general_llm.__name__
    if path_decided == "web":
        log_message("---SENDING QUERY TO WEB SEARCH MODULE---")
        return nodes.search_web.__name__
    elif path_decided == "general":
        log_message("---SENDING QUERY TO QUESTION-ANSWERING MODULE---")
        return nodes.general_llm.__name__
    else:
        log_message("---SENDING QUERY TO FINANCIAL MODULE---")
        return nodes.ask_clarifying_questions.__name__
