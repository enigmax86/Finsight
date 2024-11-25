import state, nodes
from langgraph.graph import END
from utils import log_message


def path_decided(state: state.OverallState):
    path_decided = state["path_decided"]
    if path_decided == "simple_financial":
        log_message("---SENDING QUERY TO NAIVE RAG MODULE---")
        return "naive_rag"
    elif path_decided == "complex_financial":
        log_message(
            "---SENDING QUERY TO COMPLETE RAG MODULE---ANALYSING FOR CLARIFICATION---"
        )
        return nodes.ask_clarifying_questions.__name__
    elif path_decided == "web":
        log_message("---SENDING QUERY TO WEB SEARCH MODULE---")
        return nodes.search_web.__name__
    else:
        log_message("---SENDING QUERY TO QUESTION-ANSWERING MODULE---")
        return nodes.general_llm.__name__
