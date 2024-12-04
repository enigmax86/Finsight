import state
from utils import log_message

def decide_path(state: state.OverallState):
    log_message("----DECIDING PATH 1----")
    path_decided = state["path_decided"]
    if state["final_answer"] == "Generate from context":
        log_message("Can be answered from old context")
        return "direct"
    if path_decided == "web":
        log_message("---SENDING QUERY TO WEB SEARCH MODULE---")
        return "web"
    else:
        log_message("---SENDING QUERY TO FINANCIAL MODULE---")
        return "ask_questions"


def decide_path_post_clarification(state: state.OverallState):
    path_decided = state["path_decided"]
    log_message("----DECIDING PATH POST CLARIFICATION----")
    log_message(f"Path Decided:  {path_decided} | state['final_answer'] : {state['final_answer']}" , 1)
    if state["final_answer"] == "Generate from context":
        log_message("Can be answered from old context")
        return "direct"
    if path_decided == "simple_financial":
        return "rag"
    if path_decided == "complex_financial":
        return "decomposed_rag"
    if path_decided == "discuss":
        return "persona"
