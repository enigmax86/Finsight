import state, nodes
from utils import log_message
from langgraph.graph import END


def route_initial_query(state: state.OverallState):
    if state["final_answer"] != "none":
        answer = state["final_answer"]
        log_message(f"ANSWER : {answer}")
        return "end_workflow"
    else:
        return nodes.ask_clarifying_questions.__name__
