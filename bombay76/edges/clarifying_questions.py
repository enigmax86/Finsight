from bombay76 import state, nodes


def refine_query_or_not(state: state.OverallState):
    clarifying_questions=state["clarifying_questions"]
    if not clarifying_questions:
        return "rag"
    else :
        return nodes.refine_query.__name__


