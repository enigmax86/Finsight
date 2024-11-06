from bombay76 import state, nodes


def refine_query_or_not(state: state.OverallState):
    clarifying_questions=state["clarifying_questions"]
    if not clarifying_questions:
        return nodes.decompose_question_v2.__name__
    else :
        return nodes.refine_query.__name__


