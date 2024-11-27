import state, nodes

def refine_query_or_not(state: state.OverallState):
    clarifying_questions = state["clarifying_questions"]
    if not clarifying_questions:
        return nodes.decompose_question_v2.__name__
    else:
        return nodes.refine_query.__name__

def refine_query_or_not_original(state: state.OverallState):
    clarifying_questions = state["clarifying_questions"]
    if not clarifying_questions:
        return nodes.ask_analysis_question.__name__
    else:
        return nodes.refine_query.__name__


# TODO: What if the user response is like "No Analysis" for the analysis suggested?
# Then, it should go back to original workflow, but currently it does not!
def check_query_type(state: state.OverallState):
    analysis_question = state["analysis_question"]
    if "No Analysis Required" in analysis_question:
        return nodes.decompose_question_v2.__name__
    else:
        return nodes.create_analysts.__name__
