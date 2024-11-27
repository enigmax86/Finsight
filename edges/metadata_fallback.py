import state, nodes, config


def assess_metadata_filters(state: state.InternalRAGState):
    """
    Determines whether to generate an answer, or re-generate a question.
    """
    question_group_id = state.get("question_group_id", 1)

    documents = state["documents"]
    if len(documents) == 0:
        if state["metadata_retries"] <= config.MAX_METADATA_FILTERING_RETRIES:
            return "retry"
        else:
            return "too_many_retries"

    return "ok"
