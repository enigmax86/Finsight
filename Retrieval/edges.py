
def HIL_or_not(state):
    if state["HIL"]:
        return "call_HIL"
    else:
        return "proceed"
    
def decide_to_generate(state):
    """
    Determines whether to generate an answer, or re-generate a question.

    Args:
        state (dict): The current graph state

    Returns:
        str: Binary decision for next node to call
    """

    print("---ASSESS GRADED DOCUMENTS---")
    state["question"]
    filtered_documents = state["documents"]

    if not filtered_documents:
        # All documents have been filtered check_relevance
        # We will re-generate a new query
        print(
            "---DECISION: ALL DOCUMENTS ARE NOT RELEVANT TO QUESTION---"
        )
        if state["no_of_retrievals"]<3:
            print("---TRANSFORM QUERY CALLED---")
            return "transform_query"
        else:
            print("---CALLING WEB SEARCH---")
            return "web_search"
    else:
        # We have relevant documents, so generate answer
        print("---DECISION: GENERATE---")
        return "generate"

