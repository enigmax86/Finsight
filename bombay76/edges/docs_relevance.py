from bombay76 import state


def assess_docs_relevance(state: state.GraphState):
    """
    Determines whether to generate an answer, or re-generate a question.
    """

    print("---ASSESS GRADED DOCUMENTS---")

    filtered_documents = state["documents"]

    if not filtered_documents:
        # All documents have been filtered as irrelevant
        # We will re-generate a new query if we have not done so already (at least 3 times)
        # otherwise, we will call web search
        print("---DECISION: ALL DOCUMENTS ARE NOT RELEVANT TO QUESTION---")
        if state["no_of_retrievals"] < 3:
            print("---TRANSFORM QUERY CALLED---")
            return "transform_query"
        else:
            print("---CALLING WEB SEARCH---")
            return "web_search"
    else:
        # We have relevant documents, so generate answer
        print("---DECISION: GENERATE---")
        return "generate"
