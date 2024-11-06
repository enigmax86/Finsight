from bombay76 import state, nodes
from ..config import DOCS_RELEVANCE_THRESHOLD

def assess_docs_relevance(state: state.InternalRAGState):
    """
    Determines whether to generate an answer, or re-generate a question.
    """

    print("---ASSESS GRADED DOCUMENTS---")

    filtered_documents = state["documents"]  # Accessing the internal state dictionary
    print("filtered documents length" , len(filtered_documents))

    if len(filtered_documents) <= DOCS_RELEVANCE_THRESHOLD:
        # All documents have been filtered as irrelevant
        # We will re-generate a new query if we have not done so already (at least 3 times)
        # otherwise, we will call web search
        print("---DECISION: NO. OF RELEVANT DOCS LESS THAN THRESHOLD---" )
        loop_step = state.get("loop_step" , 0)
        print("loop_step" , loop_step)
        if loop_step < 5:
            # state["no_of_retrievals"] +=1   # Increment retrieval count using the method
            print("---TRANSFORM QUERY CALLED---")
            return nodes.rewrite_question.__name__
        else:
            print("---CALLING WEB SEARCH---")
            return nodes.search_web.__name__
    else:
        # We have relevant documents, so generate answer
        print("---DECISION: GENERATE---")
        return nodes.generate_answer.__name__
