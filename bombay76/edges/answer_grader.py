from bombay76 import state, nodes
from ..config import MAX_ANSWER_GENERATION_RETRIES



def assess_answer(state: state.InternalRAGState):
    """
    Checks if answer satisfies the query and decide whether to regenerate the answer or end the workflow.
    
    Args:
        state (state.InternalRAGState): The current graph state.
    
    Returns:
        str: The next node to execute in the workflow.
    """

    print("---CHECK IF GENERATED ANSWER SATISFY QUERY---")

    # Checking for hallucination flag and  retry count
    if not (state.get("is_answer_sufficient", False)):
        _retries = state.get("answer_generation_retries",0)
        print(f"---ANSWER INSUFFICIENT: RETRY {_retries}---")
        
        if _retries > MAX_ANSWER_GENERATION_RETRIES:
            print("---MAXIMUM ANSWER_GENERATION_RETRIES REACHED: ENDING WORKFLOW---")
            # print(state["answer"])   to see what answer was we getting which was insufficient
            return nodes.search_web.__name__ 

        print("---REROUTING TO RETRIEVER---")
        return nodes.rewrite_question.__name__  # Retry answer generation node

    print("---ANSWER_SUFFICIENT: ENDING WORKFLOW---")
    return "end_workflow"
