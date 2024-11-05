from bombay76 import state, nodes
from ..config import MAX_HALLUCINATION_RETRIES



def assess_hallucination(state: state.InternalRAGState):
    """
    Checks for hallucinations and decide whether to regenerate the answer or end the workflow.
    
    Args:
        state (state.InternalRAGState): The current graph state.
    
    Returns:
        str: The next node to execute in the workflow.
    """

    print("---CHECK IF GENERATED ANSWER CONTAINS HALLUCINATIONS---")

    # Checking for hallucination flag and  retry count
    if state.get("answer_contains_hallucinations", False):
        _retries = state.get("hallucinations_retries",0)
        print(f"---HALLUCINATIONS DETECTED: RETRY {_retries}---")
        
        if _retries > MAX_HALLUCINATION_RETRIES:
            print("---MAXIMUM HALLUCINATION RETRIES REACHED: ENDING WORKFLOW---")
            return nodes.search_web.__name__ 

        print("---REGENERATING ANSWER---")
        return nodes.generate_answer.__name__  # Retry answer generation node

    print("---NO HALLUCINATIONS DETECTED: ENDING WORKFLOW---")
    return "end_workflow" 
