import state, nodes
from config import MAX_HALLUCINATION_RETRIES
from utils import log_message


def assess_hallucination(state: state.InternalRAGState):
    """
    Checks for hallucinations and decide whether to regenerate the answer or end the workflow.

    Args:
        state (state.InternalRAGState): The current graph state.

    Returns:
        str: The next node to execute in the workflow.
    """
    question_group_id = state.get("question_group_id", 1)
    log_message(
        "---CHECK IF GENERATED ANSWER CONTAINS HALLUCINATIONS---",
        f"question_group{question_group_id}",
    )

    # Checking for hallucination flag and  retry count
    if state.get("answer_contains_hallucinations", False):
        _retries = state.get("hallucinations_retries", 0)
        log_message(
            f"---HALLUCINATIONS DETECTED: RETRY {_retries}---",
            f"question_group{question_group_id}",
        )

        if _retries > MAX_HALLUCINATION_RETRIES:
            log_message(
                "---MAXIMUM HALLUCINATION RETRIES REACHED: ENDING WORKFLOW---",
                f"question_group{question_group_id}",
            )
            return nodes.search_web.__name__

        log_message("---REGENERATING ANSWER---", f"question_group{question_group_id}")
        return nodes.generate_answer.__name__  # Retry answer generation node

    log_message(
        "---NO HALLUCINATIONS DETECTED: ENDING WORKFLOW---",
        f"question_group{question_group_id}",
    )
    return nodes.grade_answer.__name__
