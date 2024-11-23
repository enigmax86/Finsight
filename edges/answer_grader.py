import state, nodes
from config import MAX_ANSWER_GENERATION_RETRIES
from utils import log_message
from langgraph.graph import END


def assess_answer(state: state.InternalRAGState):
    """
    Checks if answer satisfies the query and decide whether to regenerate the answer or end the workflow.

    Args:
        state (state.InternalRAGState): The current graph state.

    Returns:
        str: The next node to execute in the workflow.
    """
    question_group_id = state["question_group_id"]
    log_message(
        "------CHECKING IF GENERATED ANSWER SATISFY QUERY------",
        f"question_group{question_group_id}",
    )

    # Checking for hallucination flag and  retry count
    if not (state.get("is_answer_sufficient", False)):
        _retries = state.get("answer_generation_retries", 0)
        # log_message(f"---ANSWER INSUFFICIENT: RETRY {_retries}---",f"question_group{question_group_id}")

        if _retries > MAX_ANSWER_GENERATION_RETRIES:
            log_message(
                "------ANSWER INSUFFICIENT: MAXIMUM ANSWER_GENERATION_RETRIES REACHED: ENDING WORKFLOW------",
                f"question_group{question_group_id}",
            )
            # log_message(state["answer"])   to see what answer was we getting which was insufficient
            return nodes.search_web.__name__

        log_message(
            "------ANSWER INSUFFICIENT: REROUTING TO RETRIEVER------",
            f"question_group{question_group_id}",
        )
        return nodes.rewrite_with_hyde.__name__  # Retry answer generation node

    log_message(
        "------ANSWER SUFFICIENT: ENDING WORKFLOW------",
        f"question_group{question_group_id}",
    )
    return END
