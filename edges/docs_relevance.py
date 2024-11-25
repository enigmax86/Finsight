import state, nodes
from config import DOCS_RELEVANCE_THRESHOLD
from utils import log_message


def assess_docs_relevance(state: state.InternalRAGState):
    """
    Determines whether to generate an answer, or re-generate a question.
    """
    question_group_id = state.get("question_group_id", 1)
    # log_message("---ASSESS GRADED DOCUMENTS---",f"question_group{question_group_id}")

    filtered_documents = state["documents"]  # Accessing the internal state dictionary
    # log_message("filtered documents length : " + str(len(filtered_documents)),f"question_group{question_group_id}")

    if len(filtered_documents) < DOCS_RELEVANCE_THRESHOLD:
        # All documents have been filtered as irrelevant
        # We will re-generate a new query if we have not done so already (at least 3 times)
        # otherwise, we will call web search
        log_message(
            f"------NO. OF RELEVANT DOCS = {len(filtered_documents)}, SO MODIFYING QUERY------",
            f"question_group{question_group_id}",
        )
        doc_grading_retries = state.get("doc_grading_retries", 0)
        log_message(
            "-----doc_grading_retries : " + str(doc_grading_retries),
            f"question_group{question_group_id}",
        )
        metadata_retries = state.get("metadata_retries", 0)
        if metadata_retries >= 3:
            log_message(
                "------CALLING WEB SEARCH------", f"question_group{question_group_id}"
            )
            return nodes.search_web.__name__
        elif doc_grading_retries < 3:
            log_message(
                "------TRANSFORMING QUERY USING REWRITE AND HYDE------",
                f"question_group{question_group_id}",
            )
            return nodes.rewrite_with_hyde.__name__
        else:
            log_message(
                "------CALLING WEB SEARCH------", f"question_group{question_group_id}"
            )
            return nodes.search_web.__name__
    else:
        # We have relevant documents, so generate answer
        log_message(
            f"------NO. OF RELEVANT DOCS = {len(filtered_documents)}, SO GENEARTING ANSWER------",
            f"question_group{question_group_id}",
        )
        return nodes.generate_answer.__name__
