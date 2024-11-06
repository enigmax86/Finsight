from langgraph.types import Send

from bombay76 import state


def send_decomposed_questions(state: state.OverallState):
    """
    Sends the decomposed questions to the next RAG graphs by fanning out the
    questions so that they run in parallel.
    """
    print("---SEND DECOMPOSED QUESTIONS---")

    questions = state["decomposed_questions"]
    return [Send("rag", {"question": question}) for question in questions]


def send_decomposed_question_groups(state: state.OverallState):
    """
    Sends the decomposed question groups to the next RAG graphs by fanning out the
    questions so that they run in parallel.
    """
    print("---SEND DECOMPOSED QUESTION GROUPS---")

    question_groups = state["decomposed_question_groups"]
    return [Send("rag", {"question_group": group}) for group in question_groups]
