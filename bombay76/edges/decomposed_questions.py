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
