from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from utils import log_message

import state
from llm import llm


class AnswerGrader(BaseModel):
    """Binary score to assess answer addresses question."""

    binary_score: str = Field(
        description="Answer addresses the question, 'yes' or 'no'"
    )


_system_prompt = """You are a grader assessing whether an answer addresses / resolves a question \n 
     Give a binary score 'yes' or 'no'. Yes' means that the answer resolves the question."""
answer_grader_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", _system_prompt),
        ("human", "User question: \n\n {question} \n\n LLM generation: {generation}"),
    ]
)

answer_grader = answer_grader_prompt | llm.with_structured_output(AnswerGrader)


def grade_answer(state: state.InternalRAGState):
    """
    Determines whether the generated answer satisfy the query or not.

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): Updates answer with a hallucination flag if query is unanswered
    """
    question_group_id = state["question_group_id"]
    log_message(
        "------CHECKING IF ANSWER SATISFIES QUERY------",
        f"question_group{question_group_id}",
    )
    question = state["question"]
    answer = state["answer"]
    # question = " ".join([doc.page_content for doc in state["documents"]])

    # Score the answer
    score = answer_grader.invoke({"question": question, "generation": answer})
    answer_sufficiency_flag = score.binary_score  # type: ignore

    if answer_sufficiency_flag == "no":
        log_message(
            "------ANSWER IS INSUFFICIENT------", f"question_group{question_group_id}"
        )
        state["is_answer_sufficient"] = False
    else:
        log_message(
            "------ANSWER IS SUFFICIENT------", f"question_group{question_group_id}"
        )
        state["is_answer_sufficient"] = True

    state["answer_generation_retries"] = state.get("answer_generation_retries", 0)
    # log_message("hallucination_retries1",state.get("hallucinations_retries"))
    state["answer_generation_retries"] += 1

    return state
