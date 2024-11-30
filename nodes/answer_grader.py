from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate

import state
from llm import llm
from utils import log_message


class AnswerGrader(BaseModel):
    """Grader assesses whether an answer addresses a question with a binary score and reasoning."""

    binary_score: str = Field(
        description="Answer addresses the question, 'yes' or 'no'"
    )
    reason: str = Field(
        description="Reason why the answer does not address the question (only applicable if binary_score is 'no')"
    )


_system_prompt = """You are a grader assessing whether an answer addresses/resolves a question. 
For each question-answer pair:
1. Give a binary score: 'yes' or 'no'. 
   - 'yes' means the answer resolves the question.
   - 'no' means the answer does not resolve the question.
2. If the binary score is 'no', explain the reason in brief try to infer what parts of the question were not resolved by the generated answer."""

answer_grader_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", _system_prompt),
        ("human", "User question: \n\n {question} \n\n LLM generation: {generation}"),
    ]
)

answer_grader = answer_grader_prompt | llm.with_structured_output(AnswerGrader)


def grade_answer(state: state.InternalRAGState):
    """
    Determines whether the generated answer satisfies the query or not.

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): Updates answer with a hallucination flag if query is unanswered
                      and includes the reason for insufficiency if applicable.
    """
    question_group_id = state.get("question_group_id", 1)
    log_message(
        "------CHECKING IF ANSWER SATISFIES QUERY------",
        f"question_group{question_group_id}",
    )
    question = state["original_question"]
    answer = state["answer"]

    # Score the answer
    score = answer_grader.invoke({"question": question, "generation": answer})
    answer_sufficiency_flag = score.binary_score  # type: ignore
    reason = score.reason if answer_sufficiency_flag == "no" else None

    if answer_sufficiency_flag == "no":
        log_message(
            "------ANSWER IS INSUFFICIENT------", f"question_group{question_group_id}"
        )
        state["is_answer_sufficient"] = False
        state["insufficiency_reason"] = reason
    else:
        log_message(
            "------ANSWER IS SUFFICIENT------", f"question_group{question_group_id}"
        )
        state["is_answer_sufficient"] = True
        state["insufficiency_reason"] = None

    state["answer_generation_retries"] = state.get("answer_generation_retries", 0)
    state["answer_generation_retries"] += 1
    state["prev_node"] = "grade_answer"

    return state
