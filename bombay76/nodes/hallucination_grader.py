from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate

from bombay76 import state
from bombay76.llm import llm


class HallucinationGrade(BaseModel):
    """Binary score for hallucination check on generated answers."""

    binary_score: str = Field(
        description="Answer contains hallucination, 'yes' or 'no'"
    )


class HallucinationGraderInput(BaseModel):
    answer: str
    supporting_documents: str


_system_prompt = """You are a grader assessing if the generated answer contains hallucinations based on the supporting documents. \n
    If the answer includes information that is not directly supported or contradicted by the supporting documents, label it as containing hallucinations. \n
    Be lenient in minor paraphrasing or inferred conclusions, but any unsupported facts or details should be flagged as hallucinations.\n
    Provide a binary score 'yes' or 'no' to indicate whether the answer contains hallucinations."""
hallucination_grade_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", _system_prompt),
        ("human", "Generated answer: \n\n {answer} \n\n Supporting documents: {supporting_documents}"),
    ]
)
hallucination_grader = hallucination_grade_prompt | llm.with_structured_output(HallucinationGrade)


def grade_hallucinations(state: state.InternalRAGState):
    """
    Determines whether the generated answer contains hallucinations based on supporting documents.

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): Updates answer with a hallucination flag if hallucinations are detected
    """

    print("---CHECK GENERATED ANSWER FOR HALLUCINATIONS---")
    answer = state["answer"]
    supporting_documents = " ".join([doc.page_content for doc in state["documents"]])

    # Score the answer
    score = hallucination_grader.invoke(
        {"answer": answer, "supporting_documents": supporting_documents}
    )
    hallucination_flag = score.binary_score  # type: ignore

    if hallucination_flag == "yes":
        print("---GRADE: ANSWER CONTAINS HALLUCINATIONS---")
        state["answer_contains_hallucinations"] = True
    else:
        print("---GRADE: ANSWER DOES NOT CONTAIN HALLUCINATIONS---")
        state["answer_contains_hallucinations"] = False
    
    state["hallucinations_retries"] = state.get("hallucinations_retries",0)
    # print("hallucination_retries1",state.get("hallucinations_retries"))
    state["hallucinations_retries"] +=1 

    return state 
