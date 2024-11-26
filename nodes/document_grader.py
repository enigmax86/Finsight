from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from utils import log_message

import state
from llm import llm


class DocumentGrade(BaseModel):
    """Binary score for relevance check on retrieved documents."""

    binary_score: str = Field(
        description="Documents are relevant to the question, 'yes' or 'no'"
    )


class DocumentGraderInput(BaseModel):
    question: str
    document: str


_system_prompt = """You are a grader assessing relevance of a retrieved document to a user question. \n 
    If the document contains keywords, concepts, or related information that aligns with the user's query, consider it relevant.\n
    The goal is not to impose a strict test but to identify if the document generally addresses the user's needs or is aligned with the topic. \n
    While (irrelevant documents marked as relevant) are acceptable, (relevant documents marked as irrelevant) must be avoided at all costs.\n
    Provide a simple binary score: "yes" for relevant and "no" for irrelevant."""
grade_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", _system_prompt),
        ("human", "Retrieved document: \n\n {document} \n\n User question: {question}"),
    ]
)
retrieval_grader = grade_prompt | llm.with_structured_output(DocumentGrade)


def grade_documents(state: state.InternalRAGState):
    """
    Determines whether the retrieved documents are relevant to the question.

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): Updates documents key with only filtered relevant documents
    """
    # f"question_group{question_group_id}"
    question = state["question"]
    documents = state["documents"]
    question_group_id = state["question_group_id"]
    log_message(
        f"------CHECKING RELEVANCE OF {len(documents)} RETRIEVED CHUNKS TO THE QUERY------",
        f"question_group{question_group_id}",
    )

    # Score each doc
    filtered_docs = []
    for d in documents:
        score = retrieval_grader.invoke(
            {"question": question, "document": d.page_content}
        )
        grade = score.binary_score  # type: ignore
        if grade == "yes":
            # log_message("---GRADE: DOCUMENT RELEVANT---",f"question_group{question_group_id}")
            filtered_docs.append(d)
        else:
            # log_message("---GRADE: DOCUMENT NOT RELEVANT---",f"question_group{question_group_id}")
            continue

    return {"documents": filtered_docs, "question": question}
