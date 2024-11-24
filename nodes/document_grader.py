from concurrent.futures import ThreadPoolExecutor
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from utils import log_message

import state , nodes
from llm import llm


class DocumentGrade(BaseModel):
    """Binary score and reason for relevance check on retrieved documents."""
    binary_score: str = Field(
        description="Documents are relevant to the question, 'yes' or 'no'."
    )
    reason: str = Field(
        description="A brief reason explaining why the document is relevant or irrelevant."
    )


class DocumentGraderInput(BaseModel):
    question: str
    document: str


_system_prompt = """You are a grader assessing relevance of a retrieved document to a user question. \n 
If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant. \n
It does not need to be a stringent test. The goal is to filter out erroneous retrievals. \n
Give a binary score 'yes' or 'no' to indicate whether the document is relevant to the question, \n
and provide a brief reason (including what data asked by the query was missing in the document) if the answer is 'no' """
grade_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", _system_prompt),
        ("human", "Retrieved document: \n\n {document} \n\n User question: {question}"),
    ]
)
retrieval_grader = grade_prompt | llm.with_structured_output(DocumentGrade)


def grade_document(question, document):
    """
    Helper function to grade a single document.
    """
    score = retrieval_grader.invoke({"question": question, "document": document.page_content})
    return {
        "grade": score.binary_score,
        "reason": score.reason,
        "document": document
    }


def grade_documents(state: state.InternalRAGState):
    """
    Determines whether the retrieved documents are relevant to the question and collects reasons for irrelevance.

    Args:
        state (dict): The current graph state.

    Returns:
        state (dict): Updates documents key with only filtered relevant documents and includes reasons for irrelevance.
    """
    question = state["question"]
    documents = state["documents"]
    doc_grading_retries = state.get("doc_grading_retries" , 0)

    # Sending all chunks for relevance grading parallely to improve efficiency
    with ThreadPoolExecutor() as executor:
        results = list(executor.map(lambda doc: grade_document(question, doc), documents))

    filtered_docs = [res["document"] for res in results if res["grade"] == "yes"]
    reasons = [res["reason"] for res in results if res["grade"] == "no"]

    concatenated_reasons = " | ".join(reasons)
    return {
        "documents": filtered_docs,
        "question": question,
        "irrelevancy_reason": concatenated_reasons,
        "prev_node": nodes.grade_documents.__name__, 
        "doc_grading_retries" : doc_grading_retries + 1 ,
    }
