from typing import List, Tuple

from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate

from bombay76.llm import llm
from bombay76 import state

# TODO: use a more specific model for document reranking such as Cohere


class DocumentRerank(BaseModel):
    """Structure for document reranking based on query relevance."""

    relevance_score: float = Field(
        description="A numerical score indicating document relevance to the query."
    )
    summary: str = Field(
        description="Short summary highlighting why this document is relevant to the query."
    )


# System prompt for reranking
_system_prompt = """You are a document reranker that evaluates the relevance of retrieved documents to a user's query. 
Given a document and a query, assign a relevance score between 0 and 1 (1 being the highest relevance) based on how well the document addresses the query.
Additionally, provide a brief summary explaining why the document is relevant to the query."""

rerank_prompt_template = ChatPromptTemplate.from_messages(
    [
        ("system", _system_prompt),
        (
            "human",
            "Query: {query}\nDocument: {document}\nProvide a relevance score and explanation for this document.",
        ),
    ]
)
reranker = rerank_prompt_template | llm.with_structured_output(DocumentRerank)


# def rerank_documents(query: str, documents: List[str]) -> List[Tuple[str, float]]:
def rerank_documents(state: state.InternalRAGState):
    print("---RERANKING DOCUMENTS---")
    reranked_docs = []
    documents = state["documents"]
    query = state["question"]
    # Apply the reranking prompt to each document
    for document in documents:
        result = reranker.invoke(input= {"query":query, "document":document})  # type: ignore
        reranked_docs.append((document, result.relevance_score))

    # Sort documents by relevance score (highest first)
    reranked_docs = sorted(reranked_docs, key=lambda x: x[1], reverse=True)
    reranked = []
    for doc, score in reranked_docs:
        reranked.append(doc)
    
    state["documents"] = rerank_documents
    return state


