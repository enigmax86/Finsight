from langchain import hub
from langchain_core.output_parsers import StrOutputParser

from bombay76 import llm, state

prompt = hub.pull("rlm/rag-prompt")
rag_chain = prompt | llm.llm | StrOutputParser()


def generate_answer(state: state.InternalRAGState):
    """
    Generates the answer based on the documents and the question present in the state.
    """

    print("---GENERATE---")
    question = state["question"]
    documents = state["documents"]

    # RAG generation
    answer: str = rag_chain.invoke({"context": documents, "question": question})
    return {"documents": documents, "question": question, "answer": answer}
