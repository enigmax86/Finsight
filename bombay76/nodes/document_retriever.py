from bombay76 import state, config
from bombay76.retriever import retriever


def retrieve_documents(state: state.InternalRAGState):
    """Retrieve documents using the specified method."""
    print(f"---RETRIEVE DOCUMENTS---")

    question = state["question"]

    # TODO: Use the metadata field to filter out irrelevant documents
    # metadata = state.get("metadata", {})

    docs = retriever.similarity_search(
        question,
        config.NUM_DOCS_TO_RETRIEVE,
    )

    # Filtering out duplicates or irrelevant documents here

    return {"documents": docs, "question": question}


