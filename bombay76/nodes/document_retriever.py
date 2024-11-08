from bombay76 import state, config , nodes
from bombay76.retriever import retriever




def retrieve_documents(state: state.InternalRAGState):
    """Retrieve documents using the specified method."""
    print(f"---RETRIEVE DOCUMENTS---")

    question = state["question"]
    # metadata = state["metadata"]

    # TODO: Use the metadata field to filter out irrelevant documents
    # metadata = state.get("metadata", {})

    docs = retriever.similarity_search(
        question,
        config.NUM_DOCS_TO_RETRIEVE,
    )

    # Filtering out duplicates or irrelevant documents here

    return {"documents": docs, "question": question}


def retrieve_documents_with_metadata(state: state.InternalRAGState):
    """Retrieve documents using the specified method."""
    print(f"---RETRIEVE DOCUMENTS---")

    question = state["question"]
    metadata = state["metadata"]

    formatted_metadata = nodes.convert_metadata_to_jmespath(metadata)

    print(f"Formatted Metadata (being used for filtering) : \"{formatted_metadata}\" ")
    
    # TODO: Use the metadata field to filter out irrelevant documents
    # metadata = state.get("metadata", {})

    docs = retriever.similarity_search(
        question,
        config.NUM_DOCS_TO_RETRIEVE,
        metadata_filter = formatted_metadata
    )

    # Filtering out duplicates or irrelevant documents here

    return {"documents": docs, "question": question}