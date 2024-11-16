import state, config, nodes
from retriever import retriever
from utils import log_message


def retrieve_documents(state: state.InternalRAGState):
    """Retrieve documents using the specified method."""
    question_group_id = state["question_group_id"]

    question = state["question"]
    # metadata = state["metadata"]

    # TODO: Use the metadata field to filter out irrelevant documents
    # metadata = state.get("metadata", {})
    if "xxxxxxxxxx" in question:
        log_message(
            f"------RETRIEVING DOCUMENTS USING HYDE------",
            f"question_group{question_group_id}",
        )
        questions = question.split("xxxxxxxxxx")
        docs1 = retriever.similarity_search(
            questions[0],
            config.NUM_DOCS_TO_RETRIEVE,
        )
        log_message(
            f"------RETRIEVING DOCUMENTS USING REWRITING------",
            f"question_group{question_group_id}",
        )
        docs2 = retriever.similarity_search(
            questions[1],
            config.NUM_DOCS_TO_RETRIEVE,
        )
        docs = docs1 + docs2
    else:
        log_message(
            f"------RETRIEVING DOCUMENTS------", f"question_group{question_group_id}"
        )
        docs = retriever.similarity_search(
            question,
            config.NUM_DOCS_TO_RETRIEVE,
        )

    # Filtering out duplicates or irrelevant documents here

    return {"documents": docs, "question": question}


def retrieve_documents_with_metadata(state: state.InternalRAGState):
    """Retrieve documents using the specified method."""
    question_group_id = state["question_group_id"]
    log_message(
        f"------RETRIEVING DOCUMENTS------", f"question_group{question_group_id}"
    )

    question = state["question"]
    metadata = state["metadata"]

    formatted_metadata = nodes.convert_metadata_to_jmespath(metadata)

    # log_message("------", f"Formatted Metadata (being used for filtering) : \"{formatted_metadata}\" ",f"question_group{question_group_id}")

    # TODO: Use the metadata field to filter out irrelevant documents
    # metadata = state.get("metadata", {})

    docs = retriever.similarity_search(
        question, config.NUM_DOCS_TO_RETRIEVE, metadata_filter=formatted_metadata
    )

    # Filtering out duplicates or irrelevant documents here

    return {"documents": docs, "question": question}
