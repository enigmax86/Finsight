import state, config, nodes
from retriever import retriever
from utils import log_message
from .quant_qual import qq_converter
from config import METADATA_FILTER_INIT

def metadata_fallback(metadata_filters , documents , metadata_retries , doc_grading_retries): 

    # Assuming metadata_filters initialized as : ['company_name' , 'year' , 'intra_metadata']
    if len(documents) == 1 and documents[0] == "None":
        pass
    else:
        if len(metadata_filters) == 0:
            pass
        elif metadata_retries != 0:
            metadata_filters.pop()
        elif doc_grading_retries == 1:
            metadata_filters.pop()
        elif doc_grading_retries == 2:
            metadata_filters = []
        else:
            pass

    return metadata_filters


def retrieve_documents(state: state.InternalRAGState):
    question_group_id = state.get("question_group_id", 1)
    log_message(
        f"------RETRIEVING DOCUMENTS------", f"question_group{question_group_id}"
    )

    question = state["question"]
    documents = state.get("documents", ["None"])
    metadata_filters = state.get("metadata_filters", ["company_name", "year", "intra"])
    metadata_retries = state.get("metadata_retries", 0)
    doc_grading_retries = state.get("doc_grading_retries", 0)
    metadata_filters = metadata_fallback(
        metadata_filters, documents, metadata_retries, doc_grading_retries
    )
    state["metadata_retries"] = metadata_retries
    state["doc_grading_retries"] = doc_grading_retries
    state["metadata_filters"] = metadata_filters

    # Retrieval using rewriting and hyde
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
        docs = retriever.similarity_search(
            question,
            config.NUM_DOCS_TO_RETRIEVE,
        )

    state["documents"] = docs
    state["original_question"] = state.get("original_question" , question)
    return state


def retrieve_documents_with_metadata(state: state.InternalRAGState):
    """Retrieve documents using the specified method."""
    question_group_id = state.get("question_group_id", 1)
    log_message(
        f"------RETRIEVING DOCUMENTS------", f"question_group{question_group_id}"
    )

    question = state["question"]
    metadata = state["metadata"]
    documents = state.get("documents", ["None"])
    metadata_filters = state.get("metadata_filters", METADATA_FILTER_INIT)
    metadata_retries = state.get("metadata_retries", 0)
    doc_grading_retries = state.get("doc_grading_retries", 0)
    metadata_filters = metadata_fallback(
        metadata_filters, documents, metadata_retries, doc_grading_retries
    )
    state["metadata_retries"] = metadata_retries
    state["doc_grading_retries"] = doc_grading_retries
    state["metadata_filters"] = metadata_filters

    # Retrieval using rewriting and hyde
    questions = question.split("xxxxxxxxxx")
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

    docs = []
    if len(metadata_filters) == 0:
        for question in questions:
            docs.extend(
                retriever.similarity_search(question, config.NUM_DOCS_TO_RETRIEVE)
            )
    else:
        formatted_metadata = nodes.convert_metadata_to_jmespath(
            metadata, metadata_filters
        )
        state["formatted_metadata"] = formatted_metadata
        print(f"\n\nformatted metadata :\n\n {formatted_metadata} \n\n")
        for question in questions:
            docs = retriever.similarity_search(
                question,
                config.NUM_DOCS_TO_RETRIEVE,
                metadata_filter=formatted_metadata,
            )

    # TODO: Enable this after the indexing part is done
    # Quantitative and Qualitative Query
    # _res = qq_converter.invoke({"question": question})
    # quant_que = res.quantitative_part
    # qual_que = res.qualitative_part
    # formatted_metadata_text = formatted_metadata + " && variant == `\"{'text'}\"`"
    # formatted_metadata_table = (
    #     formatted_metadata
    #     + " && (variant == `\"{'table'}\"` || variant == `\"{'text','table'}\"`)"
    # )
    # docs_text = retriever.similarity_search(
    #     qual_que, config.NUM_DOCS_TO_RETRIEVE, metadata_filter=formatted_metadata_text
    # )
    # docs_table = retriever.similarity_search(
    #     quant_que, config.NUM_DOCS_TO_RETRIEVE, metadata_filter=formatted_metadata_table
    # )

    state["documents"] = docs 
    state["documents_after_metadata_filter"] = docs 
    state["prev_node"] = nodes.retrieve_documents_with_metadata.__name__
    state["original_question"] = state.get("original_question" , question)

    # return {
    #     "documents": docs,
    #     "documents_after_metadata_filter": docs,
    #     "prev_node": nodes.retrieve_documents_with_metadata.__name__,
    #     "original_question": state.get("original_question", question),
    # }
    return state 
