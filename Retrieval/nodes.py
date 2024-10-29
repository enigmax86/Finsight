from langchain.schema import Document

from agents import metadata_extractor, missing_info_detector, retrieval_grader, question_rewriter, rag_chain, rerank_documents, create_retrieval_agent

from tools import web_search_tool


def extract_metadata(state):
    """
    Extract metadata from the user query to optimize document retrieval.
    export TAVILY_API_KEY="your-api-key"

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): New key added to state, metadata, that contains extracted metadata
    """
    print("---EXTRACT METADATA---")
    query = state["question"]

    # Use the metadata extractor to extract relevant information from the query
    extracted_metadata = metadata_extractor.invoke({"query": query})

    # Unpack metadata for easy access
    company_name = extracted_metadata.company_name
    filing_date_range = extracted_metadata.filing_date_range
    topics = extracted_metadata.topics

    print(f"Extracted Metadata - Company: {company_name}, Date Range: {filing_date_range}, Topics: {topics}")
    
    return {
        "question": query,
        "metadata": {
            "company_name": company_name,
            "filing_date_range": filing_date_range,
            "topics": topics
        }
    }


def retrieve(state, method='semantic_search'):

    """Retrieve documents using the specified method."""
    print(f"---RETRIEVE USING METHOD: {method.upper()}---")

    question = state["question"]
    metadata = state.get("metadata", {})

    data_folder = "data"
    retrieval_agent = create_retrieval_agent(data_folder)
    
    combined_docs = []
    top_k = 5 

    if method == 'keyword_search':
        print("---PERFORMING KEYWORD SEARCH---")
        combined_docs = retrieval_agent.keyword_search(question)
        
    elif method == 'semantic_search':
        print("---PERFORMING SEMANTIC SEARCH---")
        combined_docs = retrieval_agent.semantic_search(question, top_k)
        
    # Filtering out duplicates or irrelevant documents here
    
    # Deduplicate documents based on their content
    combined_docs = list({doc.page_content: doc for doc in combined_docs}.values())  # Deduplicate based on page_content

    return {"documents": combined_docs, "question": question}


def generate(state):
    """
    Generate answer

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): New key added to state, generation, that contains LLM generation
    """
    print("---GENERATE---")
    question = state["question"]
    documents = state["documents"]
    documents=rerank_documents(question,documents)

    # RAG generation
    generation = rag_chain.invoke({"context": documents, "question": question})
    return {"documents": documents, "question": question, "generation": generation}

def detect_missing_info(state):
    """
    Determines whether the retrieved documents contain enough information to answer the question
    """
    print("---CHECK IF ANY DATA IS MISSING---")
    question=state["question"]
    documents=state["documents"]
    detector_output=missing_info_detector.invoke({"question":question,"documents":documents})
    if detector_output.sufficiency=="insufficient" :
        missing_info=detector_output.missing_info
        print("---RETRIEVED DOCUMENTS ARE NOT SUFFICIENT TO ANSWER THE QUERY---")
        for m in missing_info:
            print("MISSING INFO :",m) 
        return {"question":question,"documents":documents,"HIL": True,"missing_info":missing_info}
    else:
        return {"question":question,"documents":documents,"HIL": False}
        
    
def grade_documents(state):
    """
    Determines whether the retrieved documents are relevant to the question.

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): Updates documents key with only filtered relevant documents
    """

    print("---CHECK DOCUMENT RELEVANCE TO QUESTION---")
    question = state["question"]
    documents = state["documents"]

    # Score each doc
    filtered_docs = []
    for d in documents:
        score = retrieval_grader.invoke(
            {"question": question, "document": d.page_content}
        )
        grade = score.binary_score
        if grade == "yes":
            print("---GRADE: DOCUMENT RELEVANT---")
            filtered_docs.append(d)
        else:
            print("---GRADE: DOCUMENT NOT RELEVANT---")
            continue
    return {"documents": filtered_docs, "question": question}


def transform_query(state):
    """
    Transform the query to produce a better question.

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): Updates question key with a re-phrased question
    """

    print("---TRANSFORM QUERY---")
    question = state["question"]
    documents = state["documents"]

    # Re-write question
    better_question = question_rewriter.invoke({"question": question})
    return {"documents": documents, "question": better_question}


def web_search(state):
    """
    Web search based on the re-phrased question.

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): Updates documents key with appended web results
    """

    print("---WEB SEARCH---")
    question = state["question"]

    # Web search
    docs = web_search_tool.invoke({"query": question})
    web_results = "\n".join([d["content"] for d in docs])
    web_results = Document(page_content=web_results)

    return {"documents": web_results, "question": question}

