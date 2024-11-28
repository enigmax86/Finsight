from langchain.schema import Document
from langchain_community.tools.tavily_search import TavilySearchResults

from utils import log_message

web_search_tool = TavilySearchResults(max_results=3)


def search_web(state):
    """
    Web search based on the re-phrased question.

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): Updates documents key with appended web results
    """

    log_message("---WEB SEARCH---")
    question = state["original_question"]

    # Perform web search
    docs = web_search_tool.invoke({"query": question})
    # print("docs:", docs)  # Debugging line to inspect docs structure

    # Process docs based on its actual structure
    if isinstance(docs, list) and all(isinstance(d, Document) for d in docs):
        web_results = "\n".join(
            [d.page_content for d in docs]
        )  # If docs are Document instances
    elif isinstance(docs, list) and all(
        isinstance(d, dict) and "content" in d for d in docs
    ):
        web_results = "\n".join(
            [d["content"] for d in docs]
        )  # If docs are dictionaries
    else:
        web_results = "\n".join(
            docs
        )  # Assume docs is a list of strings or has content directly
    
    # Wrap the final results in a Document
    web_results = Document(page_content=web_results)

    return {"documents": [web_results], "question": question}
