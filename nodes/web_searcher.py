from langchain.schema import Document
from langchain_community.tools.tavily_search import TavilySearchResults

web_search_tool = TavilySearchResults(max_results=3)


def search_web(state):
    """
    Web search based on the re-phrased question.

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): Updates documents key with appended web results
    """

    print("---WEB SEARCH---")
    original_question = state["original_question"]

    # Web search
    try:
        docs = web_search_tool.invoke({"query": original_question})
        web_results = "\n".join([d["content"] for d in docs])
        web_results = Document(page_content=web_results)
    except: 
        web_results = "NONE"

    state['documents'] = web_results

    return state