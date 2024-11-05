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
    question = state["question"]

    # Web search
    docs = web_search_tool.invoke({"query": question})
    web_results = []
    res = "\n".join([d["content"] for d in docs])
    res = Document(page_content=res)
    web_results.append(res)
    # web_results = Document(page_content=web_results)

    print("---WEB RESULTS--- :", web_results)

    return {"documents": web_results, "question": question}
