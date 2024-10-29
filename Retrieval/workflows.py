from langgraph.graph import END, StateGraph, START

from state import GraphState
from nodes import web_search, retrieve, grade_documents, generate, transform_query, extract_metadata
from edges import decide_to_generate


def NaiveRAG(workflow):
    # Add nodes with explicit names and function actions
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("generate", generate)
    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate",END)
    return workflow
    
    # Add edges using the specified node names
    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", END)
    
    return


def RAG_with_metadata_extraction(workflow):
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("extract_metadata",extract_metadata)
    workflow.add_node("generate", generate)
    workflow.add_edge(START,    "extract_metadata")
    workflow.add_edge("extract_metadata","retrieve")
    workflow.add_edge("retrieve","generate")
    workflow.add_edge("generate",END)
    return

def CRAG(workflow):
    workflow.add_node("web_search", web_search)  # web search
    workflow.add_node("retrieve", retrieve)  # retrieve
    workflow.add_node("grade_documents", grade_documents)  # grade documents
    workflow.add_node("generate", generate)  # generatae
    workflow.add_node("transform_query", transform_query) 
    workflow.add_node("extract_metadata",extract_metadata) # transform_query
    workflow.add_edge(START,"extract_metadata")
    workflow.add_edge("extract_metadata","retrieve")
    workflow.add_edge("web_search", "generate")
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_conditional_edges(
        "grade_documents",
        decide_to_generate,
        {
            "transform_query": "transform_query",
            "web_search": "web_search",
            "generate": "generate",
        },
    )
    workflow.add_edge("transform_query", "retrieve")
    workflow.add_edge("generate",END)
    return 

