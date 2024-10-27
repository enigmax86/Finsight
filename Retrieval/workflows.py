from langgraph.graph import END, StateGraph, START

from state import GraphState
from nodes import web_search, retrieve, grade_documents, generate, transform_query
from edges import decide_to_generate

def NaiveRAG():
    workflow = StateGraph(GraphState)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("generate", generate)
    workflow.add_edge(START, retrieve)
    workflow.add_edge(generate,END)
    return workflow

def 