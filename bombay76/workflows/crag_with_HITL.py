from langgraph.graph import END, StateGraph, START

from bombay76 import state, nodes, edges
from bombay76 import nodes
from .crag import crag

def _rag_subgraph(state: state.InternalRAGState):
    res = crag.invoke({"question": state["question"]})
    return {"decomposed_answers": [res["answer"]]}



graph = StateGraph(state.OverallState)
graph.add_node(nodes.ask_clarifying_questions.__name__,nodes.ask_clarifying_questions)
graph.add_node(nodes.refine_query.__name__,nodes.refine_query)
graph.add_node("rag",_rag_subgraph)
graph.add_edge(START,nodes.ask_clarifying_questions.__name__)
graph.add_conditional_edges(
        nodes.ask_clarifying_questions.__name__,
        edges.refine_query_or_not,
        {
            "rag":"rag",
            nodes.refine_query.__name__:nodes.refine_query.__name__
        }
)
graph.add_edge(nodes.refine_query.__name__,"rag")
graph.add_edge("rag", END)
# Set up memory
from langgraph.checkpoint.memory import MemorySaver

memory = MemorySaver()
crag_with_HITL = graph.compile(checkpointer=memory,interrupt_before=[nodes.refine_query.__name__])
