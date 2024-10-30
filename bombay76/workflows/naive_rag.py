from langgraph.graph import END, StateGraph, START

from bombay76 import state, nodes

_naive_rag = StateGraph(state.GraphState)
_naive_rag.add_node(nodes.retrieve_documents.__name__, nodes.retrieve_documents)
_naive_rag.add_node(nodes.generate_answer.__name__, nodes.generate_answer)
_naive_rag.add_edge(START, nodes.retrieve_documents.__name__)
_naive_rag.add_edge(nodes.retrieve_documents.__name__, nodes.generate_answer.__name__)
_naive_rag.add_edge(nodes.generate_answer.__name__, END)

naive_rag = _naive_rag.compile()
