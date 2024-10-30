from langgraph.graph import END, StateGraph, START

from bombay76 import state, nodes

# fmt: off
_rag_with_metadata_extraction = StateGraph(state.GraphState)
_rag_with_metadata_extraction.add_node(nodes.retrieve_documents.__name__, nodes.retrieve_documents)
_rag_with_metadata_extraction.add_node(nodes.extract_metadata.__name__, nodes.extract_metadata)
_rag_with_metadata_extraction.add_node(nodes.generate_answer.__name__, nodes.generate_answer)
_rag_with_metadata_extraction.add_edge(START, nodes.extract_metadata.__name__)
_rag_with_metadata_extraction.add_edge(nodes.extract_metadata.__name__, nodes.retrieve_documents.__name__)
_rag_with_metadata_extraction.add_edge(nodes.retrieve_documents.__name__, nodes.generate_answer.__name__)
_rag_with_metadata_extraction.add_edge(nodes.generate_answer.__name__, END)
# fmt: on

rag_with_metadata_extraction = _rag_with_metadata_extraction.compile()
