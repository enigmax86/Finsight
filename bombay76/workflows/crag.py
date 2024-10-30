from langgraph.graph import END, StateGraph, START

from bombay76 import state, nodes, edges

_crag = StateGraph(state.GraphState)
_crag.add_node(nodes.search_web.__name__, nodes.search_web)
_crag.add_node(nodes.retrieve_documents.__name__, nodes.retrieve_documents)
_crag.add_node(nodes.grade_documents.__name__, nodes.grade_documents)
_crag.add_node(nodes.generate_answer.__name__, nodes.generate_answer)
_crag.add_node(nodes.rewrite_question.__name__, nodes.rewrite_question)
_crag.add_node(nodes.extract_metadata.__name__, nodes.extract_metadata)
_crag.add_edge(START, nodes.extract_metadata.__name__)
_crag.add_edge(nodes.extract_metadata.__name__, nodes.retrieve_documents.__name__)
_crag.add_edge(nodes.search_web.__name__, nodes.generate_answer.__name__)
_crag.add_edge(nodes.retrieve_documents.__name__, nodes.grade_documents.__name__)
_crag.add_conditional_edges(
    nodes.grade_documents.__name__,
    edges.assess_docs_relevance,
    {
        nodes.rewrite_question.__name__: nodes.rewrite_question.__name__,
        nodes.search_web.__name__: nodes.search_web.__name__,
        nodes.generate_answer.__name__: nodes.generate_answer.__name__,
    },
)
_crag.add_edge(nodes.rewrite_question.__name__, nodes.retrieve_documents.__name__)
_crag.add_edge(nodes.generate_answer.__name__, END)

crag = _crag.compile()
