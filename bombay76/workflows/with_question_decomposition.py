from langgraph.graph import END, StateGraph, START

from bombay76 import state, nodes, edges

from ._1_naive_rag import naive_rag


def _rag_subgraph(state: state.InternalRAGState):
    res = naive_rag.invoke({"question": state["question"]})
    return {"decomposed_answers": [res["answer"]]}


# fmt: off
graph = StateGraph(state.OverallState)
graph.add_node(nodes.decompose_question.__name__, nodes.decompose_question)
graph.add_node("rag", _rag_subgraph)
graph.add_node(nodes.combine_answers.__name__, nodes.combine_answers)
graph.add_edge(START, nodes.decompose_question.__name__)
graph.add_conditional_edges(nodes.decompose_question.__name__, edges.send_decomposed_questions, ["rag"]) # type: ignore
graph.add_edge("rag", nodes.combine_answers.__name__)
graph.add_edge(nodes.combine_answers.__name__, END)
# fmt: on

with_question_decomposition = graph.compile()
