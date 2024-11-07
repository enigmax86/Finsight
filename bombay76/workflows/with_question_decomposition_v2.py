from langgraph.graph import END, StateGraph, START

from bombay76 import state, nodes, edges
from bombay76.nodes.question_decomposer import question_combiner

from ._10_with_doc_relevance_and_answer_grader import with_doc_relevance


def _rag_subgraph(state: state.InternalRAGState):
    prev_question = None
    prev_answer = None
    for question in state["question_group"]:
        if prev_answer:
            question = question_combiner.invoke(
                {
                    "next_question": question,
                    "prev_question": prev_question,
                    "prev_answer": prev_answer,
                }
            ).combined_question
            print("Combined question: ", question)

        prev_question = question
        prev_answer = with_doc_relevance.invoke({"question": question})["answer"]

    return {
        "decomposed_questions": [prev_question],
        "decomposed_answers": [prev_answer],
    }


# fmt: off
graph = StateGraph(state.OverallState)
graph.add_node(nodes.decompose_question_v2.__name__, nodes.decompose_question_v2)
graph.add_node("rag", _rag_subgraph)
graph.add_node(nodes.combine_answers.__name__, nodes.combine_answers)
graph.add_edge(START, nodes.decompose_question_v2.__name__)
graph.add_conditional_edges(nodes.decompose_question_v2.__name__, edges.send_decomposed_question_groups, ["rag"]) # type: ignore
graph.add_edge("rag", nodes.combine_answers.__name__)
graph.add_edge(nodes.combine_answers.__name__, END)
# fmt: on

with_question_decomposition_v2 = graph.compile()
