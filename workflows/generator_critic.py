from langgraph.graph import END, StateGraph, START
import uuid

import state, nodes, edges
from utils import log_message
from nodes.question_decomposer import question_combiner
#from ._10_with_doc_relevance_and_answer_grader import with_doc_relevance

graph = StateGraph(state.OverallState)
graph.add_node(nodes.process_query.__name__,nodes.process_query)
graph.add_node(nodes.check_safety.__name__, nodes.check_safety)
graph.add_node(nodes.decompose_question_v4.__name__, nodes.decompose_question_v4)
graph.add_node(nodes.critic_node.__name__,nodes.critic_node)
graph.add_node(nodes.ask_clarifying_questions.__name__,nodes.ask_clarifying_questions)
graph.add_node(nodes.refine_query.__name__,nodes.refine_query)

graph.add_edge(START, nodes.check_safety.__name__)
graph.add_edge(nodes.check_safety.__name__,nodes.process_query.__name__)
graph.add_conditional_edges(
    nodes.process_query.__name__,
    edges.route_initial_query,
    {
        nodes.ask_clarifying_questions.__name__ : nodes.ask_clarifying_questions.__name__,
        "end_workflow": END
    }
)
graph.add_conditional_edges(
    nodes.check_safety.__name__,
    edges.query_modified_or_not,
    {
        nodes.process_query.__name__:nodes.process_query.__name__,
        END:END
    }
)
graph.add_conditional_edges(
        nodes.ask_clarifying_questions.__name__,
        edges.refine_query_or_not,
        {
            nodes.decompose_question_v4.__name__:nodes.decompose_question_v4.__name__,
            nodes.refine_query.__name__:nodes.refine_query.__name__
        }
)
graph.add_edge(nodes.refine_query.__name__,nodes.decompose_question_v4.__name__)
graph.add_edge(nodes.decompose_question_v4.__name__,nodes.critic_node.__name__)

graph.add_conditional_edges(nodes.critic_node.__name__, edges.critic_check, [END,nodes.decompose_question_v4.__name__]) # type: ignore

from langgraph.checkpoint.memory import MemorySaver

memory = MemorySaver()
final_workflow = graph.compile(
    checkpointer=memory, 
    # interrupt_before=[nodes.refine_query.__name__]
)

