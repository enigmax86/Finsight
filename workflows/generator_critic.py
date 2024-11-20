from langgraph.graph import END, StateGraph, START
import uuid

import state, nodes, edges
from utils import log_message
from nodes.question_decomposer import question_combiner
from ._10_with_doc_relevance_and_answer_grader import with_doc_relevance


def rag1_to_rag2(state: state.InternalRAGState):
    print("State here is ------------------------------------", state)
    if len(state["question_group"][-1]) == 1:
        return nodes.combine_answers.__name__
    else:
        return rag2.__name__


def rag2_to_rag3(state: state.InternalRAGState):
    print("State here is ------------------------------------", state)
    if len(state["question_group"][-1]) == 2:
        return nodes.combine_answers.__name__
    else:
        return rag3.__name__

def rag1(state: state.InternalRAGState):
    # prev_question = None
    # prev_answer = None
    question_group_id = str(uuid.uuid4())
    # for question in state["question_group"]:
    # question_group_id=state["question_group_id"]
    # if prev_answer:
    #     question = question_combiner.invoke(
    #         {
    #             "next_question": question,
    #             "prev_question": prev_question,
    #             "prev_answer": prev_answer,
    #         }
    #     ).combined_question
    #     log_message(f"Combined question:  {question}",f"question_group{question_group_id}")

    # prev_question = question
    answer1 = with_doc_relevance.invoke(
        {
            "question": state["question_group"][-1][0],
            "question_group_id": question_group_id,
        }
    )["answer"]

    return {
        # "decomposed_questions": [prev_question],
        "decomposed_answers": [answer1],
        "question_group": [state["question_group"]],
        # "number_of_question" : [len(state["question_group"])]
    }


def rag2(state: state.InternalRAGState):
    # prev_question = None
    # prev_answer = None
    question_group_id = str(uuid.uuid4())
    # for question in state["question_group"]:
    #     # question_group_id=state["question_group_id"]
    #     if prev_answer:
    question = question_combiner.invoke(
        {
            "next_question": state["question_group"][-1][1],
            "prev_question": state["question_group"][-1][0],
            "prev_answer": state["decomposed_answers"][0],
        }
    ).combined_question
    log_message(f"Combined question:  {question}", f"question_group{question_group_id}")
    answer = with_doc_relevance.invoke(
        {"question": question, "question_group_id": question_group_id}
    )["answer"]

    # decomposed_answers = state["decomposed_answers"][-1].append(answer)

    return {
        # "decomposed_questions": [prev_question],
        "decomposed_answers": [answer],
        "question_group": [state["question_group"]],
        # "number_of_question" : [len(state["question_group"])]
    }


def rag3(state: state.InternalRAGState):
    # prev_question = None
    # prev_answer = None
    question_group_id = str(uuid.uuid4())
    # for question in state["question_group"]:
    #     # question_group_id=state["question_group_id"]
    #     if prev_answer:
    question = question_combiner.invoke(
        {
            "next_question": state["question_group"][-1][2],
            "prev_question": state["question_group"][-1][1],
            "prev_answer": state["decomposed_answers"][1],
        }
    ).combined_question
    log_message(f"Combined question:  {question}", f"question_group{question_group_id}")
    answer = with_doc_relevance.invoke(
        {"question": question, "question_group_id": question_group_id}
    )["answer"]

    # decomposed_answers = state["decomposed_answers"][-1].append(answer)

    return {
        # "decomposed_questions": [prev_question],
        "decomposed_answers": [answer],
        # "number_of_question" : [len(state["question_group"])]
        "question_group": [state["question_group"]],
    }


# fmt: off
graph = StateGraph(state.OverallState)
graph.add_node(nodes.process_query.__name__,nodes.process_query)
graph.add_node(nodes.check_safety.__name__, nodes.check_safety)
graph.add_node(nodes.decompose_question_v4.__name__, nodes.decompose_question_v4)
graph.add_node(nodes.critic_node.__name__,nodes.critic_node)
graph.add_node(nodes.ask_clarifying_questions.__name__,nodes.ask_clarifying_questions)
graph.add_node(nodes.refine_query.__name__,nodes.refine_query)
graph.add_node(rag1.__name__, rag1)
graph.add_node(rag2.__name__, rag2)
graph.add_node(rag3.__name__, rag3)
graph.add_node(nodes.combine_answers.__name__, nodes.combine_answers)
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

graph.add_conditional_edges(nodes.critic_node.__name__, edges.critic_check, [rag1.__name__,nodes.decompose_question_v4.__name__]) # type: ignore


graph.add_conditional_edges(rag1.__name__, rag1_to_rag2,
                                [
                                nodes.combine_answers.__name__,
                                rag2.__name__,
                                ])
graph.add_conditional_edges(rag2.__name__, rag2_to_rag3,
                                [
                                nodes.combine_answers.__name__,
                               rag3.__name__
                                ])
graph.add_edge(rag3.__name__, nodes.combine_answers.__name__)
graph.add_edge(nodes.combine_answers.__name__, END)

from langgraph.checkpoint.memory import MemorySaver

memory = MemorySaver()
final_workflow = graph.compile(
    checkpointer=memory, interrupt_before=[nodes.refine_query.__name__]
)

