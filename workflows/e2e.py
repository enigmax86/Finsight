from langgraph.graph import END, StateGraph, START
from langgraph.checkpoint.memory import MemorySaver

import state, nodes, edges
from config import WORKFLOW_SETTINGS

from .rag_e2e import rag_e2e
from .web_rag import web_rag
from .repeater import repeater
from .kpi import kpi_workflow
from .persona import persona_workflow

def map_fields(mapping:dict):
    # can be used to map two states
    def mapper(state)->state.OverallState:
        return {v:state.get(k,None) for k,v in mapping.items()}
    return mapper

# fmt: off
graph = StateGraph(state.OverallState)

graph.add_node(nodes.general_llm.__name__, nodes.general_llm)
graph.add_node("standalone_rag", rag_e2e)
graph.add_node("standalone_post",map_fields({"answer":"answer","answer":"final_answer"}))
graph.add_node("web_rag", web_rag)
graph.add_node("web_post",map_fields({"answer":"answer","answer":"final_answer"}))
graph.add_node(nodes.identify_missing_reports.__name__, nodes.identify_missing_reports)
graph.add_node(nodes.download_missing_reports.__name__, nodes.download_missing_reports)
graph.add_node("decomposed_rag", repeater)
graph.add_node("kpi_rag", kpi_workflow)
graph.add_node("persona_rag", persona_workflow)

graph.add_node(nodes.combine_conversation_history.__name__, nodes.combine_conversation_history)

if WORKFLOW_SETTINGS["check_safety"]:
    graph.add_node(nodes.check_safety.__name__, nodes.check_safety)

    graph.add_edge(START, nodes.check_safety.__name__)
    graph.add_conditional_edges(
        nodes.check_safety.__name__,
        edges.query_safe_or_not,
        {
            "yes": nodes.combine_conversation_history.__name__,
            "no": END,
        },
    )
else:
    graph.add_edge(START, nodes.combine_conversation_history.__name__)

graph.add_node(nodes.ask_clarifying_questions.__name__, nodes.ask_clarifying_questions)
graph.add_node(nodes.refine_query.__name__, nodes.refine_query)
graph.add_node(nodes.split_path_decider_1.__name__, nodes.split_path_decider_1)
graph.add_node(nodes.split_path_decider_2.__name__, nodes.split_path_decider_2)

graph.add_conditional_edges(
    nodes.combine_conversation_history.__name__,
    edges.route_initial_query,
    {
        "direct": nodes.general_llm.__name__,
        "rag": nodes.split_path_decider_1.__name__,
    },
)

graph.add_conditional_edges(
    nodes.split_path_decider_1.__name__,
    edges.decide_path,
    {
        "ask_questions": nodes.ask_clarifying_questions.__name__,
        "rag": "standalone_rag",
        "web": "web_rag",
        "direct": nodes.general_llm.__name__,
    },
)

graph.add_conditional_edges(
    nodes.ask_clarifying_questions.__name__,
    edges.refine_query_or_not,
    {
        "no": nodes.split_path_decider_2.__name__,
        "yes": nodes.refine_query.__name__,
    },
)
graph.add_edge(nodes.refine_query.__name__, nodes.ask_clarifying_questions.__name__)
graph.add_conditional_edges(
    nodes.split_path_decider_2.__name__,
    edges.decide_path_post_clarification,
    {
        "rag": "standalone_rag",
        "decomposed_rag": nodes.identify_missing_reports.__name__,
        "analysis": "kpi_rag",
        "persona": "persona_rag",
    },
)

if WORKFLOW_SETTINGS["follow_up_questions"]:
    graph.add_node(nodes.ask_follow_up_questions.__name__, nodes.ask_follow_up_questions)
    graph.add_edge(nodes.ask_follow_up_questions.__name__, END)
    rag_end_node = nodes.ask_follow_up_questions.__name__
else:
    rag_end_node = END
    
graph.add_edge("web_rag","web_post")
graph.add_edge("standalone_rag","standalone_post")
graph.add_edge(nodes.identify_missing_reports.__name__,nodes.download_missing_reports.__name__)
graph.add_edge(nodes.download_missing_reports.__name__, "decomposed_rag")

graph.add_edge(nodes.general_llm.__name__, rag_end_node)
graph.add_edge("standalone_post", rag_end_node)
graph.add_edge("web_post", rag_end_node)
graph.add_edge("decomposed_rag", rag_end_node)
graph.add_edge("kpi_rag", rag_end_node)
graph.add_edge("persona_rag", rag_end_node)

# fmt: on

memory = MemorySaver()
e2e = graph.compile(
    checkpointer=memory,
    interrupt_before=[
        nodes.refine_query.__name__,
        nodes.split_path_decider_2.__name__,
        # nodes.identify_missing_reports.__name__,
        nodes.download_missing_reports.__name__],
)
