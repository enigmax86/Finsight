from langgraph.graph import StateGraph, START, END
from langchain_core.messages import ToolMessage

import state

# Cannot put it in nodes.__init__ because of circular imports
from nodes import persona as persona_nodes
from edges import persona as persona_edges


def should_continue(state: state.PersonaState):
    messages = state["persona_messages"]
    last_message = messages[-1]
    if last_message.tool_calls:
        return "tools"
    return "return_answer"


tools_by_name = {"rag_tool": persona_nodes.rag_tool}


def tool_node(state: state.PersonaState):
    result = []
    for tool_call in state["persona_messages"][-1].tool_calls:
        tool = tools_by_name[tool_call["name"]]
        tool_res = tool.invoke(tool_call["args"])
        result.append(ToolMessage(content=tool_res, tool_call_id=tool_call["id"]))
    return {"persona_messages": result}


# fmt: off
persona_agent_graph = StateGraph(state.PersonaState)
persona_agent_graph.add_node("agent", persona_nodes.answer_using_persona)
persona_agent_graph.add_node("tools", tool_node)
persona_agent_graph.add_node("return_answer", persona_nodes.get_persona_answer)

persona_agent_graph.add_edge(START, "agent")
persona_agent_graph.add_conditional_edges("agent", should_continue, ["tools", "return_answer"])
persona_agent_graph.add_edge("tools", "agent")
persona_agent_graph.add_edge("return_answer", END)

persona_agent = persona_agent_graph.compile()
# fmt: on

graph = StateGraph(state.OverallState)

# fmt: off
graph.add_node(persona_nodes.create_persona.__name__, persona_nodes.create_persona)
graph.add_node(persona_nodes.create_persona_specific_questions.__name__, persona_nodes.create_persona_specific_questions)
graph.add_node("agent_with_persona", persona_agent)
graph.add_node(persona_nodes.combine_persona_specific_answers.__name__, persona_nodes.combine_persona_specific_answers)

graph.add_edge(START, persona_nodes.create_persona.__name__)
graph.add_edge(persona_nodes.create_persona.__name__, persona_nodes.create_persona_specific_questions.__name__)
graph.add_edge(persona_nodes.create_persona_specific_questions.__name__, END)
graph.add_conditional_edges(persona_nodes.create_persona_specific_questions.__name__, persona_edges.send_personas_and_questions, ["agent_with_persona"])
graph.add_edge("agent_with_persona", persona_nodes.combine_persona_specific_answers.__name__)
# fmt: on

persona = graph.compile()
