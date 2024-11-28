from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

import config
import state
from workflows.rag_e2e import rag_e2e

# Cannot put it in nodes.__init__ because of circular imports
from nodes import persona as persona_nodes
from edges import persona as persona_edges

def supervisor_should_continue(state: state.OverallState):
    last_response = state.get("last_supervisor_decision",None)
    if not last_response:
        return persona_nodes.supervisor_node.__name__
    return "agent_with_persona"
    

def persona_should_continue(state: state.PersonaState):
    last_question = state["persona_generated_questions"][-1]
    if last_question is not None:
        return "rag_tool"
    return persona_nodes.combine_persona_generated_answers.__name__


def rag_tool_node(state: state.PersonaState):
    res = rag_e2e.invoke({"question": state["persona_generated_questions"][-1]})
    return {"persona_generated_answers": [res["answer"]]}

## Persona with RAG Tool
# fmt: off
persona_agent_graph = StateGraph(state.PersonaState)
persona_agent_graph.add_node("agent", persona_nodes.generate_question_using_persona)
persona_agent_graph.add_node(persona_nodes.combine_persona_generated_answers.__name__, persona_nodes.combine_persona_generated_answers)
persona_agent_graph.add_node("rag_tool", rag_tool_node)

persona_agent_graph.add_edge(START, "agent")
persona_agent_graph.add_conditional_edges("agent", persona_should_continue, ["rag_tool", persona_nodes.combine_persona_generated_answers.__name__])
persona_agent_graph.add_edge("rag_tool", "agent")
persona_agent_graph.add_edge(persona_nodes.combine_persona_generated_answers.__name__, END)

persona_agent = persona_agent_graph.compile()
# fmt: on

graph = StateGraph(state.OverallState)

if config.WORKFLOW_SETTINGS["persona_config"] == config.PersonaConfig.PARALLEL:
    # fmt: off
    graph.add_node(persona_nodes.create_persona.__name__, persona_nodes.create_persona)
    graph.add_node(persona_nodes.add_generalist.__name__, persona_nodes.add_generalist)
    graph.add_node(persona_nodes.create_persona_specific_questions.__name__, persona_nodes.create_persona_specific_questions)
    graph.add_node("agent_with_persona", persona_agent)
    graph.add_node(persona_nodes.combine_persona_specific_answers.__name__, persona_nodes.combine_persona_specific_answers)
    

    graph.add_edge(START, persona_nodes.create_persona.__name__)
    graph.add_edge(persona_nodes.create_persona.__name__,persona_nodes.add_generalist.__name__)
    graph.add_edge(persona_nodes.add_generalist.__name__,persona_nodes.create_persona_specific_questions.__name__)
    graph.add_edge(persona_nodes.create_persona_specific_questions.__name__, END)
    graph.add_conditional_edges(persona_nodes.create_persona_specific_questions.__name__, persona_edges.send_personas_and_questions, ["agent_with_persona"])
    graph.add_edge("agent_with_persona", persona_nodes.combine_persona_specific_answers.__name__)
    # fmt: on

elif config.WORKFLOW_SETTINGS["persona_config"] == config.PersonaConfig.SERIES:
    # fmt: off
    graph.add_node(persona_nodes.create_persona.__name__, persona_nodes.create_persona)
    # graph.add_node(persona_nodes.add_generalist.__name__, persona_nodes.add_generalist)
    graph.add_node(persona_nodes.init_supervisor.__name__, persona_nodes.init_supervisor)
    graph.add_node(persona_nodes.supervisor_node.__name__, persona_nodes.supervisor_node)    
    graph.add_node("agent_with_persona", persona_agent)
    graph.add_node(persona_nodes.supervisor_node.__name__, persona_nodes.supervisor_node)
    graph.add_node(persona_nodes.combine_persona_specific_answers.__name__, persona_nodes.combine_persona_specific_answers)## currently reusing this

    graph.add_edge(START, persona_nodes.create_persona.__name__)
    # graph.add_edge(persona_nodes.create_persona.__name__,persona_nodes.add_generalist.__name__)
    # graph.add_edge(persona_nodes.add_generalist.__name__,persona_nodes.init_supervisor.__name__)
    graph.add_edge(persona_nodes.create_persona.__name__,persona_nodes.supervisor_node.__name__)
    graph.add_conditional_edges(persona_nodes.supervisor_node.__name__, supervisor_should_continue, {"agent_with_persona":"agent_with_persona", persona_nodes.supervisor_node.__name__:persona_nodes.supervisor_node.__name__})
    graph.add_edge("agent_with_persona",persona_nodes.supervisor_node.__name__)
    graph.add_edge(persona_nodes.combine_persona_specific_answers.__name__,END)
    # fmt: on
else:
    raise NotImplementedError("This persona config is not implemented.")

memory = MemorySaver()
persona_workflow = graph.compile(checkpointer=memory)
