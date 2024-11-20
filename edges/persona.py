import state, nodes
from utils import log_message
from langgraph.types import Send


def agent_discussion(state: state.OverallState):
    log_message("---DISCUSSION BETWEEN AGENTS---")

    agents = state["analysts"]
    return [Send(nodes.agent_node.__name__, {"analyst": agent, "messages": state['messages'], "question": state["question"]}) for agent in agents]