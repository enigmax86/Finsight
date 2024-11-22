import state, nodes
from utils import log_message


def agent_discussion(state: state.OverallState):
    log_message("---DISCUSSION BETWEEN AGENTS---")
    if state['analyst'] == "None" or state["num_discussion"] >= 7:    
        return nodes.combine_discussion.__name__
    else:
        return nodes.agent_node.__name__