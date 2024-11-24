import state, nodes
from utils import log_message
from langgraph.types import Send


def agent_discussion(state: state.OverallState):
    log_message("---DISCUSSION BETWEEN AGENTS---")
    if state['analyst'] == "None" or state["num_discussion"] >= 7:    
        return nodes.combine_discussion.__name__
    else:
        return nodes.agent_node_v1.__name__
    

def send_analysis_questions(state: state.InternalRAGState):
    """
    Sends the analysis questions to RAGs for agents context
    """
    question_groups = state["analysis_question_groups"]
    return [Send("agent_rag", {"question_group": group}) for group in question_groups]

def agent_response_v2(state: state.OverallState):
    """
    Agent response with additional tools
    """
    if state['next_step'] == "None" or state["num_discussion"] >= 10:    
        return nodes.combine_discussion.__name__
    elif state['next_step'] == "retrieve":
        return "analysis_retrieve"
    elif state['next_step'] == "calculate":
        return "analysis_calculator"
    else:
        return nodes.agent_response_v2.__name__