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