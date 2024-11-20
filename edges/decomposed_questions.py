from langgraph.types import Send
from langgraph.graph import END
from utils import log_message

import state,nodes


def send_decomposed_questions(state: state.OverallState):
    """
    Sends the decomposed questions to the next RAG graphs by fanning out the
    questions so that they run in parallel.
    """
    log_message("---SEND DECOMPOSED QUESTIONS---")

    questions = state["decomposed_questions"]
    return [Send("rag", {"question": question}) for question in questions]


def send_decomposed_question_groups(state: state.OverallState):
    """
    Sends the decomposed question groups to the next RAG graphs by fanning out the
    questions so that they run in parallel.
    """
    log_message("---SEND DECOMPOSED QUESTION GROUPS---")

    question_groups = state["decomposed_question_groups"]
    return [Send("rag", {"question_group": group}) for group in question_groups]


def send_decomposed_question_groups_with_serial_hack(state: state.OverallState):
    """
    Sends the decomposed question groups to the next RAG graphs by fanning out the
    questions so that they run in parallel.
    """
    log_message("---RUNNING RAG AGENT ON ALL QUERIES IN PARALLEL---")

    question_groups = state["decomposed_question_groups"]
    return [Send("rag1", {"question_group": [group]}) for group in question_groups]

def critic_check(state: state.OverallState):
    """
    After the decomposed check, 
    """
    log_message("---RUNNING RAG AGENT ON ALL QUERIES IN PARALLEL---")

    critic_suggestions=state['critic_suggestion']
    critic_count=state['critic_counter']
    question_groups = state["decomposed_question_groups"]

    if(critic_suggestions.strip()=='No changes.' or critic_count==3):
        #return [Send("rag1", {"question_group": [group]}) for group in question_groups]
        return END
    else:
        return nodes.decompose_question_v4.__name__

    
    



# TODO - Delete this function
def send_further_decompose(state: state.QuestionDecomposer):
    """
    Sends the decomposition back into the decomposition
    """
    subquestions=state['subquestions']
    if(state['decompose_further']):
        return [Send('decompose_question_v3',{"question":question, "collection":state['collection'], "counter":state['counter']}) for question in subquestions]

    else:
        return nodes.answer_v3.__name__
    
    

