import state, nodes
from config import DOCS_RELEVANCE_THRESHOLD
from utils import log_message

def assess_metadata_filter(state: state.InternalRAGState):
    """
    Determines whether to generate an answer, or re-generate a question.
    """
    question_group_id=state.get("question_group_id",1)

    documents = state["documents"] 
    if len(documents) == 0 and state['metadata_retries'] <= 3: 
        return nodes.rewrite_with_hyde.__name__
    
    elif len(documents) == 0 and state['metadata_retries'] > 3 : 
        return nodes.search_web.__name__
    
    else :
        return nodes.grade_documents.__name__
