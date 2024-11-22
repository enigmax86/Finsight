from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from utils import log_message
from pydantic import BaseModel, Field

import state
from llm import llm

class Hyde_doc(BaseModel):
    """Generate Hypothetical Answer to the query"""

    Hyde_ans: str = Field(
        description="Generate a Hypothetical answer."
    )


# System prompt for the question rewriter
_system_prompt = """You are a question re-writer that converts an input question to a better version that is optimized for vectorstore retrieval. Look at the input and try to reason about the underlying semantic intent / meaning."""
re_write_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", _system_prompt),
        (
            "human",
            "Here is the initial question: \n\n {question} \n Formulate an improved question.",
        ),
    ]
)
question_rewriter = re_write_prompt | llm | StrOutputParser()

# System prompt for the HyDE-based rewriter
_hyde_system_prompt = """You are an assistant that generates a hypothetical document based on the provided question. This hypothetical document should help clarify the semantic intent and underlying meaning of the question, allowing for a more optimized query formulation. Generate a detailed hypothetical document and then rephrase the question to better match this document."""
hyde_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", _hyde_system_prompt),
        (
            "human",
            "Here is the initial question: \n\n {question} \n Generate a hypothetical document and then improve the question based on it.",
        ),
    ]
)
hyde_rewriter = hyde_prompt | llm.with_structured_output(Hyde_doc)

def rewrite_question(state: state.InternalRAGState):
    """
    Transform the query to produce a better question.

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): Updates question key with a re-phrased question
    """
    question_group_id = state["question_group_id"]

    log_message("---TRANSFORM QUERY---", f"question_group{question_group_id}")
    question = state["question"]
    documents = state["documents"]
    loop_step = state.get("loop_step", 0)

    # Re-write question
    better_question = question_rewriter.invoke({"question": question})
    return {
        "documents": documents,
        "question": better_question,
        "loop_step": loop_step + 1,
    }


def rewrite_with_hyde(state: state.InternalRAGState):
    """
    Rewrites the query using a hypothetical document (HyDE).

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): Updates question key with a re-phrased question based on HyDE
    """
    question_group_id = state["question_group_id"]
    question_group_id = state["question_group_id"]

    log_message("------TRANSFORMING QUERY USING HyDE AND REWRITING------", f"question_group{question_group_id}")
    question = state["question"]
    documents = state["documents"]
    loop_step = state.get("loop_step", 0)
    
    # Generate hypothetical document and re-write question based on it
    hyde_better_question=hyde_rewriter.invoke({"question": question})
    # hyde_better_question = Hyde.Hyde_ans.replace("\n", " ")
    # cleaned_text = text.replace("\n", " ")
    rewriting_question = question_rewriter.invoke({"question": question})

    not_list=['*','+','-','<', '>', ]
    not_with_black_s_list=['(',')',':','[',']','^','`','{','}']
    better_question = hyde_better_question + "\n" + rewriting_question
    better_question = ''.join([f'\\{char}' if char in not_list else char for char in better_question])
    better_question = ''.join(['~' if char in not_with_black_s_list else char for char in better_question])
    print('<<<<'+better_question + '>>>>>>')
    return {"documents": documents, "question": better_question, "loop_step": loop_step + 1}

