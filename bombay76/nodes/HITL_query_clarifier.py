from typing import List, Optional
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate

from bombay76 import state
from bombay76.llm import llm


class ClarifyingQuestion(BaseModel):
    """Generates clarifying questions based on the initial user query to help guide retrieval more effectively."""

    clarifying_questions: Optional[List[str]] = Field(
        default=None,
        description="Suggest specific clarifying questions to ask the user to refine the query before retrieval."
    )


# System prompt for generating clarifying questions based on the initial query
_system_prompt_for_clarify = """You are a query evaluator tasked with identifying potential ambiguities or incomplete aspects in the user query.\n
    If the query is clear, respond with no clarifying questions.\n
    If there are ambiguities or if additional context could improve retrieval, suggest specific clarifying questions for the user.\n
    Aim to make the query as clear and specific as possible for effective information retrieval."""
clarify_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", _system_prompt_for_clarify),
        ("human", "User query: {query}")
    ]
)
clarifying_question_generator = clarify_prompt | llm.with_structured_output(ClarifyingQuestion)



def ask_clarifying_questions(state: state.OverallState):
    """
    A Human-in-the-Loop function that:
    1. Generates clarifying questions based on the user's initial query.
    2. Interacts with the user to collect responses to these questions.
    3. Uses an LLM to combine the original query, clarifying questions, and user responses into a refined final query.
    """
    print("---GENERATING CLARIFYING QUESTIONS BASED ON USER QUERY---")
    query = state["question"]
    clarifying_output = clarifying_question_generator.invoke({"query": query})
    return {"clarifying_questions":clarifying_output.clarifying_questions}


