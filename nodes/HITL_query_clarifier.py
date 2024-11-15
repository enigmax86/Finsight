from typing import List, Optional
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from utils import log_message

import state
from llm import llm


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
    Aim to make the query as clear and specific as possible for effective information retrieval.\n
    
    Here are a few examples:

    1. User Query:
        "What are the primary risks each company has highlighted in recent years, and how have they addressed them?"

        Generated Clarifying Questions:
        1. Which specific company or companies should the analysis focus on?
        2. For which year or time period are you comparing the revenues?
        3. Is there a particular type of risk you're interested in, such as regulatory, operational, or market-related risks?

    2. User Query:
        "What have been the key drivers of revenue growth for Google over recent years?"

        Generated Clarifying Questions:
        1. What time frame do you want to consider for the revenue growth analysis?
        2. Are you looking for qualitative factors, quantitative data, or both regarding the drivers of revenue growth?
        3. Should external factors (e.g., economic trends, competitive landscape) be included in identifying growth drivers?

    3. User Query:
        "How did capital expenditures in 2022 of Google and Apple compare to their depreciation expense?"

        Generated Clarifying Questions:
        1. Would you like the comparison to be made as a percentage of revenue or absolute values?
        2. Are you asking for capital expenditures related to specific business units or the company as a whole?
        3. Should I factor in any non-recurring or one-time capital expenditures that may skew the numbers?

    4. User Query:
        "Did Google report any change in its net income in 2023 compared to 2022?"

        Generated Clarifying Questions:
        1. Should I include gains or losses from investments in the net income comparison?
        2. Would you like to see net income for the entire company or just from specific business segments?
        3. Are you looking for a percentage change or the absolute dollar difference?

    Now, given the following user query, generate clarifying questions as needed:"""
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
    log_message("---GENERATING CLARIFYING QUESTIONS BASED ON USER QUERY---")
    query = state["question"]
    clarifying_output = clarifying_question_generator.invoke({"query": query})
    return {"clarifying_questions":clarifying_output.clarifying_questions}


