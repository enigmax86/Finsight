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
        description="Suggest specific clarifying questions to ask the user to refine the query before retrieval.",
    )

class AnalysisQuestion(BaseModel):
    analysis_question: Optional[str] = Field(
        default=None,
        description="Suggest specific analysis to be done for answering the query and ask/confirm with the user",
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
        "What have been the key drivers of revenue growth for Microsoft during 2021?"

        Generated Clarifying Questions:
        1. Are you looking for qualitative factors, quantitative data, or both regarding the drivers of revenue growth?
        2. Should external factors (e.g., economic trends, competitive landscape) be included in identifying growth drivers?

    3. User Query:
        "How did capital expenditures in 2022 of Google and Apple compare to their depreciation expense?"

        Generated Clarifying Questions:
        1. Would you like the comparison to be made as a percentage of revenue or absolute values?
        2. Are you asking for capital expenditures related to specific business units or the company as a whole?

    4. User Query:
        "Did Google report any change in its net income in 2023 as compared to 2022?"

        Generated Clarifying Questions:
        1. Are you looking for a percentage change or the absolute dollar difference?

    Now, given the following user query, generate clarifying questions as needed:"""

clarify_prompt = ChatPromptTemplate.from_messages(
    [("system", _system_prompt_for_clarify), ("human", "User query: {query}")]
)
clarifying_question_generator = clarify_prompt | llm.with_structured_output(
    ClarifyingQuestion
)


_system_prompt_for_analysis = """You are a query evaluator tasked with deciding whether the query requires some financial analysis to be performed or not.\n
    If the query does not need any such analysis/review and can be directly answered from retrieval without reasoning, respond with exactly "No Analysis Required".\n
    Otherwise, if answering the query REQUIRES any type of Financial Analysis to be done, then ask an analysis question suggesting some types of Financial analysis that should be done to answer query and ask user which among them he wants to be performed.\n
    Some types of Financial Analysis that can be performed are:
        ## 1. Financial Statement Review
        ## 2. Financial Ratios Review
        ## 3. Key Performance Indicators (KPIs)
        ## 4. Valuation and Risk Analysis
        ## 5. Miscellaneous (e.g., SWOT Analysis, Scenario Analysis)
        ## 6. Benchmarking and Trend Analysis
        ## 7. Financial Planning and Forecasting
    
    You can obviously suggest other financial analysis as well based on the query asked by the user.\n

    Here is an example:
    1. User Query:
        "What was the R&D expenditure of XYZ as compared to PQR in 2021?"

        Generated Analysis question:
        "No Analysis Required"

    2. User Query:
        "Compare R&D expenditure of XYZ with PQR and how does it affect the growth of both the companies?"
    
        Generated Analysis question (example):
        "The query requires financial analysis. would you like to proceed with ABC Analysis, BCD Review, CDE Analysis?"
    
Now, given the following user query, generate an analysis question as needed:"""

analysis_prompt = ChatPromptTemplate.from_messages(
    [("system", _system_prompt_for_analysis), ("human", "User query: {query}")]
)
analysis_question_generator = analysis_prompt | llm.with_structured_output(
    AnalysisQuestion
)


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
    return {"clarifying_questions": clarifying_output.clarifying_questions}

def ask_analysis_question(state: state.OverallState):
    log_message("---GENERATING ANALYSIS QUESTION FOR THE USER QUERY---")
    query = state["question"]
    analysis_output = analysis_question_generator.invoke({"query": query})
    return {"analysis_question": analysis_output.analysis_question}



