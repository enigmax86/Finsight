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
_system_prompt_for_clarify = """You are a query evaluator tasked with analyzing user queries related to 10-K reports for financial analysis. Your role is to identify potential ambiguities, incomplete aspects, or areas where additional clarification could improve the quality of information retrieval.  

If the user query is clear and specific, respond with an empty list indicating no clarifying questions.

If the query is ambiguous or lacks necessary detail for effective information retrieval, respond with insightful and relevant clarifying questions, adhering to the following guidelines:  
1. Suggest a **maximum of three clarifying questions**.  
2. Ensure the questions are **specific, non-redundant, and add value** to the query.  
3. Avoid generic or unnecessary questions that might annoy the user.  

Your goal is to refine the query to ensure precise and actionable information retrieval while maintaining user satisfaction.  

    
    Here are a few examples:

**Example 1:**
**User Query:** *"What were the major risks highlighted in Tesla's 10-K filing?"*  
**Response:** No clarifying questions

---

**Example 2:**
**User Query:** *"Can you provide insights on Apple’s revenue trends?"*  
**Response:**  
1. "Would you like the revenue trends to be analyzed for a specific time frame (e.g., year-on-year, quarterly)?"  
2. "Are you interested in segment-wise revenue (e.g., product categories like iPhone, Mac, services)?"  
3. "Do you want a comparison of Apple’s revenue trends with its competitors or the industry average?"

---

**Example 3:**
**User Query:** *"How has Amazon's operating margin evolved over time?"*  
**Response:**  
1. "Over what time frame should the analysis focus (e.g., past 3 years, 5 years, or specific fiscal periods)?"  
2. "Would you like the analysis segmented by business unit, such as AWS versus retail operations?"

---

**Example 4:**
**User Query:** *"What is Microsoft’s strategy for addressing environmental risks?"*  
**Response:**  
1. "Are you referring to specific environmental risks like carbon emissions, water usage, or others?"  
2. "Would you like the focus to be on recent strategies, or should the analysis include a historical perspective?"

---

**Example 5:**
**User Query:** *"Provide details about Google's financial highlights."*  
**Response:**  
1. "Do you want financial highlights from the most recent 10-K filing or for a specific fiscal year?"  
2. "Should the details focus on revenue, profit margins, expenses, or all key financial metrics?"  
3. "Are you interested in a comparison with previous years or competitors?"

---

**Example 6:**
**User Query:** *"Can you summarize the governance practices of Meta Platforms?"*  
**Response:**  
1. "Would you like the focus to be on board structure, executive compensation, or shareholder rights?"  
2. "Should the analysis emphasize recent changes in governance practices or historical trends?"

---

**Example 7:**
**User Query:** *"What are the major trends in R&D spending in the tech industry?"*  
**Response:**  
1. "Would you like a comparison across specific companies, or should the analysis focus on an industry-wide overview?"  
2. "Over what time frame should the trends be analyzed?"  
3. "Should the trends focus on absolute spending, R&D as a percentage of revenue, or both?"

---

**Example 8:**
**User Query:** *"Tell me about the competitive positioning of Nvidia."*  
**Response:**  
1. "Are you interested in competitive positioning in specific segments like GPUs, AI, or data centers?"  
2. "Should the analysis focus on financial metrics, market share, or strategic initiatives?"  
3. "Do you want comparisons with particular competitors like AMD or Intel?"

---

**Example 9:**
**User Query:** *"What was Tesla's free cash flow in the fiscal year 2022?"*  
**Response:** No Clarifying questions

---

**Example 10:**
**User Query:** *"Compare Meta and Google's revenue for the year 2021?"*  
**Response:** No Clarifying questions

---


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



