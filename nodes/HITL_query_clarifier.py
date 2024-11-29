from typing import List, Optional, Dict
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate

import state
from llm import llm
from utils import log_message

from .KPIs import possible_KPIs

KPIs = "\n".join([f"\t{n+1}. {k}" for n, k in enumerate(possible_KPIs.keys())])

class ClarifyingQuestion(BaseModel):
    """Generates clarifying questions based on the initial user query to help guide retrieval more effectively."""

    clarifying_questions: Optional[List[str]] = Field(
        default=None,
        description="Suggest specific clarifying questions to ask the user to refine the query before retrieval.",
    )

class ClarifyingMCQ(BaseModel):
    """Generates clarifying MCQ based on the initial user query to help guide retrieval more effectively."""
    clarifying_mcq: Optional[List[Dict[str, str | List[str]]]] = Field(
        default=[],
        description="Suggest specific clarifying multiple correct answer type questions with options to ask the user to refine the query before retrieval.",
    )


# System prompt for generating clarifying questions based on the initial query
_system_prompt_for_clarify = """You are a query evaluator tasked with analyzing user queries related to 10-K reports for financial analysis. Your role is to identify potential ambiguities, incomplete aspects, or areas where additional clarification could improve the quality of information retrieval.  

If the user query is clear and specific, respond with an empty list indicating no clarifying questions.

If the query is ambiguous or lacks necessary detail for effective information retrieval, respond with insightful and relevant clarifying questions, adhering to the following guidelines:  
1. Suggest a **maximum of 1 clarifying question**.  
2. Ensure the questions are **specific, non-redundant, and add value** to the query.  
3. Avoid generic or unnecessary questions that might annoy the user.  

Your goal is to refine the query to ensure precise and actionable information retrieval while maintaining user satisfaction.  

    
    Here are a few examples:

**Example 1:**
**User Query:** *"What were the major risks highlighted in Tesla's 10-K filing?"*  
**Response:** No clarifying questions

---

**Example 2:**
**User Query:** *"Can you provide insights on Apple's revenue trends?"*  
**Response:**  
1. "Would you like the revenue trends to be analyzed for a specific time frame (e.g., year-on-year, quarterly)?"  
2. "Are you interested in segment-wise revenue (e.g., product categories like iPhone, Mac, services)?"  
3. "Do you want a comparison of Apple's revenue trends with its competitors or the industry average?"

---

**Example 3:**
**User Query:** *"How has Amazon's operating margin evolved over time?"*  
**Response:**  
1. "Over what time frame should the analysis focus (e.g., past 3 years, 5 years, or specific fiscal periods)?"  
2. "Would you like the analysis segmented by business unit, such as AWS versus retail operations?"

---

**Example 4:**
**User Query:** *"What is Microsoft's strategy for addressing environmental risks?"*  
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

# System prompt for generating clarifying questions based on the initial query
_system_prompt_for_clarify_mcq = """You are a query evaluator tasked with analyzing user queries related to 10-K reports for financial analysis. Your role is to identify potential ambiguities, incomplete aspects, or areas where additional clarification could improve the quality of information retrieval.  

If the user query is clear and specific, respond with an empty list indicating no clarifying questions.

If the query is ambiguous or lacks necessary detail for effective information retrieval, respond with insightful and relevant clarifying **multiple choice questions**, adhering to the following guidelines:  
1. Suggest a **maximum of 2 clarifying questions**.  
3. Ensure the questions are **specific, non-redundant, and add value** to the query.  
4. Avoid generic or unnecessary questions that might annoy the user. 
5. Also provide whether the question is **SINGLE CORRECT ANSWER (scq)** or **MULTIPLE CORRECT ANSWER (mcq)** type. 

The clarifying questions should be **multiple choice questions along with options** so that user can choose from a set of options provided.

Your goal is to refine the query to ensure precise and actionable information retrieval while maintaining user satisfaction.  

    
    Here are a few examples:

**Example 1:**
**User Query:** *"Can you provide insights on Apple's revenue trends?"*  
**Response:**  
1. *question*: "Are you interested in segment-wise revenue?"
   *options*: 
        1. "Geographical segmentation (e.g., North America, Europe, Asia-Pacific)"
        2. "Product segmentation (e.g., iPhones, Macs, Services)"
        3. "Time-based trends (e.g., Quarterly, Annual)"
    *type*:
        "mcq"
2. *question*: "Do you want a comparison of Apple's revenue trends with its competitors or the industry average?"
   *options*:
        1. "Yes, compare with competitors"
        2. "Yes, compare with the industry average"
        3. "Both comparisons"
        4. "No comparison, just Apple's trends"
    *type*:
        "scq"

---

**Example 2:**
**User Query:** *"Explain the risk factors in latest financial report of Meta."*  
**Response:**  
1. *question*: "Which type of risks are you most interested in?"
   *options*: 
        1. "Financial risks (e.g., revenue volatility)"
        2. "Technological risks (e.g., innovation or data security)"
        3. "Legal and regulatory risks (e.g., antitrust or privacy laws)"
        4. "Market competition risks (e.g., new entrants, competitors)"
    *type*:
        "mcq"
2. *question*: "Do you need the risks analyzed with additional context?"
   *options*: 
        1. "Historical trends of similar risks"
        2. "Comparison with risks faced by other tech companies"
        3. "Mitigation strategies outlined by Meta"
        4. "No additional context, just the risks as presented"
    *type*:
        "scq"
---

**Example 3:**
**User Query:** *"Provide details about Google's financial highlights."*  
**Response:**  
1. *question*: "Should the details focus on revenue, profit margins, expenses, or all key financial metrics?"
   *options*: 
        1. "Revenue"
        2. "Profit margins"
        3. "Expenses"
        4. "All key financial metrics"
    *type*:
        "mcq"
2. *question*: "Are you interested in a comparison with previous years or competitors?"
   *options*: 
        1. "Comparison with previous years"
        2. "Comparison with competitors"
        3. "Both"
        4. "Neither"
    *type*:
        "scq"
---

**Example 4:**
**User Query:** *"Can you summarize the governance practices of Meta Platforms?"*  
**Response:**  
1. *question*: "Would you like the focus to be on board structure, executive compensation, or shareholder rights?"
   *options*: 
        1. "Board structure"
        2. "Executive compensation"
        3. "Shareholder rights"
        4. "All of the above"
    *type*:
        "mcq"
2. *question*: "Should the analysis emphasize recent changes in governance practices or historical trends?"
   *options*: 
        1. "Recent changes"
        2. "Historical trends"
        3. "Both"
    *type*:
        "scq"

---

**Example 5:**
**User Query:** *"Tell me about the competitive positioning of Nvidia."*  
**Response:**  
1. *question*: "Are you interested in competitive positioning in specific segments like GPUs, AI, or data centers?"
   *options*: 
        1. "GPU"
        2. "AI"
        3. "Data centers"
        4. "All segments"
    *type*:
        "mcq"
2. *question*: "Do you want comparisons with particular competitors like AMD or Intel?"
   *options*: 
        1. "AMD"
        2. "Intel"
        3. "Both AMD and Intel"
        4. "No specific competitor"
    *type*:
        "scq"
---

**Example 6:**
**User Query:** *"What are Tesla's main risks in their 10-K report?"*  
**Response:**  
1. *question*: "Are you looking for specific categories of risks mentioned in the report?"
   *options*: 
        1. "Financial risks"
        2. "Operational risks"
        3. "Regulatory and legal risks"
    *type*:
        "mcq"
2. *question*: "Do you want an analysis of these risks over time?"
   *options*:
        1. "Yes, include a historical comparison"
        2. "No, focus on the current report only"
    *type*:
        "scq"
---

**Example 7:**
**User Query:** *"What are the major trends in R&D spending in the tech industry?"*  
**Response:**  
1. *question*: "On what should the trends focus on?"
   *options*: 
        1. "absolute spending"
        2. "R&D as a percentage of revenue"
        3. "both"
    *type*:
        "scq"
---

**Example 8:**
**User Query:** *"What were the major risks highlighted in Tesla's 10-K filing?"*  
**Response:** No clarifying questions

---

    Now, given the following user query, generate clarifying questions as needed:"""

clarify_prompt = ChatPromptTemplate.from_messages(
    [("system", _system_prompt_for_clarify), ("human", "User query: {query}")]
)
clarifying_question_generator = clarify_prompt | llm.with_structured_output(
    ClarifyingQuestion
)

clarify_prompt_mcq = ChatPromptTemplate.from_messages(
    [("system", _system_prompt_for_clarify_mcq), ("human", "User query: {query}\nNote that these questions have already been answered by the User: {questions}")]
)
clarifying_question_generator_mcq = clarify_prompt_mcq | llm.with_structured_output(
    ClarifyingMCQ
)

class AnalysisSuggestion(BaseModel):
    analysis_suggestions: Optional[List[str]] = Field(
        default=None,
        description="Suggest specific types of analysis to be done for answering the query and ask/confirm with the user",
    )

_system_prompt_for_analysis_suggestion = f"""You are a query evaluator tasked with deciding whether the query requires some financial analysis to be performed or not.
The types of Financial Analysis that can be performed are:
{KPIs}

If the query does not need any such analysis and can be directly answered from retrieval without reasoning, respond with an **EMPTY** list.
Otherwise, if answering the query REQUIRES any type of Financial Analysis from the above list, then output a **Ordered List** of **Financial Analysis in Order of Relevance** from the **most relevant analysis to least relevant** that can be performed on the query.
Note that the number of elements of this list should be *16* and sorted such that *Most important Analysis* types are in the beginning.

    Here are a few examples:

---

**Example 1:**
**User Query:** *"What was the R&D expenditure of Google in 2021?"*  
**Response:**  
    No Financial Analysis Needed

---

**Example 2:**
**User Query:** *"How has Tesla's debt strategy evolved over the past five years, and what impact does it have on the company's solvency and future growth?"*  
**Response:**  
    1. "Debt Management Analysis"
    2. "Solvency Analysis"
    3. "Trend Analysis"
    4. "Scenario Analysis"
    5. "Liquidity Analysis"
    6. "Capital Structure Analysis"
    7. "Risk Analysis"
    8. "Valuation Analysis"
    9. "Profitability Analysis"
    10. "Balance Sheet Reviews"
    11. "Income Statement Reviews"
    12. "Cashflow Analysis"
    13. "SWOT Analysis"
    14. "Break Even Analysis"
    15. "Efficiency Analysis"
    16. "Customer Lifetime Value Analysis"

---

**Example 4:**
**User Query:** *"What are Amazon's key drivers of profitability, and how do operating expenses contribute to or detract from its growth?"*  
**Response:**  
    1. "Profitability Analysis"
    2. "Income Statement Reviews"
    3. "Efficiency Analysis"
    4. "Trend Analysis"
    5. "SWOT Analysis"
    6. "Risk Analysis"
    7. "Valuation Analysis"
    8. "Working Capital Analysis"
    9. "Cashflow Analysis"
    10. "Scenario Analysis"
    11. "Liquidity Analysis"
    12. "Balance Sheet Reviews"
    13. "Capital Structure Analysis"
    14. "Customer Lifetime Value Analysis"
    15. "Debt Management Analysis"
    16. "Break Even Analysis"

---

**Example 5:**
**User Query:** *"How has Microsoft's working capital management supported its operational growth and market expansion?"*  
**Response:**  
    1. "Working Capital Analysis"
    2. "Balance Sheet Reviews"
    3. "Liquidity Analysis"
    4. "Efficiency Analysis"
    5. "Trend Analysis"
    6. "Cashflow Analysis"
    7. "Profitability Analysis"
    8. "Scenario Analysis"
    9. "SWOT Analysis"
    10. "Risk Analysis"
    11. "Valuation Analysis"
    12. "Income Statement Reviews"
    13. "Capital Structure Analysis"
    14. "Break Even Analysis"
    15. "Debt Management Analysis"
    16. "Customer Lifetime Value Analysis"

---

**Example 6:**
**User Query:** *"What is average net income of Google over past 3 years?"*  
**Response:**  
    No Financial Analysis Needed

---

**Example 7:**
**User Query:** *"How does Apple's capital structure balance equity and debt, and how does it influence shareholder returns?"*  
**Response:**  
    1. "Capital Structure Analysis"
    2. "Valuation Analysis"
    3. "Debt Management Analysis"
    4. "Profitability Analysis"
    5. "Solvency Analysis"
    6. "Scenario Analysis"
    7. "Trend Analysis"
    8. "Risk Analysis"
    9. "Balance Sheet Reviews"
    10. "Liquidity Analysis"
    11. "SWOT Analysis"
    12. "Cashflow Analysis"
    13. "Efficiency Analysis"
    14. "Income Statement Reviews"
    15. "Working Capital Analysis"
    16. "Break Even Analysis"
---

Now, given the following user query, generate list of types of financial analysis required:"""

analysis_suggestion_prompt = ChatPromptTemplate.from_messages(
    [("system", _system_prompt_for_analysis_suggestion), ("human", "User query: {query}")]
)
analysis_suggestion_generator = analysis_suggestion_prompt | llm.with_structured_output(
    AnalysisSuggestion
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
    clarifying_output = clarifying_question_generator.invoke({"query": query}).clarifying_questions
    clarifying_mcq = clarifying_question_generator_mcq.invoke({"query": query, "questions": clarifying_output}).clarifying_mcq
    if clarifying_mcq is not None:
        clarifying_output += clarifying_mcq
    analysis_suggestions = None
    
    ## modify this
    analysis_required: bool = state.get("fast_vs_slow",None) == "slow" or state.get("path_decided",None)=="analysis"
    
    if analysis_required:
        analysis_suggestions = analysis_suggestion_generator.invoke({'query': query}).analysis_suggestions
    return {"clarifying_questions": clarifying_output, "analysis_suggestions": analysis_suggestions}


class AnalysisQuestion(BaseModel):
    analysis_question: Optional[str] = Field(
        default=None,
        description="Suggest specific analysis to be done for answering the query and ask/confirm with the user",
    )


_system_prompt_for_analysis = f"""You are a query evaluator tasked with deciding whether the query requires some financial analysis to be performed or not.
If the query does not need any such analysis/review and can be directly answered from retrieval without reasoning, respond with exactly "No Analysis Required".
Otherwise, if answering the query REQUIRES any type of Financial Analysis to be done, then ask an analysis question suggesting some types of Financial analysis that should be done to answer query and ask user which among them he wants to be performed.
Types of Financial Analysis that can be performed are:
{KPIs}

You can also suggest other financial analysis as well based on the query asked by the user.

Here is an example:
1. Input: "What was the R&D expenditure of XYZ as compared to PQR in 2021?"
   Output: None

2. Input: "Compare R&D expenditure of XYZ with PQR and how does it affect the growth of both the companies?"
   Output: "The query requires financial analysis. would you like to proceed with ABC analysis, BCD review, CDE analysis?"

Now, given the following user query, generate an analysis question as needed:"""

analysis_prompt = ChatPromptTemplate.from_messages(
    [("system", _system_prompt_for_analysis), ("human", "User query: {query}")]
)
analysis_question_generator = analysis_prompt | llm.with_structured_output(
    AnalysisQuestion
)


def ask_analysis_question(state: state.OverallState):
    log_message("---GENERATING ANALYSIS QUESTION FOR THE USER QUERY---")
    query = state["question"]
    analysis_output = analysis_question_generator.invoke({"query": query})
    return {"analysis_question": analysis_output.analysis_question}