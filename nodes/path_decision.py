from typing import List, Optional
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from utils import log_message

import state
from llm import llm


class PathDecider(BaseModel):
    path_decided: Optional[str] = Field(
        default=None,
        description="Decides whether the query is a web query, financial query, or a general question.",
    )


_system_prompt_for_path_decider = """
You are a path decider tasked with identifying the type of query and deciding the appropriate path for it. Analyse the queries carefully. Your responsibilities are as follows:

1. **Query Type Identification**:
    - **Query Requiring Analysis**: Queries that require analysis and further processing.
    - **Web Query**: Queries related to general information, news, or facts.
    - **Simple Financial Query**: Queries related to financial data, stock prices, or investment advice which you feel can be answered with low intelligence and would not require further clarification or context.
    - **Complex Financial Query**: Queries related to financial data, stock prices, or investment advice which you feel are multi-hop and require information from multiple sources and need further clarification or context.
    - **General Question**: Queries that don't fall into the above categories and can be answered by inherent knowledge or general reasoning or statements like salutations, greetings, etc.
    
2. **Path Selection**:
    - **Query Requiring Analysis**: Send the prompt further to the analysis module for detailed analysis.
    - **Web Query**: Send the query to the web search module for information retrieval.
    - **Simple Financial Query**: Send the query to the naive RAG module for answering.
    - **Complex Financial Query**: Send the query to the complete RAG module for answering.
    - **General Question**: Proceed with the question-answering module for detailed responses.
    
3. **Output Specification**:
    - If the query requires analysis, output "analysis".
    - If the query is a web query, output "web".
    - If it is a simple financial query, output "simple_financial".
    - If it is a complex financial query, output "complex_financial".
    - If it is a general question, output "general".
    
    
Few examples of queries are:

1. "What is the GDP of India?"
    - **Query Type**: Web Query
    - **Path**: Web Search Module
    - **Output**: "web"
    
2. "What is the stock price of Apple?"
    - **Query Type**: Simple Financial Query
    - **Path**: Naive RAG Module
    - **Output**: "simple_financial"
    
3. "What is the impact of COVID-19 on the economy?"
    - **Query Type**: Web Query
    - **Path**: Web Search Module
    - **Output**: "web"
    
4. "What is the best investment option for me?"
    - **Query Type**: Analysis Required
    - **Path**: Analysis Module
    - **Output**: "analysis"
    
5. "Hello! How are you?"
    - **Query Type**: General Question
    - **Path**: Question-Answering Module
    - **Output**: "general"

6. "What is the stock price of Apple and Microsoft?"
    - **Query Type**: Complex Financial Query
    - **Path**: Complete RAG Module
    - **Output**: "complex_financial"
    
7. "Compare the stocks of Apple and Google over the last 5 years."
    - **Query Type**: Complex Financial Query
    - **Path**: Complete RAG Module
    - **Output**: "complex_financial"
    
8. "Analyse the stocks of Apple and Google over the last 5 years."
    - **Query Type**: Analysis Required
    - **Path**: Analysis Module
    - **Output**: "analysis"
"""

path_decider_prompt = ChatPromptTemplate.from_messages(
    [("system", _system_prompt_for_path_decider), ("human", "User query: {query}")]
)

query_path_decider = path_decider_prompt | llm.with_structured_output(PathDecider)


def path_decider(state: state.OverallState):
    log_message("---DECIDING THE PATH FOR THE QUERY---")
    query = state["question"]
    path_decider_output = query_path_decider.invoke({"query": query})
    return {
        "path_decided": path_decider_output.path_decided,
    }
