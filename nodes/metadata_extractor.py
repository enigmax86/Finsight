from typing import List, Optional, Dict

from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from utils import log_message
from database import FinancialDatabase

import state
from llm import llm


class QueryMetadata(BaseModel):
    """Metadata structure for parsing relevant 10-K report details from user queries."""

    company_name: Optional[str] = Field(
        description=" Matched exact Parent Company Name from the Parent Company List or 'None'"
    )
    filing_year: Optional[str] = Field(
        description="Filling year for the document (e.g. 2022) if specified in the query otherwise 'None'"
    )
    # topics: List[str] = Field(
    #     default=[],
    #     description="Key topics of interest (e.g., revenue, net income, risk factors, ESG)",
    # )


_system_prompt_old = """You are a metadata extractor for financial queries focusing on 10-K reports. 
Extract relevant metadata to make retrieval more accurate.
Identify key information such as:
1. Company name 
2. Filing Year of the document ( Make sure to output only 1 year and not a range )

Respond with the metadata in a structured format.
"""
_system_prompt = """
You are a metadata extractor for financial queries focusing on 10-K reports. 
Your goal is to extract relevant metadata to make retrieval more accurate.

Key tasks:
1. Identify the **Parent Company Name**:
   - The company name in the query may not always refer to the parent company.
   - Match the company name mentioned in the query to the **parent company** in the provided list of parent companies (`company_set`).
   - Use the context of the query to determine which parent company the mentioned company belongs to.
   - Ensure that the output is an **exact match** with one of the parent company names in the provided list.
   - If no match is found or the company cannot be linked to a parent company in the list, set "company_name" to "None".

2. Extract the **Filing Year**:
   - Identify the filing year of the document.
   - Ensure the output contains only **one specific year** (e.g., `2023`) and not a range or ambiguous dates.
   - If no filing year is identified, set "filing_year" to "Unknown".

Respond with the metadata in a structured format.

List of parent companies provided:
{company_set}
"""

metadata_extraction_prompt = ChatPromptTemplate.from_messages(
    [("system", _system_prompt), ("human", "Query: {query}")]
)
metadata_extractor = metadata_extraction_prompt | llm.with_structured_output(
    QueryMetadata
)


def extract_metadata(state: state.InternalRAGState):
    """
    Extract metadata from the user query to optimize document retrieval.
    """
    question_group_id = state.get("question_group_id", 1)
    query = state["question"]
    log_message(f"---QUERY: {query}", f"question_group{question_group_id}")

    ## Extracting this for db state
    db = FinancialDatabase()

    companies_set = db.get_companies()
    print(f"companies_set : {companies_set}")

    extracted_metadata = metadata_extractor.invoke({"query": query , "company_set" : companies_set})

    # Unpack metadata for easy access
    company_name = extracted_metadata.company_name
    filing_year = extracted_metadata.filing_year

    log_message(
        "------"
        f"Extracted Metadata - company_name: {company_name}, year: {filing_year}",
        f"question_group{question_group_id}",
    )

    return {
        "question": query,
        "original_question": query,
        "metadata": {
            "company_name": company_name,
            "year": filing_year,
            # "topics": topics,
        },
    }


# class CompanyYearMetadata(BaseModel):
#     """Metadata structure for extracting company and year pairs from user queries."""
#     company_name: Optional[str] = Field(
#         description="Name of the company (if specified in the query)"
#     )
#     filing_date_range: Optional[str] = Field(
#         description="Time period or date range relevant to the filing (e.g., 2021-2023)"
#     )


# _system_prompt_for_pairs = """You are a metadata extractor for financial queries focusing on 10-K reports.
# Your task is to extract and return pairs of companies and their respective filing years or date ranges.
# For example:
# - Query: "Summarize Apple's revenue for 2022 and Microsoft's financials for 2021-2023"
#   Response: [{"company_name": "Apple", "filing_date_range": "2022"}, {"company_name": "Microsoft", "filing_date_range": "2021-2023"}]

# Return a structured JSON list of key-value pairs with the company name and year/date range.
# """

# metadata_extraction_prompt_for_pairs = ChatPromptTemplate.from_messages(
#     [("system", _system_prompt_for_pairs), ("human", "Query: {query}")]
# )
# metadata_extractor_for_pairs = metadata_extraction_prompt_for_pairs | llm.with_structured_output(
#     CompanyYearMetadata
# )


# def extract_company_year_pairs(state: state.InternalRAGState):
#     """
#     Extracts a list of key-value pairs containing the company and filing year(s)
#     from the user query.

#     Args:
#         query (str): The user query containing companies and years.

#     Returns:
#         List[Dict[str, str]]: A list of dictionaries, each with 'company_name' and 'filing_date_range'.
#     """
#     query = state["question"]

#     extracted_pairs = metadata_extractor_for_pairs.invoke({"query": query})


#     result = [
#         {"company_name": pair.company_name, "filing_date_range": pair.filing_date_range}
#         for pair in extracted_pairs
#     ]

#     log_message(f"Extracted Company-Year Pairs: {result}")

#     state["extracted_company_year"] = result
#     return state
