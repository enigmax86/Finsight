from typing import List, Optional

from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from utils import log_message

import state
from llm import llm


class QueryMetadata(BaseModel):
    """Metadata structure for parsing relevant 10-K report details from user queries."""

    company_name: Optional[str] = Field(
        description="Name of the company (if specified in the query)"
    )
    filing_date_range: Optional[str] = Field(
        description="Time period or date range relevant to the filing (e.g., 2021-2023)"
    )
    # topics: List[str] = Field(
    #     default=[],
    #     description="Key topics of interest (e.g., revenue, net income, risk factors, ESG)",
    # )


_system_prompt = """You are a metadata extractor for financial queries focusing on 10-K reports. 
Extract relevant metadata to make retrieval more accurate.
Identify key information such as:
1. Company name
2. Filing date or date range ( Year )

Respond with the metadata in a structured format.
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
    question_group_id = state["question_group_id"]
    query = state["question"]
    log_message(f"---QUERY: {query}", f"question_group{question_group_id}")
    # log_message("---EXTRACT METADATA---",f"question_group{question_group_id}")

    # Use the metadata extractor to extract relevant information from the query
    extracted_metadata = metadata_extractor.invoke({"query": query})

    # Unpack metadata for easy access
    company_name = extracted_metadata.company_name
    filing_date_range = extracted_metadata.filing_date_range
    # topics = extracted_metadata.topics

    log_message(
        "------"
        f"Extracted Metadata - company_name: {company_name}, year: {filing_date_range}",
        f"question_group{question_group_id}",
    )

    return {
        "question": query,
        "metadata": {
            "company_name": company_name,
            "year": filing_date_range,
            # "topics": topics,
        },
    }
