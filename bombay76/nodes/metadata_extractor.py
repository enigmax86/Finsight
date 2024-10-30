from typing import List, Optional

from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate

from bombay76.llm import llm


class QueryMetadata(BaseModel):
    """Metadata structure for parsing relevant 10-K report details from user queries."""

    company_name: Optional[str] = Field(
        description="Name of the company (if specified in the query)"
    )
    filing_date_range: Optional[str] = Field(
        description="Time period or date range relevant to the filing (e.g., 2021-2023)"
    )
    topics: List[str] = Field(
        default=[],
        description="Key topics of interest (e.g., revenue, net income, risk factors, ESG)",
    )


_system_prompt = """You are a metadata extractor for financial queries focusing on 10-K reports. 
Extract relevant metadata to make retrieval more accurate.
Identify key information such as:
1. Company name
2. Filing date or date range
3. Main topics of interest like revenue, net income, risk factors, ESG (Environmental, Social, and Governance)

Respond with the metadata in a structured format.
"""
metadata_extraction_prompt = ChatPromptTemplate.from_messages(
    [("system", _system_prompt), ("human", "Query: {query}")]
)
metadata_extractor = metadata_extraction_prompt | llm.with_structured_output(
    QueryMetadata
)


def extract_metadata(state):
    """
    Extract metadata from the user query to optimize document retrieval.

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): New key added to state, metadata, that contains extracted metadata
    """
    print("---EXTRACT METADATA---")
    query = state["question"]

    # Use the metadata extractor to extract relevant information from the query
    extracted_metadata = metadata_extractor.invoke({"query": query})

    # Unpack metadata for easy access
    company_name = extracted_metadata.company_name
    filing_date_range = extracted_metadata.filing_date_range
    topics = extracted_metadata.topics

    print(
        f"Extracted Metadata - Company: {company_name}, Date Range: {filing_date_range}, Topics: {topics}"
    )

    return {
        "question": query,
        "metadata": {
            "company_name": company_name,
            "filing_date_range": filing_date_range,
            "topics": topics,
        },
    }
