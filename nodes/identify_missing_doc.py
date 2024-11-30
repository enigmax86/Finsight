import state 

from langchain_core.prompts import ChatPromptTemplate
from llm import llm 
# TODO : refined_query -> extract company year pairs -> check availability -> HIL dalo 
from pydantic import BaseModel, Field
from typing import List, Optional , Dict
# from typing import List, Dict
# from langchain_core.prompts import ChatPromptTemplate
from utils import log_message
from database import FinancialDatabase
import state
from llm import llm

class CompanyYearPair(BaseModel):
    """Represents a single company-year pair."""
    company_name: str = Field(..., description="Name of the company mentioned in the query.")
    filing_year: Optional[str] = Field(None, description="Filing year for the company. Can be None if not specified.")

class CompanyYearPairsOutput(BaseModel):
    """Represents the structured output for company-year pairs."""
    company_year_pairs: List[CompanyYearPair] = Field(
        ...,
        description="A list of company-year pairs extracted from the user query."
    )


_company_year_extraction_prompt = """
You are a Finance Expert. Your task is to extract company and year pairs from a query. 
For each company mentioned in the query, return the corresponding year if it is mentioned explicitly, or the most likely year based on context.

### Instructions:
- For each company mentioned, return the name of the company and the corresponding year.
- If the year is explicitly mentioned for a company, use that year.
- If no year is mentioned for a company, either use the most recent year available or return "None".
- Ensure the pairs are accurate, with the company name and year matching the information in the query.
- The output should be a list of dictionaries with "company_name" and "filing_year" for each company mentioned in the query.

### Output Format:
- A list of dictionaries, each containing "company_name" and "filing_year".

**Query**: {query}
"""


extraction_prompt = ChatPromptTemplate.from_messages(
    [("system", _company_year_extraction_prompt), ("human", "Query: {query}")]
)
company_year_extractor = extraction_prompt | llm.with_structured_output(
    CompanyYearPairsOutput
)

def extract_company_year_pairs(query):
    """
    Extracts a list of company-year pairs from the user's refined query.
    The query may explicitly mention the companies and their corresponding years.

    Args:
        state (state.InternalRAGState): The internal state containing the refined query.

    Returns:
        CompanyYearPairsOutput: The structured output containing the company-year pairs.
    """

    extracted_pairs = company_year_extractor.invoke({"query": query}).company_year_pairs

    # Example output format for extracted_pairs : 
    # Format : List of CompanyYearPair obj
    # [CompanyYearPair(company_name='apple', filing_year='2023'), CompanyYearPair(company_name='google', filing_year='2022')]

    # To get a company : extracted_pairs[0].company_name

    print(f"\n\n extracted_pairs :\n {extracted_pairs} \n\n")

    # If the extraction returned something unexpected, log a warning
    if not isinstance(extracted_pairs, list):
        log_message(f"Warning: Unexpected output type for company-year extraction: {type(extracted_pairs)}")
        extracted_pairs = []

    # # Convert extracted pairs into the structured format
    # structured_output = CompanyYearPairsOutput(
    #     company_year_pairs=[
    #         CompanyYearPair(company_name=pair.company_name, filing_year=pair.filing_year)
    #         for pair in extracted_pairs
    #     ]
    # )

    # Log the extracted pairs for reference
    # log_message(f"Extracted Company-Year Pairs: {structured_output}", f"question_group{question_group_id}")

    print(f"\n\n extracted_pairs : {extracted_pairs} \n\n")
    
    return {"company_year_pairs" : extracted_pairs}

class CompanyYearPair(BaseModel):
    """Represents a single company-year pair."""
    company_name: str = Field(..., description="Name of the company mentioned in the query.")
    filing_year: Optional[str] = Field(None, description="Filing year for the company. Can be None if not specified.")

class CompanyYearPairsOutput(BaseModel):
    """Represents the structured output for company-year pairs."""
    company_year_pairs: List[CompanyYearPair] = Field(
        ...,
        description="A list of company-year present in the user query data but missing in the knowledge base data."
    )


_missing_docs_extraction_prompt = """
You are a Finance Expert. Your task is to compare the company-year pairs mentioned in the query with those in the knowledge base.

### Instructions:
- You are given two sets of company-year pairs:
  - **Company Set 1**: The list of company-year pairs present in the knowledge base.
  - **Company Set 2**: The list of company-year pairs extracted from the user's query.
- For each company-year pair in **Company Set 2**, if it is not found in **Company Set 1**, return it as a missing pair.
- If the year is explicitly mentioned for a company, use that year.
- If no year is mentioned, use the most recent year available, or return "None".
- Ensure that the output only includes pairs that are missing from **Company Set 1** (the knowledge base).
- Always check for **parent companies** and **full forms** when comparing.

### Output Format:
- A list of dictionaries, each containing "company_name" and "filing_year" for companies missing in the knowledge base.

**Knowledge Base Companies (Company Set 1)**: {company_set_1}

**User Query Companies (Company Set 2)**: {company_set_2}

**Query**: {query}
"""



missing_docs_extraction_prompt = ChatPromptTemplate.from_messages(
    [("system", _missing_docs_extraction_prompt), ("human", "Query: {query}")]
)
missing_company_years = extraction_prompt | llm.with_structured_output(
    CompanyYearPairsOutput
)

missing_docs_extraction_prompt = ChatPromptTemplate.from_messages(
    [("system", _missing_docs_extraction_prompt), ("human", "Query: {query}\n List of Knowledge Base Companies: {company_set_1}\n List of User Query Companies: {company_set_2}")]
)

def identify_missing_doc(state: state.InternalRAGState):
    """
    Identifies company-year pairs mentioned in the user's query that are missing in the knowledge base.
    Returns a list of company-year pairs that are not found in the knowledge base.

    Args:
        state (state.InternalRAGState): The state containing the user query and internal data.

    Returns:
        CompanyYearPairsOutput: A structured output containing missing company-year pairs.
    """
    query = state["question"]
    question_group_id = state.get("question_group_id", 1)

    # Log the query for tracking
    log_message(f"---QUERY: {query}", f"question_group{question_group_id}")

    db = FinancialDatabase()
    company_set_1 = db.get_company_year_pairs()  # A list of company-year pairs from the knowledge base

    company_set_2 = extract_company_year_pairs(query)

    company_set_1_str = ", ".join([f"{pair['company_name']}:{pair['filing_year']}" for pair in company_set_1])
    company_set_2_str = ", ".join([f"{pair.company_name} : {pair.filing_year}" for pair in company_set_2])

    # Extract missing company-year pairs from the query
    missing_company_year_pairs = missing_docs_extraction_prompt.invoke({
        "query": query,
        "company_set_1": company_set_1_str,
        "company_set_2": company_set_2_str
    })

    # If the result is not a list or not in the expected format, log a warning and return an empty list
    if not isinstance(missing_company_year_pairs, list):
        log_message(f"Warning: Unexpected output type for missing company-year extraction: {type(missing_company_year_pairs)}")
        missing_company_year_pairs = []

    # Filter out the pairs that are missing in the knowledge base

    print(f"\n\n {missing_company_year_pairs} \n\n")
    # missing_pairs = [
    #     CompanyYearPair(company_name=pair['company_name'], filing_year=pair.get('filing_year', None))
    #     for pair in missing_company_year_pairs
    # ]

    # Return the structured output as a list of missing company-year pairs
    # return CompanyYearPairsOutput(company_year_pairs=missing_pairs)
    return


# def extract_company_year_pairs_2(query):
#     """
#     Extracts a list of company-year pairs from the user's refined query.
#     The query may explicitly mention the companies and their corresponding years.

#     Args:
#         state (state.InternalRAGState): The internal state containing the refined query.

#     Returns:
#         CompanyYearPairsOutput: The structured output containing the company-year pairs.
#     """
#     # query = state["question"]
#     # question_group_id = state.get("question_group_id", 1)

#     # Log the refined query for tracking purposes
#     # log_message(f"---QUERY: {query}", f"question_group{question_group_id}")

#     # Using a predefined set of companies from the database (if needed)
#     # db = FinancialDatabase()
#     # companies_set = db.get_companies()

#     # Pass the query to the extractor to extract company-year pairs
#     extracted_pairs = company_year_extractor.invoke({"query": query})

#     # If the extraction returned something unexpected, log a warning
#     if not isinstance(extracted_pairs, list):
#         log_message(f"Warning: Unexpected output type for company-year extraction: {type(extracted_pairs)}")
#         extracted_pairs = []

#     # Convert extracted pairs into the structured format
#     structured_output = CompanyYearPairsOutput(
#         company_year_pairs=[
#             CompanyYearPair(company_name=pair['company_name'], filing_year=pair.get('filing_year', None))
#             for pair in extracted_pairs
#         ]
#     )

#     # Log the extracted pairs for reference
#     # log_message(f"Extracted Company-Year Pairs: {structured_output}", f"question_group{question_group_id}")

#     print(f"\n\n {structured_output} \n\n")
#     return 


# query = "What was the revenue of apple , google , microsoft and amazon in 2022 ? "

# extract_company_year_pairs_2(query)