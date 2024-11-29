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
from dotenv import load_dotenv

load_dotenv()


class CompanyYearPair(BaseModel):
    """Represents a single company-year pair."""
    company_name: str = Field(..., description="Name of the parent company for the company mentioned in the query.")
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
- For each company mentioned, return the name of the parent company and the corresponding year.
- If the year is explicitly mentioned for a company, use that year.
- If no year is mentioned for a company return "None".
- Ensure the pairs are accurate, with the parent company name as company name and year matching the information in the query.
- The output should be a list of dictionaries with "company_name" (Names of parent companies of the companies mentioned in the question) and "filing_year" for each company mentioned in the query.

### Output Format:
- A list of dictionaries, each containing "company_name" and "filing_year".

### Note : 
- Always extract the convert the names of all companies to their parent companies in the output. (Eg; <google> to <alphabet> , <facebook> to <meta> etc.)
- Remove extra text from the names of companies (Eg: <Alphabet Inc.> to <Alphabet>)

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

    if not isinstance(extracted_pairs, list):
        log_message(f"Warning: Unexpected output type for company-year extraction: {type(extracted_pairs)}")
        extracted_pairs = []

    print(f"\n\n extracted_pairs : {extracted_pairs} \n\n")
    
    return extracted_pairs

class CompanyYearPair2(BaseModel):
    """Represents a single company-year pair."""
    company_name: str = Field(..., description="Name of the parent company for the company mentioned in the query.")
    filing_year: Optional[str] = Field(None, description="Filing year for the company. Can be None if not specified.")
    reason : str = Field( description = "Detailed reason why this pair has been listed as missing ?")

class CompanyYearPairsOutput2(BaseModel):
    """Represents the structured output for company-year pairs."""
    company_year_pairs: List[CompanyYearPair2] = Field(
        ...,
        description="A list of company-year present in the user query data but missing in the knowledge base data."
    )


_missing_docs_extraction_prompt = """
You are a Finance Expert. Your task is to compare the documents required by the query with those in the knowledge base and identify which documents are present in the query but missing in the knowledge base.

### Instructions:
- You are given two sets of company-year pairs:
  - **Company Set 1**: The list of company-year pairs each pair representing details of a document present in the knowledge base.
  - **Company Set 2**: The list of company-year pairs each pair representing details of a document extracted from the user's query.

- **Comparison Process**:
  - For each document in **Company Set 2**, check if the document is found in **Company Set 1**.
  - If the document in **Company Set 2** is part of a parent company in **Company Set 1** (or if the company is referred to by a full form or abbreviation), treat it as present in the knowledge base and do **not** flag it as missing.
  - If a company is listed in **Company Set 2** with a specific year and that exact company-year pair is not found in **Company Set 1**, **flag it as missing**.
  - If no year is mentioned for a company in **Company Set 2**, you may use the most recent year available from the knowledge base or return "None" if the year cannot be determined.

- **Key Notes**:
  - Always check for **parent company** relations and **full-form/abbreviation matching** when comparing.
  - Only return the company-year pairs that are found in **Company Set 2** but are **missing from Company Set 1**.
  
### Output Format:
- Return a list of dictionaries of companies present in the query but missing in knowledge base , each containing:
    - "company_name" (the name of the company in the user query),
    - "filing_year" (the corresponding year for the company, or "None" if no year is found).
    - "reason" ( detailed year why this company has been listed as missing : Eg : company was not in knowledge base , Eg : company was present but this year was present with this company in the knowledge base )

**Company Set 1 (Knowledge Base)**: {company_set_1}

**Company Set 2 (User Query)**: {company_set_2}

**Query**: {query}
"""




missing_docs_extraction_prompt = ChatPromptTemplate.from_messages(
    [("system", _missing_docs_extraction_prompt), ("human", "Query: {query}")]
)
missing_docs_extractor = extraction_prompt | llm.with_structured_output(
    CompanyYearPairsOutput2
)

# missing_docs_extraction_prompt = ChatPromptTemplate.from_messages(
#     [("system", _missing_docs_extraction_prompt), ("human", "Query: {query}\n List of Knowledge Base Companies: {company_set_1}\n List of User Query Companies: {company_set_2}")]
# )

def identify_missing_doc(query):
    """
    Identifies company-year pairs mentioned in the user's query that are missing in the knowledge base.
    Returns a list of company-year pairs that are not found in the knowledge base.

    Args:
        state (state.InternalRAGState): The state containing the user query and internal data.

    Returns:
        CompanyYearPairsOutput: A structured output containing missing company-year pairs.
    """
    # query = state["question"]
    # question_group_id = state.get("question_group_id", 1)

    # Log the query for tracking
    # log_message(f"---QUERY: {query}", f"question_group{question_group_id}")

    db = FinancialDatabase()
    company_set_1 = db.get_all_company_year_pairs()

    print(f"\n\n company_set_1 :\n\n {company_set_1} \n\n")

    company_set_2 = extract_company_year_pairs(query)

    company_set_1_str = ", ".join([f"{{company_name :{pair['company_name']} , filing_year : {pair['filing_year']} }}" for pair in company_set_1])
    company_set_2_str = ", ".join([f"{{company_name :{pair.company_name} , filing_year : {pair.filing_year} }}" for pair in company_set_2])
    print(f"\n\n company_set_1_str :\n\n {company_set_1_str} \n\n")
    print(f"\n\n company_set_2_str :\n\n {company_set_2_str} \n\n")

    # Extract missing company-year pairs from the query
    missing_company_year_pairs = missing_docs_extractor.invoke({
        "query": query,
        "company_set_1": company_set_1_str,
        "company_set_2": company_set_2_str
    }).company_year_pairs

    print(f"\n\n 1 : {missing_company_year_pairs} \n\n")

    # If the result is not a list or not in the expected format, log a warning and return an empty list
    if not isinstance(missing_company_year_pairs, list):
        log_message(f"Warning: Unexpected output type for missing company-year extraction: {type(missing_company_year_pairs)}")
        missing_company_year_pairs = []

    # Filter out the pairs that are missing in the knowledge base

    print(f"\n\n 1 : {missing_company_year_pairs} \n\n")
    # missing_pairs = [
    #     CompanyYearPair(company_name=pair['company_name'], filing_year=pair.get('filing_year', None))
    #     for pair in missing_company_year_pairs
    # ]

    # Return the structured output as a list of missing company-year pairs
    # return CompanyYearPairsOutput(company_year_pairs=missing_pairs)
    return



question = "What was the revenue of apple in 2021 ?"

identify_missing_doc(question)