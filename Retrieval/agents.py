from typing import List, Optional
import os

from langchain_core.prompts import ChatPromptTemplate

from pydantic import BaseModel, Field
from langchain import hub
from langchain_core.output_parsers import StrOutputParser

from typing import List, Optional
from langchain.schema import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain.vectorstores import VectorStore
from langchain_nomic.embeddings import NomicEmbeddings
from langchain.chains import RetrievalQA
from pydantic import BaseModel
from utils.input_processing import load_and_index_pdfs
# from langchain_community.vectorstores import Chroma
from langchain_chroma import Chroma

from langchain_groq import ChatGroq

groq_api_key = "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"

# LLM
llm = ChatGroq(groq_api_key = groq_api_key , model_name = "Gemma2-9b-It")

# Define the metadata structure that the agent will output
class QueryMetadata(BaseModel):
    """Metadata structure for parsing relevant 10-K report details from user queries."""
    company_name: Optional[str] = Field(description="Name of the company (if specified in the query)")
    filing_date_range: Optional[str] = Field(description="Time period or date range relevant to the filing (e.g., 2021-2023)")
    topics: List[str] = Field(default=[], description="Key topics of interest (e.g., revenue, net income, risk factors, ESG)")
system_prompt = """You are a metadata extractor for financial queries focusing on 10-K reports. 
Extract relevant metadata to make retrieval more accurate.
Identify key information such as:
1. Company name
2. Filing date or date range
3. Main topics of interest like revenue, net income, risk factors, ESG (Environmental, Social, and Governance)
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
Respond with the metadata in a structured format.
"""
metadata_extraction_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "Query: {query}")
    ]
)
metadata_extractor = metadata_extraction_prompt | llm.with_structured_output(QueryMetadata)


### Question Re-writer
system = """You are a question re-writer that converts an input question to a better version that is optimized \n 
     for vectorstore retrieval. Look at the input and try to reason about the underlying semantic intent / meaning."""
re_write_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        (
            "human",
            "Here is the initial question: \n\n {question} \n Formulate an improved question.",
        ),
    ]
)
question_rewriter = re_write_prompt | llm | StrOutputParser()

# Missing Info Detector
class DetectMissingInfo(BaseModel):
    """Detects if there is missing information in retrieved documents to sufficiently answer the query."""

    sufficiency: str = Field(
        description="Indicate if the documents are sufficient to answer the question, 'sufficient' or 'insufficient'"
    )
    missing_info: List[str] = Field(
        default=[],
        description="List key pieces of missing information necessary to fully answer the question, if any"
    )
structured_llm_grader = llm.with_structured_output(DetectMissingInfo)
system = """You are an evaluator determining if the retrieved documents provide sufficient information to answer the user question.\n
    If the documents contain enough information to answer the question, classify them as 'sufficient.'\n
    If critical information is missing to answer the question, classify as 'insufficient' and list the missing elements briefly.\n
    Aim to capture any gaps in data that prevent a complete answer to the user question."""
grade_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "Retrieved document: \n\n {document} \n\n User question: {question}"),
    ]
)
missing_info_detector = grade_prompt | structured_llm_grader

#Retrieval Grader
class GradeDocuments(BaseModel):
    """Binary score for relevance check on retrieved documents."""

    binary_score: str = Field(
        description="Documents are relevant to the question, 'yes' or 'no'"
    )
structured_llm_grader = llm.with_structured_output(GradeDocuments)
system = """You are a grader assessing relevance of a retrieved document to a user question. \n 
    If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant. \n
    It does not need to be a stringent test. The goal is to filter out erroneous retrievals. \n
    Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."""
grade_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "Retrieved document: \n\n {document} \n\n User question: {question}"),
    ]
)
retrieval_grader = grade_prompt | structured_llm_grader

# Generator 
prompt = hub.pull("rlm/rag-prompt")
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)
rag_chain = prompt | llm | StrOutputParser()


class RetrievalMethods:
    def __init__(self, vectorstore: VectorStore):
        self.vectorstore = vectorstore

    def keyword_search(self, query: str) -> List[Document]:
        """Retrieve documents using keyword search."""
        return self.vectorstore.similarity_search(query)

    def semantic_search(self, query: str, top_k: int = 5) -> List[Document]:
        """Retrieve documents using semantic search based on embeddings."""
        return self.vectorstore.similarity_search(query, k=top_k)


def load_documents_and_build_vectorstore(data_folder: str, persist_dir: str = "chroma_db") -> VectorStore:
    """
    Load PDF files from a folder, process them, and return a persistent vector store.
    
    Args:
        data_folder (str): The folder where PDF documents are stored.
        persist_dir (str): The directory where the Chroma vector store will be saved.
        
    Returns:
        VectorStore: A vector store with persisted embeddings.
    """
    embedding = NomicEmbeddings(model="nomic-embed-text-v1.5", inference_mode="local")

    # Check if the vector store already exists in the specified directory
    if os.path.exists(persist_dir):
        chromaVectorStore = Chroma(persist_directory=persist_dir, embedding_function=embedding)
    else:
        # Load and index documents, then store in Chroma
        docs = load_and_index_pdfs(data_folder)
        chromaVectorStore = Chroma.from_documents(
            documents=docs,
            collection_name="rag-chroma",
            embedding=embedding,
            persist_directory=persist_dir 
        )
        # Save the vector store to the directory
        chromaVectorStore.persist()

    return chromaVectorStore


def create_retrieval_agent(data_folder: str, persist_dir: str = "chroma_db") -> RetrievalMethods:
    """
    Initialize the retrieval agent with a persistent vector store.
    
    Args:
        data_folder (str): The folder where PDF documents are stored.
        persist_dir (str): The directory where the Chroma vector store will be saved or loaded from.
        
    Returns:
        RetrievalMethods: A retrieval agent with access to the vector store.
    """
    vectorstore = load_documents_and_build_vectorstore(data_folder, persist_dir)
    return RetrievalMethods(vectorstore)
