## utils/document_processing.py

import os
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_nomic import NomicEmbeddings
from langchain.schema import Document

def load_and_index_pdfs(data_folder="./data", chunk_size=250, chunk_overlap=0):
    # Load PDF documents from the specified folder
    docs = []
    for file_name in os.listdir(data_folder):
        if file_name.endswith(".pdf"):
            file_path = os.path.join(data_folder, file_name)
            pdf_loader = PyPDFLoader(file_path)
            loaded_document = pdf_loader.load()
            for page in loaded_document:
                docs.append(Document(page_content=page.page_content, metadata=page.metadata))


    # Define text splitter for document processing
    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    doc_splits = text_splitter.split_documents(docs)
    return doc_splits
