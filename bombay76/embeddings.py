from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_nomic.embeddings import NomicEmbeddings

embedder = OpenAIEmbeddings(model="text-embedding-3-large")
# embedder = NomicEmbeddings(model="nomic-embed-text-v1.5", inference_mode="local")
