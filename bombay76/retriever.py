from langchain_community.vectorstores import PathwayVectorClient

from bombay76 import config

retriever = PathwayVectorClient(
    url=f"http://{config.VECTOR_STORE_HOST}:{config.VECTOR_STORE_PORT}"
)
