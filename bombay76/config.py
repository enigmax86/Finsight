from langchain_core.runnables import RunnableConfig
from langchain.callbacks.tracers import ConsoleCallbackHandler

VECTOR_STORE_HOST = "localhost"
VECTOR_STORE_PORT = 7000

# Number of documents to retrieve from the vector store
NUM_DOCS_TO_RETRIEVE = 5

CHAIN_DEBUG_CONFIG: RunnableConfig = {"callbacks": [ConsoleCallbackHandler()]}
